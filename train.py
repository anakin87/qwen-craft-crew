"""Train a shared workshop policy with asynchronous team rollouts and GRPO."""

import argparse
import json
import logging
import os
from copy import copy
from dataclasses import asdict
from pathlib import Path

import aiohttp
import numpy as np
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers.integrations.integration_utils import TrackioCallback, rewrite_logs
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TurnRecord

from workshop import DATASET_ID, DATASET_REVISION
from workshop.chat import Chat
from workshop.environment import Problem, WORKERS
from workshop.rollout import Settings, run_team

logger = logging.getLogger(__name__)


class TeamRolloutLoop(AsyncRolloutLoop):
    """Adapt one workshop episode into TRL training turns with a shared team reward."""

    async def setup(self) -> None:
        c = self.config
        if self.sampling_replay:
            raise ValueError("the team harness keeps no sampling masks: use top_p=1.0 and top_k=0")
        self._settings = Settings(work_tokens=c.max_completion_length)
        self._chat = Chat(self.tokenizer, chat_template=self.chat_template)
        # every agent of every team can have a request in flight: size the HTTP pool for all of them, not one per team
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=c.max_concurrent_rollouts * len(WORKERS) + 1),
            timeout=self.session.timeout,
        )

    async def close(self) -> None:
        await self.session.close()

    async def generate(self, prompt_ids, max_tokens):
        """Use TRL's request path with the worker's remaining context and work budget."""
        loop = self
        if max_tokens < self.config.max_completion_length:
            # Each in-flight worker needs its own cap. TRL reads it from the loop config.
            loop = copy(self)
            loop.config = copy(self.config)
            loop.config.max_completion_length = max_tokens
        turn = await loop.generate_one_turn(prompt_ids)
        return list(turn.output_ids), list(turn.output_log_probs)

    async def generate_one(self, prompt, tools, group_id: int = 0) -> Rollout:
        row = json.loads(prompt[-1]["content"])
        problem = Problem.from_row(row)
        try:
            ep = await run_team(self, self._chat, problem, self._settings)
        except Exception as e:  # An aborted episode contributes no reward or training rows.
            logger.warning("team episode for problem %d failed: %s: %s", problem.id, type(e).__name__, e)
            self._push_metrics({"team/episode_errors": 1.0})
            return Rollout(
                completion=[{"role": "assistant", "content": f"error {type(e).__name__}"}],
                completion_ids=[],
                turns=[],
                reward=None,
            )
        # one turn per stretch of model-sampled tokens; the context before it is its prompt
        turns = [TurnRecord(**turn) for agent in ep.agents for turn in agent.sampled_turns()]
        completion_ids = [x for tr in turns for x in tr.output_ids]
        self._push_metrics(team_metrics(ep.result, row["min_transfers"]))
        return Rollout(
            completion=[],
            completion_ids=completion_ids,
            turns=turns,
            reward=ep.result.reward,
        )

    def compute_advantages(self, group):
        """Divide each group-standardized advantage by the number of tokens its team trains on."""
        advantages = super().compute_advantages(group)
        tokens = np.array([len(ids) for ids in group.completions_ids], dtype=float)
        scored = ~np.isnan(group.rewards) & (tokens > 0)
        advantages[scored] /= tokens[scored]
        return advantages


class TeamTrainer(AsyncGRPOTrainer):
    """Weight each team equally across the token-packed microbatches of an update."""

    loop_cls = TeamRolloutLoop

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        # Token count divided by mean sequence length gives the worker row count. Each team contributes three rows.
        rows = sum(round(float(b["global_n_forward_tokens"][0] / b["mean_seq_len"][0])) for b in batch_samples)
        self._update_teams = max(rows, 1) / len(WORKERS)
        return batch_samples, num_items_in_batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Undo TRL’s token and accumulation normalization, then average over teams.
        scale = inputs["global_n_tokens"][0] * self.current_gradient_accumulation_steps / self._update_teams
        inputs = {**inputs, "advantages": inputs["advantages"] * scale}
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


# ==================== BEGIN CUSTOM LOGGING AND TRACKIO DASHBOARD ====================
# Episode metrics and chart steps.


def team_metrics(result, min_transfers):
    metrics = {f"team/{key}": float(value) for key, value in asdict(result).items()}
    unit = "transfer" if min_transfers == 1 else "transfers"
    metrics[f"team/success_{min_transfers}_{unit}"] = float(result.success)
    return metrics


class TrainingStepTrackioCallback(TrackioCallback):
    """Plot optimizer updates on Trackio's default step axis, including after resume."""

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        import trackio

        if "train_runtime" in logs:
            metrics = {f"summary/{key}": value for key, value in logs.items()}
        else:
            metrics = rewrite_logs(logs)
            metrics["train/global_step"] = state.global_step
        trackio.log(metrics, step=state.global_step)


# ===================== END CUSTOM LOGGING AND TRACKIO DASHBOARD =====================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--work-tokens", type=int, default=Settings.work_tokens)
    ap.add_argument(
        "--gradient-accumulation-steps", type=int, default=16,
        help="Number of token-packed microbatches per optimizer update.",
    )
    ap.add_argument("--updates", type=int, default=50)
    ap.add_argument("--problems", type=int, help="limit the number of distinct training problems")
    ap.add_argument("--vllm-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--output-dir", default="runs/qwen-grpo")
    ap.add_argument("--concurrent-teams", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-7, help="learning rate (default: 5e-7)")
    ap.add_argument("--hub-model-id", help="private model repository, e.g. owner/Qwen-Craft-Crew-4B")
    ap.add_argument("--trackio-space-id", help="private Space and bucket for training metrics, e.g. owner/run-metrics")
    ap.add_argument("--save-steps", type=int, default=10, help="checkpoint interval in optimizer steps (default: 10)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--lora-config", metavar="JSON", help="LoRA configuration as a JSON object")
    mode.add_argument("--resume-from-checkpoint", help="path to a saved training checkpoint")
    ap.add_argument("--run-name", help="Trackio run name; reuse when resuming")
    a = ap.parse_args()
    if a.gradient_accumulation_steps < 1:
        ap.error("--gradient-accumulation-steps must be positive")
    adapter = None
    if a.resume_from_checkpoint:
        if (Path(a.resume_from_checkpoint) / "adapter_config.json").is_file():
            adapter = LoraConfig.from_pretrained(a.resume_from_checkpoint)
            if adapter.base_model_name_or_path != a.model:
                ap.error("Select the original base model for this adapter checkpoint")
            adapter.inference_mode = False
    elif a.lora_config is not None:
        try:
            options = json.loads(a.lora_config)
            if not isinstance(options, dict):
                raise ValueError("expected a JSON object")
            options.setdefault("task_type", "CAUSAL_LM")
            adapter = LoraConfig(**options)
        except (TypeError, ValueError) as exc:
            ap.error(f"--lora-config: {exc}")
    training = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION)
    if a.work_tokens <= 0:
        ap.error("--work-tokens must be positive")
    if a.problems is not None and not 1 <= a.problems <= len(training):
        ap.error(f"--problems must be between 1 and {len(training)}")
    if a.save_steps < 1:
        ap.error("--save-steps must be positive")
    if a.hub_model_id and a.hub_model_id.count("/") != 1:
        ap.error("--hub-model-id must be owner/repo")
    if a.trackio_space_id and a.trackio_space_id.count("/") != 1:
        ap.error("--trackio-space-id must be owner/space")
    # TRL carries the full problem in this row. Each worker samples from its own conversation history.
    if a.problems is not None:
        training = training.select(range(a.problems))
    rows = [{"prompt": [{"role": "user", "content": json.dumps(row)}]} for row in training]
    config = AsyncGRPOConfig(
        output_dir=a.output_dir,
        num_generations=8,  # G team attempts per problem
        max_completion_length=a.work_tokens,
        token_budget=40960,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        max_steps=a.updates,
        learning_rate=a.lr,
        dtype="bfloat16" if adapter else "float32",
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        epsilon=1.0,
        epsilon_high=1e9,  # no PPO clipping: the term is m * rho * A
        vllm_importance_sampling_clip_min=0.2,
        vllm_importance_sampling_clip_max=5.0,
        score_centering=False,
        max_staleness=4,
        max_concurrent_rollouts=a.concurrent_teams,
        vllm_server_base_url=a.vllm_url,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=a.save_steps,
        push_to_hub=bool(a.hub_model_id),
        hub_model_id=a.hub_model_id,
        hub_private_repo=True,
        hub_strategy="checkpoint",
        trackio_space_id=a.trackio_space_id,
        trackio_bucket_id=a.trackio_space_id,
        trackio_static_space_id=False,
        run_name=a.run_name,
        save_total_limit=1,
        report_to="none",
        project="craft-crew",  # the Trackio project
        log_completions=False,
        rollout_worker_timeout=1800.0,
    )
    # Register only the metrics callback. The TRL Trackio integration also exports traces.
    callbacks = [TrainingStepTrackioCallback] if a.trackio_space_id else []
    trainer = TeamTrainer(model=a.model, args=config, train_dataset=Dataset.from_list(rows), reward_funcs=[],
                          peft_config=adapter, callbacks=callbacks)
    if adapter is not None:
        # Transformers skips _* on Hub uploads. These serving copies live only on the host.
        trainer._lora_dir = str((Path(a.output_dir) / "_vllm_lora").resolve())
    trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    trainer.end()


if __name__ == "__main__":
    main()
