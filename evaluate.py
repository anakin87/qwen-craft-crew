"""Evaluate workshop teams against a served model and write one JSON line per episode."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import httpx
from datasets import load_dataset
from transformers import AutoTokenizer

from workshop import DATASET_ID, DATASET_REVISION
from workshop.chat import Chat
from workshop.environment import Problem
from workshop.rollout import Settings, run_team


class VLLMSampler:
    """Sample token IDs and log probabilities from a served vLLM model over HTTP."""

    # Match the trainer even when the served checkpoint supplies generation defaults.
    sampling_params = {"top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0}

    def __init__(self, client: httpx.AsyncClient, model: str, temperature: float):
        self.client = client
        self.model = model
        self.temperature = temperature

    async def context_limit(self) -> int:
        response = await self.client.get("v1/models")
        response.raise_for_status()
        models = {model["id"]: model for model in response.json()["data"]}
        model = models.get(self.model, {})
        # vLLM can report the shared context limit only on a LoRA adapter's parent.
        for card in (model, models.get(model.get("parent"), {})):
            limit = card.get("max_model_len")
            if isinstance(limit, int) and limit > 0:
                return limit
        raise ValueError(f"vLLM did not report max_model_len for {self.model}")

    async def generate(self, prompt_ids, max_tokens):
        body = {
            "model": self.model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            **self.sampling_params,
            "logprobs": 0,
            "return_token_ids": True,
        }
        # Retry transport errors and HTTP 5xx responses before appending any tokens to the worker's history.
        for attempt in range(5):
            try:
                response = await self.client.post("v1/completions", json=body)
                response.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if attempt == 4 or (isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500):
                    raise
                await asyncio.sleep(0.5 * 2**attempt)
        choice = response.json()["choices"][0]
        logprobs = [float(x) if x is not None else 0.0 for x in choice["logprobs"]["token_logprobs"]]
        return list(choice["token_ids"]), logprobs


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="vLLM server URL (default: %(default)s)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tokenizer", help="defaults to --model")
    ap.add_argument("--out", type=Path, default=Path("runs/eval.jsonl"), help="output JSONL (default: runs/eval.jsonl)")
    ap.add_argument("--problems", type=int, help="limit the number of distinct test problems")
    ap.add_argument("--concurrency", type=int, default=4, help="teams in flight")
    ap.add_argument("--work-tokens", type=int, default=Settings.work_tokens)
    ap.add_argument("--rollouts", type=int, default=1, help="attempts per test problem (default: 1)")
    ap.add_argument("--save-tokens", action="store_true", help="keep each agent's tokens and mask")
    args = ap.parse_args()

    if min(args.rollouts, args.concurrency, args.work_tokens) <= 0:
        ap.error("budgets and counts must be positive")
    rows = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
    if args.problems is not None and not 1 <= args.problems <= len(rows):
        ap.error(f"--problems must be between 1 and {len(rows)}")
    if args.problems is not None:
        rows = rows.select(range(args.problems))
    total_games = len(rows) * args.rollouts
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = Settings(work_tokens=args.work_tokens)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    chat = Chat(tokenizer)
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()
    finished_games = completed = total_tokens = 0
    delivered_fraction_sum = 0.0

    async def play(row, attempt, output) -> None:
        nonlocal finished_games, completed, total_tokens, delivered_fraction_sum
        async with semaphore:
            episode = await run_team(sampler, chat, Problem.from_row(row), s=settings)
        record = dict(model=args.model, rollout=attempt, settings={**asdict(settings), **sampler.sampling_params},
                      min_transfers=row["min_transfers"], **episode.summary(with_tokens=args.save_tokens))
        output.write(json.dumps(record) + "\n")
        output.flush()
        finished_games += 1
        completed += episode.result.success
        total_tokens += episode.result.tokens
        delivered_fraction_sum += episode.result.requested_items_delivered_fraction
        if finished_games % 16 == 0 or finished_games == total_games:
            print(f"{finished_games}/{total_games} success {completed / finished_games:.1%} ({time.monotonic() - started:.0f} s)", flush=True)

    # Expire pooled connections before uvicorn's 5-second keep-alive timeout.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=512, keepalive_expiry=2.0)
    base_url = args.url.rstrip("/").removesuffix("/v1")
    async with httpx.AsyncClient(base_url=base_url, timeout=900.0, limits=limits) as client:
        sampler = VLLMSampler(client, args.model, settings.temperature)
        settings.context = await sampler.context_limit()
        with out.open("w") as output:
            async with asyncio.TaskGroup() as group:
                for row in rows:
                    for attempt in range(args.rollouts):
                        group.create_task(play(row, attempt, output))

    print(f"Model:                     {args.model}")
    print(f"Games:                     {finished_games}")
    print(f"Orders completed:          {completed / finished_games:.1%}")
    print(f"Requested items delivered: {delivered_fraction_sum / finished_games:.1%}")
    print(f"Avg. generated tokens/game: {total_tokens / finished_games:.1f}")
    print(f"Results: {out}")


if __name__ == "__main__":
    asyncio.run(main())
