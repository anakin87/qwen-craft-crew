"""Asynchronous team rollouts and episode metrics."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from itertools import groupby
from typing import Protocol

from .chat import Chat
from .environment import WORKERS, Workshop, Problem
from .prompts import opening, turn_messages


class Sampler(Protocol):
    async def generate(self, prompt_ids: list[int], max_tokens: int) -> tuple[list[int], list[float]]:
        """Return 1 to max_tokens sampled token IDs and one log probability per token."""


@dataclass
class Settings:
    work_tokens: int = 8192
    context: int = 40960
    temperature: float = 1.0


@dataclass
class AgentState:
    """Keep one worker’s sampled tokens and inserted context aligned with its mask and logprobs."""

    name: str
    tokens: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    work_generated: int = 0
    end: str = ""

    def append_sample(self, ids, logprobs):
        if len(ids) != len(logprobs):
            raise ValueError("one logprob is required per sampled token")
        self.tokens.extend(ids)
        self.mask.extend([1] * len(ids))
        self.logprobs.extend(logprobs)
        self.work_generated += len(ids)

    def append_context(self, ids):
        self.tokens.extend(ids)
        self.mask.extend([0] * len(ids))
        self.logprobs.extend([0.0] * len(ids))

    def sampled_turns(self):
        """Yield each sampled span with its preceding context as a TRL training turn."""
        start = 0
        for sampled, span in groupby(self.mask):
            end = start + sum(1 for _ in span)
            if sampled:
                yield {
                    "prompt_ids": self.tokens[:start],
                    "output_ids": self.tokens[start:end],
                    "output_log_probs": self.logprobs[start:end],
                }
            start = end


async def run_agent(actor, problem, workshop, sampler, chat, settings):
    """Run one worker until its budget runs out or the shared episode ends."""
    st = AgentState(actor)
    st.append_context(chat.prompt(opening(problem, actor)))
    # Every worker participates in the initial sample (one training row per worker).
    while not st.work_generated or not workshop.reason:
        room = min(settings.work_tokens - st.work_generated, settings.context - len(st.tokens))
        if room <= 0:
            if not st.work_generated:
                raise ValueError("initial prompt leaves no room for sampled tokens")
            st.end = "token_limit" if st.work_generated == settings.work_tokens else "context_limit"
            break
        ids, lps = await sampler.generate(st.tokens, room)
        if not 0 < len(ids) <= room:
            raise ValueError("invalid sampled token or logprob count")
        st.append_sample(ids, lps)
        if workshop.reason:
            break  # keep tokens already sampled in flight; discard stale actions
        results = []
        for call in chat.tool_calls(ids):
            results.append(workshop.run(st.name, call))
            if workshop.reason:
                break
        if workshop.reason:
            break
        if len(ids) == room:
            continue  # Calls are committed, but this worker has no budget for another turn.
        updates = await workshop.receive_updates(actor, wait=not results)
        if workshop.reason:
            break
        messages = turn_messages(actor, results, updates, workshop.inventories[actor], workshop.remaining_order)
        st.append_context(chat.then(messages, ids[-1]))
    st.end = st.end or workshop.reason
    workshop.finish(st.name)
    return st


def compute_reward(delivered_fraction: float, failed_actions: int, transfers: int, min_transfers: int) -> float:
    """Score the delivered fraction with a penalty for failed actions and excess transfers."""
    wasted_actions = failed_actions + max(0, transfers - min_transfers)
    return delivered_fraction * (1 - 0.01 * wasted_actions)


@dataclass(frozen=True)
class TeamResult:
    success: bool
    tokens: int
    reward: float
    requested_items_delivered_fraction: float
    all_idle: int
    transfers: int
    messages: int
    broadcasts: int
    failed_actions: int
    failed_messages: int
    failed_transfers: int
    failed_crafts: int
    action_limit: int
    surplus: int
    insufficient_materials: int

    @classmethod
    def from_episode(cls, problem, workshop, agents):
        tokens = sum(agent.work_generated for agent in agents)
        transfers = sum(e["ok"] and e["tool"] == "transfer" for e in workshop.events)
        recipients = [e["arguments"]["to"] for e in workshop.events if e["ok"] and e["tool"] == "message"]
        remaining = sum(workshop.remaining_order.values())
        requested_items_delivered_fraction = 1 - remaining / sum(problem.order.values())
        failed_tools = [event["tool"] for event in workshop.events if not event["ok"]]
        return cls(
            success=remaining == 0,
            tokens=tokens,
            reward=compute_reward(requested_items_delivered_fraction, len(failed_tools), transfers, problem.min_transfers),
            requested_items_delivered_fraction=requested_items_delivered_fraction,
            all_idle=int(workshop.reason == "all_idle"),
            transfers=transfers,
            messages=len(recipients),
            broadcasts=recipients.count("all"),
            failed_actions=len(failed_tools),
            failed_messages=failed_tools.count("message"),
            failed_transfers=failed_tools.count("transfer"),
            failed_crafts=failed_tools.count("craft"),
            action_limit=int(workshop.reason == "action_limit"),
            surplus=sum(e.get("surplus", False) for e in workshop.events),
            insufficient_materials=int(workshop.reason == "insufficient_materials"),
        )


@dataclass
class Episode:
    problem: Problem
    agents: list[AgentState]
    workshop: Workshop
    result: TeamResult

    def summary(self, with_tokens=False):
        agents = []
        for st in self.agents:
            data = {
                "name": st.name,
                "initial_inventory": self.problem.inventories[st.name].copy(),
                "work": st.work_generated,
                "end": st.end,
            }
            if with_tokens:
                data.update(tokens=st.tokens, mask=st.mask, logprobs=st.logprobs)
            agents.append(data)
        return dict(
            problem=self.problem.id,
            order=self.problem.order.copy(),
            remaining=self.workshop.remaining_order.copy(),
            agents=agents,
            reason=self.workshop.reason,
            events=self.workshop.events,
            **asdict(self.result),
        )


async def run_team(sampler: Sampler, chat: Chat, problem: Problem, s: Settings | None = None) -> Episode:
    """Run the three workers concurrently in one workshop and return their shared episode."""
    settings = s or Settings()
    workshop = Workshop(problem)
    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(run_agent(name, problem, workshop, sampler, chat, settings)) for name in WORKERS]
    agents = [task.result() for task in tasks]
    return Episode(problem, agents, workshop, TeamResult.from_episode(problem, workshop, agents))
