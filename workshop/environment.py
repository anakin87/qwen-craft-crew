"""Workshop rules, actions, events and worker coordination."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


WORKERS = ("A", "B", "C")
MATERIALS = ("wood", "metal", "brick")
RECIPES = {
    "chair": {"wood": 1, "metal": 1},
    "wall": {"brick": 2},
    "house": {"wood": 2, "metal": 1, "brick": 1},
    "shelf": {"wood": 2, "metal": 2},
}
PRODUCTS = tuple(RECIPES)
CAPACITY = 6
ACTION_LIMIT = 30


@dataclass(frozen=True)
class Problem:
    id: int
    inventories: dict[str, dict[str, int]]
    order: dict[str, int]
    min_transfers: int

    @classmethod
    def from_row(cls, row):
        inventories = {
            name: {m: stock.get(m, 0) for m in MATERIALS}
            for name, stock in zip(WORKERS, row["inventories"], strict=True)
        }
        return cls(row["id"], inventories, {p: row["order"].get(p, 0) for p in PRODUCTS}, row["min_transfers"])


class Workshop:
    """Each tool call commits synchronously on the rollout's event loop."""

    def __init__(self, problem):
        self.inventories = {name: stock.copy() for name, stock in problem.inventories.items()}
        self.remaining_order = problem.order.copy()
        self.active = set(WORKERS)
        self._inbox = {name: [] for name in WORKERS}
        self.events = []
        self._waiting: dict[str, asyncio.Event] = {}
        self._all_idle = False
        self._insufficient_materials = False

    @property
    def reason(self):
        if not any(self.remaining_order.values()):
            return "complete"
        if self._insufficient_materials:
            return "insufficient_materials"
        if len(self.events) >= ACTION_LIMIT:
            return "action_limit"
        if self._all_idle:
            return "all_idle"
        if not self.active:
            return "workers_finished"
        return None

    async def receive_updates(self, name, *, wait):
        """Drain the inbox, optionally sleeping until a peer update or the end of the episode."""
        if wait and not self._inbox[name] and not self.reason:
            wake = asyncio.Event()
            self._waiting[name] = wake
            self._check_waiters()
            await wake.wait()
        updates = self._inbox[name]
        self._inbox[name] = []
        return updates

    def finish(self, name):
        self.active.remove(name)
        self._check_waiters()

    def _check_waiters(self):
        if self.active and self.active == self._waiting.keys():
            self._all_idle = True
        if self.reason:
            for wake in self._waiting.values():
                wake.set()
            self._waiting.clear()

    def _record(self, name, tool, args, recipients=(), *, error=None):
        event = {"actor": name, "tool": tool, "arguments": args, "ok": error is None}
        if error:
            event["error"] = error
        self.events.append(event)
        for recipient in recipients:
            self._inbox[recipient].append(event)
            # Count a notified worker as runnable even before its coroutine resumes.
            wake = self._waiting.pop(recipient, None)
            if wake is not None:
                wake.set()
        self._check_waiters()
        return event

    def _require_active(self, name):
        if self.reason or name not in self.active:
            raise RuntimeError("action after worker or episode termination")

    def message(self, name, to, text):
        self._require_active(name)
        peers = self.active - {name}
        recipients = [peer for peer in peers if to in ("all", peer)]
        args = {"to": to, "text": text}
        if not recipients:
            reason = "No teammates are available." if to == "all" else "Choose one active teammate or all."
            return self._record(name, "message", args, error=reason)
        if not text.strip():
            return self._record(name, "message", args, error="The message is empty.")
        return self._record(name, "message", args, recipients)

    def transfer(self, name, to, material):
        self._require_active(name)
        args = {"to": to, "material": material}
        if to not in self.active or to == name:
            return self._record(name, "transfer", args, error="Choose one active teammate other than yourself.")
        if material not in MATERIALS:
            return self._record(name, "transfer", args, error=f"Choose one material: {', '.join(MATERIALS)}.")
        sender, receiver = self.inventories[name], self.inventories[to]
        if not sender[material]:
            return self._record(name, "transfer", args, error=f"You have no {material} to send.")
        if sum(receiver.values()) >= CAPACITY:
            return self._record(name, "transfer", args, error=f"{to}'s inventory is full.")
        sender[material] -= 1
        receiver[material] += 1
        return self._record(name, "transfer", args, [to])

    def craft(self, name, product):
        self._require_active(name)
        args = {"product": product}
        if product not in PRODUCTS:
            return self._record(name, "craft", args, error=f"Choose one product: {', '.join(PRODUCTS)}.")
        stock = self.inventories[name]
        recipe = RECIPES[product]
        missing = " and ".join(f"{n - stock[m]} more {m}" for m, n in recipe.items() if stock[m] < n)
        if missing:
            return self._record(name, "craft", args, error=f"You need {missing} to make a {product}.")
        for material, count in recipe.items():
            stock[material] -= count
        requested = self.remaining_order[product] > 0
        if requested:
            self.remaining_order[product] -= 1
        total = {m: sum(stock[m] for stock in self.inventories.values()) for m in MATERIALS}
        self._insufficient_materials = not any(
            count and all(total[m] >= n for m, n in RECIPES[p].items())
            for p, count in self.remaining_order.items()
        )
        event = self._record(name, "craft", args, self.active - {name} if requested else ())
        if not requested:
            event["surplus"] = True
        return event

    def run(self, name, call):
        call = call if isinstance(call, dict) else {}
        tool, args = call.get("name"), call.get("arguments")
        if not isinstance(tool, str):
            reason = "Use a tool call with a name and arguments."
        elif tool not in TOOL_ARGUMENTS:
            reason = f"Choose one tool: {', '.join(TOOL_ARGUMENTS)}."
        elif (not isinstance(args, dict) or args.keys() != TOOL_ARGUMENTS[tool]
              or not all(isinstance(value, str) for value in args.values())):
            fields = " and ".join(sorted(TOOL_ARGUMENTS[tool]))
            reason = f"Use {tool} with {fields} as text."
        else:
            return getattr(self, tool)(name, **args)

        self._require_active(name)
        return self._record(name, tool, args, error=reason)


def tool(name, description, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in properties.items()},
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool("message", "Send a message.", to="Single teammate name or all", text="Message body"),
    tool("transfer", "Give one unit to a teammate.", to="Teammate name", material=", ".join(MATERIALS)),
    tool("craft", "Consume your own stock to make one product. Only requested units count toward the order.", product=", ".join(PRODUCTS)),
]


TOOL_ARGUMENTS = {t["function"]["name"]: set(t["function"]["parameters"]["required"]) for t in TOOLS}
