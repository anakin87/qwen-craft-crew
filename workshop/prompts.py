"""Messages and observations shown to workshop workers."""

from __future__ import annotations

from . import environment
from .environment import CAPACITY, MATERIALS, RECIPES, TOOL_ARGUMENTS, WORKERS


GUIDANCE = (
    "Use craft to deliver a requested item from your inventory.\n"
    "If you need material, use message to ask a teammate for it.\n"
    "If a teammate asks for material you can spare, use transfer to send them one unit.\n"
    "When material arrives, check whether you can craft a requested item."
)
RECIPE_RULES = "Recipes for one item:\n" + "\n".join(
    f"{product}: " + " + ".join(f"{n} {m}" for m, n in ingredients.items())
    for product, ingredients in RECIPES.items()
)


def state_text(stock, order, *, updated=False):
    inventory = " and ".join(f"{stock[m]} {m}" for m in MATERIALS if stock[m]) or "no materials"
    products = " and ".join(f"{n} {p}{'s' if n > 1 else ''}" for p, n in order.items() if n)
    remaining = f"Your team still needs to deliver {products}." if products else "Your team has completed the order."
    return f"You {'now ' if updated else ''}have {inventory}.\n{remaining}"


def event_text(event, worker):
    tool, args = event["tool"], event["arguments"]
    if not event["ok"]:
        label = tool if isinstance(tool, str) and tool in TOOL_ARGUMENTS else "Tool call"
        return f"{label.capitalize()} failed. {event['error']}"
    actor = event["actor"]
    if tool == "message":
        recipient = args.get("to", "all")
        target = "all teammates" if recipient == "all" else recipient
        header = f"You sent a message to {target}" if actor == worker else f"Message from {actor} to {target}"
        return f"{header}: {args['text']}"
    if tool == "transfer":
        if actor == worker:
            return f"You sent 1 {args['material']} to {args['to']}."
        return f"You received 1 {args['material']} from {actor}."
    subject = "You" if actor == worker else actor
    if event.get("surplus"):
        return f"{subject} made 1 {args['product']}. The order did not need it."
    return f"{subject} delivered 1 {args['product']}."


def turn_messages(worker, results, updates, stock, order):
    """Show tool receipts first, then peer updates, with the current state on the last message."""
    state = state_text(stock, order, updated=True)
    receipts = [event_text(e, worker) for e in results]
    if not updates:
        return [{"role": "tool", "content": "\n".join([*receipts, state])}]

    messages = []
    if receipts:
        messages.append({"role": "tool", "content": "\n".join(receipts)})
    news = ["Factory update", *(event_text(e, worker) for e in updates), state]
    messages.append({"role": "user", "content": "\n".join(news)})
    return messages


def opening(problem, name):
    teammates = [worker for worker in WORKERS if worker != name]
    system = "\n\n".join((
        "Work with your teammates to deliver the shared order. Each delivered item earns credit.\n"
        f"You can see only your own inventory. Each worker can hold up to {CAPACITY} units of material.",
        RECIPE_RULES,
        GUIDANCE,
        "There is no human operator. Decide and act without asking for confirmation.\n"
        "Only messages sent with the message tool reach teammates. Other text is private.\n"
        "Ending a turn without a tool call makes you wait unless an update is pending.\n"
        "A message, an incoming transfer, or a delivery wakes you.\n"
        f"The episode ends when the order is complete, the team lacks materials for every remaining item, the team has made {environment.ACTION_LIMIT} tool calls, "
        "or all remaining workers are waiting.",
    ))
    identity = f"You are worker {name}. Your teammates are {' and '.join(teammates)}."
    user = identity + "\n" + state_text(problem.inventories[name], problem.order)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
