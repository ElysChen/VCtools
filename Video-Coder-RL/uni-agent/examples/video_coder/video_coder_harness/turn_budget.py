"""One convention for interactive messages and replay: include the upcoming turn."""

import json


def turn_state(limit, used, can_submit, finish_turns=10, reserve_turns=4):
    if not 1 <= reserve_turns <= finish_turns or limit < 0 or used < 0:
        raise ValueError("Invalid agent turn limits")
    remaining = max(0, limit - used) if limit else None
    priority = "build"
    if remaining is not None:
        if remaining == 0:
            priority = "exhausted"
        elif remaining <= reserve_turns:
            priority = "submit" if can_submit else "reserve"
        elif remaining <= finish_turns:
            priority = "finish"
    return dict(
        next_turn=None if remaining == 0 else used + 1,
        limit=limit or None,
        remaining_including_next=remaining,
        can_submit=bool(can_submit),
        priority=priority,
    )


def state_for(agent, used, can_submit):
    return turn_state(
        agent["step_limit"], used, can_submit, agent.get("finish_turns", 10), agent.get("reserve_turns", 4)
    )


def first_turn(config):
    state = state_for(config, 0, False)
    if not state["limit"]:
        return "Turn 1. No fixed turn limit. Submission costs one turn."
    n = state["limit"]
    return f"Turn 1/{n}. {n} turns left including this one. Submission costs one turn."


def correction(state):
    return "\nturn_budget: " + json.dumps(state, separators=(",", ":"))
