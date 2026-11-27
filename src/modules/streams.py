from __future__ import annotations


EXPERTS = ("simulator", "policy", "evaluator")
EXPERT_OF = {
    "observation": "simulator",
    "future": "simulator",
    "action": "policy",
    "action_noisy": "policy",
    "action_clean": "policy",
    "value": "evaluator",
}
STREAM_ORDER = ("observation", "action", "action_noisy", "action_clean", "future", "value")
VISIBLE_STREAMS = {
    "action": ("observation", "action"),
    "future": ("observation", "action", "future"),
    "value": ("observation", "action", "future", "value"),
}
PACKED_VISIBLE_STREAMS = {
    "observation": ("observation",),
    "action_noisy": ("observation", "action_noisy"),
    "action_clean": ("observation", "action_clean"),
    "future": ("observation", "action_clean", "future"),
}


def expert_of(stream: str) -> str:

    return EXPERT_OF[stream]


def visible_key_streams(query: str, keys: list[str] | tuple[str, ...]) -> tuple[str, ...]:

    packed = query in ("action_noisy", "action_clean") or any(key in ("action_noisy", "action_clean") for key in keys)
    visibility = PACKED_VISIBLE_STREAMS if packed else VISIBLE_STREAMS
    allowed = set(visibility.get(query, (query,)))
    return tuple(key for key in keys if key in allowed)
