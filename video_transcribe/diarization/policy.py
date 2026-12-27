"""Conservative, overridable algorithm thresholds."""

import math

POLICY_VERSION = "speaker-attribution-3"
DEFAULTS = {
    "min_coverage": 0.55,
    "min_duration": 0.12,
    "min_margin": 0.18,
    "edge_coverage": 0.20,
    "edge_duration": 0.10,
    "bridge_max_words": 2,
    "bridge_max_duration": 1.2,
    "turn_pause": 0.8,
    "unknown_pause": 0.35,
    "long_turn": 30.0,
    "short_response": 1.2,
    "overlap_pause": 0.45,
}


def validate(policy):
    p = {**DEFAULTS, **(policy or {})}
    if set(p) - set(DEFAULTS):
        raise ValueError(
            "unknown policy keys: " + ", ".join(sorted(set(p) - set(DEFAULTS)))
        )
    for k, v in p.items():
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
        ):
            raise ValueError(f"invalid policy value: {k}")
    if p["min_coverage"] > 1 or p["edge_coverage"] > 1 or p["min_margin"] > 1:
        raise ValueError("ratio policy must be <= 1")
    if p["bridge_max_words"] != int(p["bridge_max_words"]):
        raise ValueError("bridge_max_words must be integer")
    return p
