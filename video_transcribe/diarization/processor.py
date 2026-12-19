"""Model-independent, deterministic word attribution on one meeting timeline."""

from .contracts import extract
from .policy import POLICY_VERSION, validate
from .candidates import index
from .scoring import measure
from .resolution import anchor, contextualize
from .turns import make_turns
from .relations import add_relations


def _diagnostics(words, count, limit):
    total = len(words)
    unknown = sum(w["speaker"] is None for w in words)
    ambiguous = sum(w["reason"] == "ambiguous" for w in words)
    recovered = sum(
        w["reason"] in {"supported_edge", "bridged_internal_gap"} for w in words
    )
    longest = 0.0
    first = last = None
    for w in words:
        if w["scores"] or w["start"] is None:
            first = last = None
            continue
        if last is None or w["start"] > last + 0.001:
            first = w["start"]
        last = w["end"]
        longest = max(longest, last - first)
    return dict(
        speaker_count=count,
        word_count=total,
        unassigned_words=unknown,
        ambiguous_words=ambiguous,
        restored_words=recovered,
        overlap_words=sum(w["overlap"] for w in words),
        unassigned_ratio=unknown / max(total, 1),
        ambiguous_ratio=ambiguous / max(total, 1),
        restored_ratio=recovered / max(total, 1),
        max_uncovered_speech_seconds=longest,
        speaker_limit_reached=None if limit is None else count >= limit,
        policy_version=POLICY_VERSION,
    )


def process(
    segments,
    intervals,
    *,
    parts=None,
    policy=None,
    exclusive_intervals=None,
    cancelled=None,
    speaker_limit=None,
):
    """Return canonical turns, separate per-word evidence and a small diagnostic summary."""

    def check():
        if cancelled and cancelled():
            raise InterruptedError("speaker attribution cancelled")

    check()
    cfg = validate(policy)
    words, _ = extract(segments, parts)
    tracks = index(intervals)
    exclusive = index(exclusive_intervals or [])
    if set(exclusive[0]) - set(tracks[0]):
        raise ValueError("exclusive intervals refer to an unknown speaker")
    channels = sorted(tracks[0], key=lambda s: (tracks[1][s][0], type(s).__name__, s))
    aliases = {s: f"speaker_{i}" for i, s in enumerate(channels, 1)}
    for i, w in enumerate(words):
        if i % 256 == 0:
            check()
        (
            w["scores"],
            w["margin"],
            w["overlap"],
            w["overlap_pairs"],
            w["activity_order"],
        ) = measure(w, tracks, exclusive, aliases)
        w["speaker"], w["reason"] = anchor(w, cfg)
    contextualize(words, cfg)
    check()
    turns = make_turns(words, cfg)
    add_relations(turns, cfg)
    if [x["word_id"] for t in turns for x in t["words"]] != [
        w["word_id"] for w in words
    ]:
        raise ValueError("turn assembly changed source word order or membership")
    decisions = [
        {
            **{
                k: w[k]
                for k in (
                    "word_id",
                    "segment_id",
                    "word_index",
                    "speaker",
                    "reason",
                    "overlap",
                    "overlap_pairs",
                    "activity_order",
                    "scores",
                    "margin",
                )
            },
            "candidates": list(w["scores"]),
            "speaker_ids": [int(s[8:]) for s in w["scores"]],
        }
        for w in words
    ]
    return {
        "segments": turns,
        "decisions": decisions,
        "diagnostics": _diagnostics(words, len(aliases), speaker_limit),
        "policy_version": POLICY_VERSION,
        "speaker_channels": {alias: channel for channel, alias in aliases.items()},
    }
