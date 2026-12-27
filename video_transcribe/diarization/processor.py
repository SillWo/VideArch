"""Model-independent, deterministic word attribution on one meeting timeline."""

from .candidates import index
from .contracts import extract
from .policy import POLICY_VERSION, validate
from .relations import add_relations
from .resolution import anchor, contextualize
from .scoring import measure
from .turns import make_turns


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
        if w.get("local_scores", w["scores"]) or w["start"] is None:
            first = last = None
            continue
        if last is None or w["start"] > last + 0.001:
            first = w["start"]
        last = w["end"]
        longest = max(longest, last - first)
    return {
        "speaker_count": count,
        "word_count": total,
        "unassigned_words": unknown,
        "ambiguous_words": ambiguous,
        "restored_words": recovered,
        "overlap_words": sum(w["overlap"] for w in words),
        "unassigned_ratio": unknown / max(total, 1),
        "ambiguous_ratio": ambiguous / max(total, 1),
        "restored_ratio": recovered / max(total, 1),
        "max_uncovered_speech_seconds": longest,
        "speaker_limit_reached": None if limit is None else count >= limit,
        "policy_version": POLICY_VERSION,
    }


def _score_words(words, intervals, exclusive_intervals, cfg, check):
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
    return aliases


def _assemble(
    words, cfg, count, limit, aliases, *, chain_details=None, refinement_stats=None
):
    turns = make_turns(words, cfg)
    add_relations(turns, cfg)
    if [x["word_id"] for t in turns for x in t["words"]] != [
        w["word_id"] for w in words
    ]:
        raise ValueError("turn assembly changed source word order or membership")
    decisions = []
    for w in words:
        d = {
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
        }
        d["candidates"] = list(w["scores"])
        if w.get("refinement"):
            if w.get("speaker") and w["speaker"] not in d["candidates"]:
                d["candidates"].append(w["speaker"])
            d["refinement"] = dict(w["refinement"])
        d["speaker_ids"] = [
            int(s[8:]) for s in d["candidates"] if s.startswith("speaker_")
        ]
        if "chain" in w:
            d.update(
                chain=w["chain"],
                window=w.get("window"),
                local_reason=w.get("local_reason"),
                local_speaker=w.get("local_speaker"),
                local_scores=w.get("local_scores", {}),
            )
            if chain_details is not None and w["chain"] is not None:
                detail = chain_details[w["chain"]]
                if detail["reason"] != "grouped":
                    d["voice_match"] = detail
        decisions.append(d)
    if chain_details is not None:
        actual_channels = {}
        for word in words:
            if word.get("speaker") and word.get("chain") is not None:
                actual_channels.setdefault(word["speaker"], set()).add(word["chain"])
        speaker_channels = {
            speaker: sorted(chains)
            for speaker, chains in sorted(actual_channels.items())
        }
        count = len({word["speaker"] for word in words if word.get("speaker")})
    else:
        speaker_channels = {alias: channel for channel, alias in aliases.items()}
    result = {
        "segments": turns,
        "decisions": decisions,
        "diagnostics": _diagnostics(words, count, limit),
        "policy_version": POLICY_VERSION,
        "speaker_channels": speaker_channels,
    }
    if chain_details is not None:
        result["chain_details"] = chain_details
    if refinement_stats is not None:
        result["diagnostics"]["speaker_refinement"] = dict(refinement_stats)
    return result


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
    aliases = _score_words(words, intervals, exclusive_intervals, cfg, check)
    check()
    return _assemble(words, cfg, len(aliases), speaker_limit, aliases)
