"""Windowed diarization with cross-window voice chain grouping."""

from copy import deepcopy

from .contracts import extract
from .policy import validate
from .processor import _assemble, _score_words
from .windows import link_windows


def process_windowed(
    segments, windows, *, vectorize, parts=None, policy=None, cancelled=None
):
    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("speaker attribution cancelled")

    check()
    if not windows:
        raise ValueError("windows must be non-empty")
    cfg = validate(policy)
    words, _ = extract(segments, parts)
    mappings, conflicts, spans = link_windows(windows, cancelled=cancelled)
    chosen = {}
    first = {}

    for wi, win in enumerate(windows):
        check()
        ctx = [
            dict(x)
            for x in words
            if x["start"] is not None
            and x["end"] > win["l"] - 0.8
            and x["start"] < win["h"] + 0.8
        ]
        aliases = _score_words(ctx, win["ts"], None, cfg, check)
        table = {
            alias: mappings[wi][c] for c, alias in aliases.items() if c in mappings[wi]
        }
        for local in ctx:
            if (
                local["start"] is None
                or not win["start"] <= (local["start"] + local["end"]) / 2 < win["end"]
            ):
                continue
            chain = table.get(local["speaker"])
            chosen[local["word_id"]] = (local, table, chain, win["i"])
            if chain is not None and local["speaker"] is not None:
                first[chain] = min(first.get(chain, local["start"]), local["start"])

    seconds = {
        chain: sum(b - a for a, b in spans.get(chain, [])) / 100 for chain in first
    }
    requested = {chain: spans[chain] for chain in sorted(first) if spans.get(chain)}
    vectors = vectorize(requested) if requested else {}
    from .grouping import group_chains

    labels, details = group_chains(
        first, seconds, vectors or {}, conflicts, cancelled=cancelled
    )

    chain_alias = {
        chain: f"speaker_{labels[chain]}"
        for chain in first
        if labels.get(chain) is not None
    }
    for word in words:
        word["_windowed"] = True
        selected = chosen.get(word["word_id"])
        if selected is None:
            word.update(
                scores={},
                margin=0.0,
                overlap=False,
                overlap_pairs=[],
                activity_order=[],
                speaker=None,
                reason="no_time" if word["start"] is None else "no_window",
            )
            continue
        local, table, chain, window_id = selected
        remap = {
            alias: chain_alias[c]
            for alias, c in table.items()
            if labels.get(c) is not None
        }
        scores = {}
        for alias, value in local["scores"].items():
            global_alias = remap.get(alias)
            if global_alias is None:
                continue
            if global_alias not in scores:
                scores[global_alias] = dict(value)
                continue
            combined = scores[global_alias]
            # Distinct local channels cover disjoint time, so their evidence adds cleanly.
            combined["duration"] += value["duration"]
            combined["fraction"] += value["fraction"]
        word.update(
            scores=scores,
            margin=local["margin"],
            overlap=local["overlap"],
            overlap_pairs=[
                {"speakers": [remap[a], remap[b]], "duration": p["duration"]}
                for p in local["overlap_pairs"]
                for a, b in [p["speakers"]]
                if a in remap and b in remap
            ],
            activity_order=[remap[a] for a in local["activity_order"] if a in remap],
            window=window_id,
            local_reason=local["reason"],
            local_speaker=local["speaker"],
            local_scores=deepcopy(local["scores"]),
            chain=chain,
        )
        if chain is None:
            word["speaker"] = None
            word["reason"] = local["reason"]
        elif labels.get(chain) is None:
            word["speaker"] = None
            word["reason"] = "voice_" + details[chain]["reason"]
        else:
            word["speaker"] = chain_alias[chain]
            word["reason"] = local["reason"]

    return _assemble(
        words,
        cfg,
        len(set(chain_alias.values())),
        None,
        chain_alias,
        chain_details=details,
    )
