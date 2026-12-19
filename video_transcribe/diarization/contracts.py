"""Input validation and canonical meeting-time word extraction."""

import math


def finite(x):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("time values must be finite")
    return x


def extract(segments, parts):
    ps = list(parts or [])
    byid = {str(p["part_id"]): p for p in ps}
    if len(byid) != len(ps):
        raise ValueError("duplicate part_id")
    last_end = 0.0
    for p in ps:
        off = finite(p["offset_seconds"])
        dur = finite(p["duration_seconds"])
        if off is None or dur is None or off < last_end - 1e-6 or dur <= 0:
            raise ValueError("invalid part map")
        last_end = off + dur
    words = []
    for si, s0 in enumerate(segments):
        s = dict(s0)
        sid = str(s.get("id", f"segment-{si + 1}"))
        ws = s.get("words")
        ws = list(ws) if isinstance(ws, list) else []
        original = str(s.get("text") or "")
        joined = "".join(str(w.get("text", "")) for w in ws)
        exact = bool(original) and joined.strip() == original.strip()
        # Whole segment retained as a fallback word when words are absent or text mismatches.
        if not ws or (
            s.get("text") and "".join(joined.split()) != "".join(str(s["text"]).split())
        ):
            ws = [
                {
                    "text": s.get("text", ""),
                    "start": s.get("start"),
                    "end": s.get("end"),
                    "_fallback": True,
                }
            ]
        for wi, w0 in enumerate(ws):
            w = dict(w0)
            try:
                a = finite(w.get("start"))
                b = finite(w.get("end"))
                if a is None or b is None or a < 0 or b <= a:
                    a = b = None
            except (TypeError, ValueError):
                a = b = None
            part = s.get("part_id", w.get("part_id"))
            if (
                part is not None
                and str(part) in byid
                and a is not None
                and a < float(byid[str(part)]["offset_seconds"])
            ):
                off = float(byid[str(part)]["offset_seconds"])
                a += off
                if b is not None:
                    b += off
            if part is None and a is not None:
                # Infer by global ASR start against ordered part extents.
                matches = [
                    p
                    for p in ps
                    if float(p["offset_seconds"])
                    <= a
                    < float(p["offset_seconds"]) + float(p["duration_seconds"])
                ]
                if matches:
                    part = matches[0]["part_id"]
                elif ps:
                    part = (
                        ps[-1]["part_id"]
                        if a
                        >= float(ps[-1]["offset_seconds"])
                        + float(ps[-1]["duration_seconds"])
                        else None
                    )
            if part is not None and str(part) not in byid:
                raise ValueError(f"unknown part_id: {part}")
            words.append(
                {
                    "word_id": str(w.get("word_id", f"{sid}:word-{wi + 1}")),
                    "segment_id": sid,
                    "segment_index": si,
                    "word_index": wi,
                    "text": str(w.get("text", "")),
                    "start": a,
                    "end": b,
                    "part_id": part,
                    "fallback": bool(w.get("_fallback")),
                    "separator": ""
                    if (wi and exact) or w.get("no_space_before")
                    else " ",
                }
            )
    ids = [w["word_id"] for w in words]
    if len(set(ids)) != len(ids):
        raise ValueError("word_id values must be unique")
    return words, byid
