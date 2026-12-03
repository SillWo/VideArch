"""Read-only inspection of explicitly selected media files."""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .archive import _read


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _embedded_time(candidates: Any) -> dict:
    """Resolve only timezone-aware embedded creation candidates."""
    accepted = []
    unzoned = []
    for candidate in candidates if isinstance(candidates, list) else []:
        if not isinstance(candidate, dict):
            continue
        provenance = str(candidate.get("provenance", "")).casefold()
        if provenance not in {"ffprobe", "embedded", "embedded_metadata"}:
            continue
        value = candidate.get("raw_value") or candidate.get("value") or candidate.get("timestamp")
        if not isinstance(value, str):
            continue
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if candidate.get("timezone_known") is False or parsed.tzinfo is None or parsed.utcoffset() is None:
            unzoned.append(candidate)
            continue
        accepted.append((parsed.astimezone(timezone.utc), candidate))
    if unzoned:
        all_candidates = [raw for _, raw in accepted] + unzoned
        unzoned_values = {item.get("raw_value") or item.get("value") or item.get("timestamp") for item in unzoned}
        return {"status": "ambiguous" if accepted or len(unzoned_values) > 1 else "unknown", "value": None,
                "candidates": all_candidates}
    if not accepted:
        return {"status": "unknown", "value": None, "candidates": []}
    distinct = {instant for instant, _ in accepted}
    if len(distinct) > 1:
        return {"status": "ambiguous", "value": None,
                "candidates": [raw for _, raw in accepted]}
    instant = accepted[0][0]
    return {"status": "known", "value": instant.isoformat(),
            "candidates": [raw for _, raw in accepted]}


def inspect_media_files(root: str | Path, paths: list[str | Path], *,
                        probe: Callable[[str | Path], dict] | None = None) -> dict:
    """Hash and probe only the requested files; never constructs an archive."""
    if not isinstance(paths, (list, tuple)):
        raise TypeError("paths must be an ordered list")
    base = Path(root).expanduser().absolute()
    if probe is None:
        from .media import probe_media
        probe = probe_media
    manifests = []
    meeting_root = base / "meetings"
    if meeting_root.is_dir():
        for path in meeting_root.glob("*/manifest.json"):
            manifest = _read(path)
            if isinstance(manifest, dict):
                manifests.append(manifest)
    records = []
    for raw_path in paths:
        candidate = Path(raw_path).expanduser()
        if candidate.is_symlink():
            raise ValueError(f"Symlink media paths are not accepted: {candidate}")
        source = candidate.resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"Media path is not a file: {source}")
        digest = _sha(source)
        try:
            metadata = probe(source) or {}
            if not isinstance(metadata, dict):
                raise TypeError("probe must return a mapping")
        except Exception as exc:
            metadata = {"probe_error": f"{type(exc).__name__}: {exc}"}
        time_info = _embedded_time(metadata.get("creation_candidates", metadata.get("date_candidates", [])))
        matches = []
        for manifest in manifests:
            if manifest.get("schema_version") == 2:
                for part in manifest.get("parts", []):
                    if (part.get("source") or {}).get("sha256") == digest:
                        matches.append({"recording_id": manifest.get("recording_id"), "title": manifest.get("title"),
                                        "part_id": part.get("part_id"), "schema_version": 2})
            elif (manifest.get("source") or {}).get("sha256") == digest:
                matches.append({"recording_id": manifest.get("recording_id"), "title": manifest.get("title"),
                                "part_id": None, "schema_version": manifest.get("schema_version", 1)})
        records.append({"path": str(source), "filename": source.name, "sha256": digest,
                        "size_bytes": source.stat().st_size, "probe": metadata,
                        "recording_time": time_info, "matches": matches})
    adjacency = []
    for left, right in zip(records, records[1:]):
        a, b = left["recording_time"], right["recording_time"]
        duration = left["probe"].get("duration_seconds")
        reason = None
        gap = None
        if a["status"] != "known" or b["status"] != "known":
            reason = "unknown_time"
        elif not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
            reason = "unknown_duration"
        else:
            start = datetime.fromisoformat(a["value"]).astimezone(timezone.utc)
            next_start = datetime.fromisoformat(b["value"]).astimezone(timezone.utc)
            gap = (next_start - start).total_seconds() - float(duration)
            if gap < 0:
                reason = "overlap"
            elif gap > 60:
                reason = "gap"
            else:
                reason = "adjacent"
        adjacency.append({"from_index": len(adjacency), "to_index": len(adjacency) + 1,
                          "gap_seconds": gap, "eligible": reason == "adjacent", "reason": reason})
    return {"files": records, "adjacency": adjacency}
