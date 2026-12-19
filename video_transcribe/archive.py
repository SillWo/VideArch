"""Atomic filesystem storage for recording packages."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import math
import sqlite3
import shutil
import threading
import uuid
from datetime import date as calendar_date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_NAMESPACE = uuid.UUID("f2e7a39c-97be-4c5b-a8c3-6a11fe7d0637")
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _read(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()


@contextlib.contextmanager
def _lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    key = str(root.resolve())
    with _LOCKS_GUARD:
        local = _LOCKS.setdefault(key, threading.RLock())
    with local:
        lock_path = root / ".archive.lock"
        with lock_path.open("a+b") as f:
            if os.name == "nt":
                import msvcrt
                f.seek(0, os.SEEK_END)
                if f.tell() == 0:
                    f.write(b"0"); f.flush()
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return calendar_date.fromisoformat(value).isoformat() if len(value) == 10 else None
    except ValueError:
        return None


def transcript_is_ready(manifest: dict) -> bool:
    """Whether a retained transcript can be handed to an agent without ASR."""
    stage=manifest.get("stages",{}).get("transcript",{})
    try: revision=int(manifest.get("transcript_revision",0))
    except (TypeError,ValueError): revision=0
    return stage.get("status") in {"ready","empty"} and revision>0


def technical_pipeline_is_ready(manifest: dict) -> bool:
    """Whether all technical outputs exist and the agent summary may be written."""
    stages = manifest.get("stages", {})
    terminology = stages.get("terminology")
    if isinstance(terminology, dict):
        if terminology.get("status") != "ready":
            return False
        if ("transcript_revision" in terminology and
                terminology.get("transcript_revision") != manifest.get("transcript_revision")):
            return False
    if stages.get("transcript", {}).get("status") not in {"ready", "empty"}:
        return False
    if stages.get("pipeline", {}).get("status") not in {"awaiting_summary", "ready"}:
        return False
    if stages.get("media", {}).get("status") != "ready" or stages.get("compression", {}).get("status") != "ready":
        return False
    frame_status = stages.get("frames", {}).get("status")
    if manifest.get("media", {}).get("kind") == "video":
        return frame_status in {"ready", "available"}
    return frame_status in {None, "ready", "available", "not_applicable"}


class RecordingArchive:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "meetings").mkdir(exist_ok=True)

    @staticmethod
    def _id(value: str) -> str:
        try:
            parsed = uuid.UUID(str(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid recording_id") from exc
        if str(parsed) != str(value).lower():
            raise ValueError("Invalid recording_id")
        return str(parsed)

    def directory(self, recording_id: str) -> Path:
        rid = self._id(recording_id)
        meetings = self.root / "meetings"
        path = meetings / rid
        if path.is_symlink() or not path.resolve().is_relative_to(meetings.resolve()):
            raise ValueError("Recording directory resolves outside archive")
        return path

    def get(self, recording_id: str) -> dict:
        manifest = _read(self.directory(recording_id) / "manifest.json")
        if not isinstance(manifest, dict):
            raise KeyError(recording_id)
        return manifest

    def import_file(self, path: str | Path, title: str | None = None) -> dict:
        source = Path(path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError("Source must be a file")
        digest = _sha(source)
        rid = str(uuid.uuid5(_NAMESPACE, digest))
        with _lock(self.root):
            if (self.root / ".deletions" / f"{rid}.json").exists():
                raise RuntimeError("Recording deletion is pending; import is blocked until cleanup completes")
            meetings = self.root / "meetings"
            for entry in meetings.glob("*/manifest.json"):
                old = _read(entry, {})
                if (old.get("source") or {}).get("sha256") == digest:
                    folder=entry.parent
                    media=old.get("media") or {}
                    rel=media.get("path")
                    valid=False
                    if media.get("present") and isinstance(rel,str) and rel:
                        candidate=folder.joinpath(*Path(rel).parts)
                        media_root=folder/"media"
                        valid=(not media_root.is_symlink() and candidate.resolve().is_relative_to(media_root.resolve())
                               and not candidate.is_symlink() and candidate.is_file())
                    if valid:
                        return old
                    media_dir=folder/"media"
                    media_dir.mkdir(parents=True,exist_ok=True)
                    target=media_dir/source.name
                    if target.exists():
                        target=media_dir/f"{digest[:12]}-{source.name}"
                    temp=target.with_name(target.name+f".{os.getpid()}.copying")
                    shutil.copy2(source,temp)
                    if _sha(temp)!=digest:
                        temp.unlink(missing_ok=True)
                        raise OSError("Source changed while it was being copied")
                    os.replace(temp,target)
                    old["media"]={**media,"path":target.relative_to(folder).as_posix(),
                                  "present":True,"kind":media.get("kind") or ("video" if source.suffix.lower() in {".mp4",".mkv",".mov",".webm",".avi",".m4v"} else "audio")}
                    old["revision"]=int(old.get("revision",0))+1
                    _atomic(entry,old)
                    return old
            folder = self.directory(rid)
            folder.mkdir(parents=True, exist_ok=True)
            media_dir = folder / "media"
            media_dir.mkdir(exist_ok=True)
            target = media_dir / source.name
            if target.exists():
                target = media_dir / f"{digest[:12]}-{source.name}"
            temp = target.with_name(target.name + f".{os.getpid()}.copying")
            shutil.copy2(source, temp)
            if _sha(temp) != digest:
                temp.unlink(missing_ok=True)
                raise OSError("Source changed while it was being copied")
            os.replace(temp, target)
            st = source.stat()
            candidates = []
            birth = getattr(st, "st_birthtime", None)
            if birth is not None:
                candidates.append({"value": datetime.fromtimestamp(birth, timezone.utc).isoformat(), "provenance": "filesystem_birthtime"})
            manifest = {
                "schema_version": 1, "recording_id": rid,
                "title": title or source.stem,
                "source": {"filename": source.name, "sha256": digest, "size_bytes": st.st_size,
                           "metadata": {"mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()},
                           "creation_candidates": candidates},
                "media": {"path": target.relative_to(folder).as_posix(), "present": True,
                          "kind": "video" if source.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"} else "audio"},
                "stages": {"transcript": {"status": "pending"}, "summary": {"status": "pending"}},
                "date": {"status": "unknown", "confirmed": None, "candidates": candidates},
                "revision": 1, "transcript_revision": 0,
            }
            _atomic(folder / "manifest.json", manifest)
            _atomic(folder / "transcript.json", {"segments": [], "execution": None})
            (folder / "transcript.md").write_text("", encoding="utf-8")
            return manifest

    def import_files(self, paths: list[str | Path], title: str | None = None) -> dict:
        """Import an ordered, multi-file recording as an independent package."""
        if not isinstance(paths, (list, tuple)) or len(paths) < 2:
            raise ValueError("At least two files are required for a composite recording")
        sources = [Path(p).expanduser().resolve(strict=True) for p in paths]
        if any(not p.is_file() for p in sources):
            raise ValueError("Every source must be a file")
        digests = [_sha(p) for p in sources]
        if len(set(digests)) != len(digests):
            raise ValueError("Composite recordings cannot contain duplicate file content")
        sequence_hash = hashlib.sha256(json.dumps(digests, separators=(",", ":")).encode()).hexdigest()
        rid = str(uuid.uuid5(_NAMESPACE, "composite:" + sequence_hash))
        with _lock(self.root):
            return self._import_files_locked(sources, digests, sequence_hash, rid, title)

    def _import_files_locked(self, sources, digests, sequence_hash, rid, title):
        if (self.root / ".deletions" / f"{rid}.json").exists():
            raise RuntimeError("Composite deletion is pending; import is blocked until cleanup completes")
        part_archive = RecordingArchive(self.directory(rid) / "parts")
        folder = self.directory(rid)
        existing = _read(folder / "manifest.json")
        if isinstance(existing, dict) and existing.get("source", {}).get("sha256") == sequence_hash:
            return existing
        refs, offset = [], 0.0
        for source, digest in zip(sources, digests):
            part = part_archive.import_file(source)
            if part["source"]["sha256"] != digest:
                raise OSError("Source changed while importing composite recording")
            duration = (part.get("source", {}).get("metadata") or {}).get("duration_seconds")
            if duration is None:
                duration = (part.get("media") or {}).get("duration_seconds")
            if isinstance(duration, (int, float)) and (not math.isfinite(float(duration)) or duration < 0):
                duration = None
            refs.append({"part_id": part["recording_id"], "directory": f"parts/meetings/{part['recording_id']}",
                         "source": part["source"], "media": part["media"], "metadata": part.get("source", {}).get("metadata", {}),
                         "duration_seconds": duration, "stages": part.get("stages", {}),
                         "offset_seconds": offset if duration is not None else None})
            if offset is not None and isinstance(duration, (int, float)) and math.isfinite(float(duration)) and duration >= 0:
                offset += float(duration)
            else:
                offset = None
        kinds = [r["media"].get("kind") for r in refs]
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 2, "recording_id": rid, "title": title or sources[0].stem,
                    "source": {"filename": [p.name for p in sources], "sha256": sequence_hash,
                               "parts": [{"sha256": d, "filename": p.name} for p, d in zip(sources, digests)]},
                    "media": {"present": True, "kind": "video" if "video" in kinds else "audio", "parts": refs},
                    "parts": refs, "stages": {"transcript": {"status": "pending"}, "summary": {"status": "pending"}},
                    "date": {"status": "unknown", "confirmed": None, "candidates": []},
                    "revision": 1, "transcript_revision": 0}
        _atomic(folder / "manifest.json", manifest)
        _atomic(folder / "transcript.json", {"segments": [], "execution": None})
        (folder / "transcript.md").write_text("", encoding="utf-8")
        return manifest

    def part_archive(self, recording_id: str) -> "RecordingArchive":
        manifest = self.get(recording_id)
        if manifest.get("schema_version") != 2 or not isinstance(manifest.get("parts"), list):
            raise ValueError("Recording is not composite")
        return RecordingArchive(self.directory(recording_id) / "parts")

    def assemble_parts(self, recording_id: str, *, execution: dict | None = None) -> dict:
        """Combine completed part transcripts on a continuous global timeline."""
        with _lock(self.root):
            manifest = self.get(recording_id)
            if manifest.get("schema_version") != 2:
                raise ValueError("Recording is not composite")
            pa = self.part_archive(recording_id)
            all_segments, all_frames, offset = [], [], 0.0
            updated_refs = []
            for ref in manifest.get("parts", []):
                part = pa.get(ref["part_id"])
                part_job_status = part.get("stages", {}).get("job", {}).get("status")
                if (not technical_pipeline_is_ready(part) or
                        (part_job_status is not None and part_job_status not in {"awaiting_summary", "completed", "ready"})):
                    raise ValueError(f"Part {ref['part_id']} transcript is incomplete")
                duration = (part.get("source", {}).get("metadata") or {}).get("duration_seconds")
                if duration is None:
                    duration = part.get("media", {}).get("duration_seconds")
                if not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
                    raise ValueError(f"Part {ref['part_id']} duration is unknown")
                ref = dict(ref); ref.update({"source": part.get("source"), "media": part.get("media"),
                         "metadata": part.get("source", {}).get("metadata", {}), "duration_seconds": float(duration), "offset_seconds": offset,
                         "stages": part.get("stages", {})})
                updated_refs.append(ref)
                part_dir = pa.directory(ref["part_id"])
                part_media = ref.get("media", {})
                media_rel = part_media.get("path")
                media_uri = None
                composite_media_path = None
                if part_media.get("present") and isinstance(media_rel, str):
                    rel_path = Path(media_rel)
                    part_media_root = part_dir / "media"
                    media_file = part_dir.joinpath(*rel_path.parts)
                    if (rel_path.is_absolute() or ".." in rel_path.parts or part_media_root.is_symlink() or
                            media_file.is_symlink() or not media_file.is_file() or
                            not media_file.resolve().is_relative_to(part_media_root.resolve())):
                        raise ValueError(f"Part {ref['part_id']} media path escapes its package or is missing")
                    media_uri = media_file.resolve().as_uri()
                    composite_media_path = f"parts/meetings/{ref['part_id']}/{media_rel}"
                data = _read(part_dir / "transcript.json", {"segments": []})
                for seg in data.get("segments", []):
                    local_start, local_end = seg.get("start"), seg.get("end")
                    speaker = seg.get("speaker")
                    item = dict(seg)
                    meeting_scope = seg.get("speaker_scope") == "meeting"
                    global_start = seg.get("global_start", offset + local_start if isinstance(local_start, (int,float)) else None)
                    global_end = seg.get("global_end", offset + local_end if isinstance(local_end, (int,float)) else None)
                    item.update({"id": (str(seg.get("id", "")) if meeting_scope else f"{ref['part_id']}:{seg.get('id', '')}"), "part_id": ref["part_id"], "local_start": local_start, "local_end": local_end,
                                 "global_start": global_start,
                                 "global_end": global_end,
                                 "start": global_start,
                                 "end": global_end,
                                 "speaker": speaker if meeting_scope else (f"{ref['part_id']}:{speaker}" if speaker else None),
                                 "media_path": composite_media_path,
                                 "media_uri": media_uri})
                    if not meeting_scope:
                        item["local_speaker"] = speaker
                    words = seg.get("words")
                    if meeting_scope and isinstance(words, list):
                        projected = []
                        for word in words:
                            w = dict(word)
                            a, b = w.get("start"), w.get("end")
                            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                                # Meeting-wide projection may already carry the full
                                # word interval and local media spans (including a seam).
                                ga = w.get("global_start", offset + a)
                                gb = w.get("global_end", offset + b)
                                w.update(local_start=w.get("local_start", a), local_end=w.get("local_end", b), global_start=ga, global_end=gb)
                                w["start"], w["end"] = ga, gb
                            projected.append(w)
                        item["words"] = projected
                    all_segments.append(item)
                frames_data = _read(part_dir / "frames.json", {"frames": []})
                for frame in frames_data.get("frames", []):
                    frame_rel = Path(str(frame.get("path", "")))
                    frame_file = part_dir.joinpath(*frame_rel.parts)
                    if frame_rel.is_absolute() or ".." in frame_rel.parts or frame_file.is_symlink() or not frame_file.resolve().is_relative_to(part_dir.resolve()):
                        raise ValueError(f"Part {ref['part_id']} frame path escapes its package")
                    item = dict(frame); item.update({"id": f"{ref['part_id']}:{frame.get('id', '')}", "part_id": ref["part_id"],
                        "path": f"parts/meetings/{ref['part_id']}/{frame.get('path','')}",
                        "media_path": composite_media_path,
                        "media_uri": media_uri,
                        "local_start": frame.get("start"), "local_end": frame.get("end"),
                        "global_start": offset + frame["start"] if isinstance(frame.get("start"),(int,float)) else None,
                        "global_end": offset + frame["end"] if isinstance(frame.get("end"),(int,float)) else None,
                        "start": offset + frame["start"] if isinstance(frame.get("start"),(int,float)) else None,
                        "end": offset + frame["end"] if isinstance(frame.get("end"),(int,float)) else None})
                    all_frames.append(item)
                offset += float(duration)
            folder = self.directory(recording_id)
            manifest["parts"] = updated_refs
            manifest["media"]["parts"] = updated_refs
            signature_value = {"execution": execution, "parts": [{"part_id": ref["part_id"], "transcript_revision": pa.get(ref["part_id"]).get("transcript_revision"),
                                           "source_sha256": ref.get("source", {}).get("sha256"), "media_path": ref.get("media", {}).get("path"),
                                           "duration_seconds": ref.get("duration_seconds")} for ref in updated_refs],
                               "segments": all_segments, "frames": all_frames}
            assembly_signature = hashlib.sha256(json.dumps(signature_value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            old_transcript = _read(folder / "transcript.json", {})
            old_frames = _read(folder / "frames.json", {"frames": []})
            if (manifest.get("assembly_signature") == assembly_signature and old_transcript.get("segments") == all_segments and old_transcript.get("execution") == execution and
                    old_frames.get("frames", []) == all_frames):
                return manifest
            manifest["assembly_signature"] = assembly_signature
            manifest["transcript_revision"] = int(manifest.get("transcript_revision", 0)) + 1
            manifest["revision"] = int(manifest.get("revision", 0)) + 1
            manifest.setdefault("stages", {})["transcript"] = {"status": "ready" if all_segments else "empty"}
            if manifest["stages"].get("summary", {}).get("status") == "ready":
                manifest["stages"]["summary"]["status"] = "stale"
            if manifest["stages"].get("terminology", {}).get("status") == "ready":
                manifest["stages"]["terminology"]["status"] = "stale"
            transfer = {"applied": [], "needs_review": []}
            for ref in updated_refs:
                pdata = _read(pa.directory(ref["part_id"]) / "transcript.json", {})
                for key in ("applied", "needs_review"):
                    for entry in (pdata.get("correction_transfer") or {}).get(key, []):
                        transfer[key].append({**entry, "part_id": ref["part_id"],
                            "source_path": f"parts/meetings/{ref['part_id']}/{entry.get('source_path', '')}"})
            _atomic(folder / "transcript.json", {"segments": all_segments, "execution": execution, "correction_transfer": transfer})
            lines = [f"[{s.get('global_start') if s.get('global_start') is not None else '?'}] {s.get('speaker') or 'Unknown speaker'}: {s.get('text','')}" for s in all_segments]
            (folder / "transcript.md").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if all_frames: _atomic(folder / "frames.json", {"frames": all_frames})
            else:
                with contextlib.suppress(FileNotFoundError): (folder / "frames.json").unlink()
            _atomic(folder / "manifest.json", manifest)
            return manifest

    def write_transcript(self, recording_id: str, segments: list[dict], execution: dict | None = None,
                         expected_revision: int | None = None, *, transfer_corrections: bool = True) -> dict:
        with _lock(self.root):
            manifest = self.get(recording_id)
            if expected_revision is not None and int(manifest.get("transcript_revision", 0)) != int(expected_revision):
                raise ValueError("transcript_revision is stale")
            folder = self.directory(recording_id)
            previous_transcript = _read(folder / "transcript.json", {})
            normalized = []
            for i, raw in enumerate(segments):
                s = dict(raw)
                normalized.append({**s, "id": str(s.get("id", i)), "start": s.get("start"), "end": s.get("end"),
                                   "text": str(s.get("text", "")), "speaker": s.get("speaker")})
            correction_transfer = previous_transcript.get("correction_transfer", {"applied": [], "needs_review": []})
            if (transfer_corrections and isinstance(execution, dict) and execution.get("speaker_attribution")):
                from .transcript_edits import transfer_confirmed_edits
                correction_transfer = transfer_confirmed_edits(folder, normalized, previous_transcript)
            manifest["transcript_revision"] = int(manifest.get("transcript_revision", 0)) + 1
            manifest["revision"] = int(manifest.get("revision", 0)) + 1
            manifest.setdefault("stages", {})["transcript"] = {"status": "ready" if normalized else "empty"}
            if manifest.get("stages", {}).get("summary", {}).get("status") == "ready":
                manifest["stages"]["summary"]["status"] = "stale"
            if manifest.get("stages", {}).get("terminology", {}).get("status") == "ready":
                manifest["stages"]["terminology"]["status"] = "stale"
            _atomic(folder / "transcript.json", {"segments": normalized, "execution": execution,
                                                   "correction_transfer": correction_transfer})
            lines = [f"[{s['start'] if s['start'] is not None else '?'}] {s['speaker'] or 'Unknown speaker'}: {s['text']}" for s in normalized]
            temp = folder / "transcript.md.tmp"
            temp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            os.replace(temp, folder / "transcript.md")
            _atomic(folder / "manifest.json", manifest)
            return manifest

    def write_summary(self, recording_id: str, text: str, transcript_revision: int, coverage_complete: bool = False) -> dict:
        with _lock(self.root):
            manifest = self.get(recording_id)
            if transcript_revision != manifest.get("transcript_revision"):
                raise ValueError("transcript_revision is stale")
            if transcript_revision <= 0 or manifest.get("stages", {}).get("transcript", {}).get("status") not in {"ready", "empty"}:
                raise ValueError("A completed transcript is required before publishing a summary")
            terminology = manifest.get("stages", {}).get("terminology")
            if isinstance(terminology, dict) and (
                    terminology.get("status") != "ready" or
                    terminology.get("transcript_revision") != manifest.get("transcript_revision")):
                raise ValueError("Current terminology processing must be ready before publishing a summary")
            if not str(text).strip():
                raise ValueError("Summary text must not be empty")
            if not coverage_complete:
                raise ValueError("Whole-transcript coverage must be explicitly complete")
            if manifest.get("schema_version") == 2:
                pa = self.part_archive(recording_id)
                for part in manifest.get("parts", []):
                    pm = pa.get(part["part_id"])
                    if not technical_pipeline_is_ready(pm):
                        raise ValueError("Every composite part must have a completed technical pipeline before summary publication")
            folder = self.directory(recording_id)
            temp = folder / "summary.md.tmp"
            temp.write_text(str(text).rstrip() + "\n", encoding="utf-8")
            os.replace(temp, folder / "summary.md")
            manifest["revision"] = int(manifest.get("revision", 0)) + 1
            manifest["stages"]["summary"] = {"status": "ready", "transcript_revision": transcript_revision, "coverage_complete": True}
            _atomic(folder / "manifest.json", manifest)
            return manifest

    def confirm_date(self, recording_id: str, date: str | None, confirmed: bool, provenance: dict | None = None) -> dict:
        if confirmed and date is not None and _valid_date(date) is None:
            raise ValueError("Confirmed date must be a valid YYYY-MM-DD calendar day")
        with _lock(self.root):
            m = self.get(recording_id)
            m["date"] = {"status": "confirmed" if confirmed and date is not None else "unknown", "confirmed": _valid_date(date) if confirmed and date is not None else None,
                          "provenance": provenance, "candidates": m.get("date", {}).get("candidates", [])}
            m["revision"] = int(m.get("revision", 0)) + 1
            _atomic(self.directory(recording_id) / "manifest.json", m)
            return m

    def update(self, id: str, **changes) -> dict:
        forbidden = {"recording_id", "schema_version", "source", "media", "date", "revision", "transcript_revision", "path"}
        if forbidden.intersection(changes):
            raise ValueError("Protected manifest fields cannot be replaced")
        with _lock(self.root):
            m = self.get(id)
            for key, value in changes.items():
                m[key] = value
            m["recording_id"] = self._id(id)
            m["revision"] = int(m.get("revision", 0)) + 1
            _atomic(self.directory(id) / "manifest.json", m)
            return m

    def publish_media(self, recording_id: str, media: dict) -> dict:
        """Publish a pipeline-produced, package-relative media artifact."""
        if not isinstance(media, dict):
            raise TypeError("media must be a mapping")
        rel = media.get("path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("media.path must be a contained relative path")
        with _lock(self.root):
            m = self.get(recording_id)
            folder = self.directory(recording_id)
            target = folder.joinpath(*Path(rel).parts)
            media_root = folder / "media"
            if media_root.is_symlink() or not target.resolve().is_relative_to(media_root.resolve()) or target.is_symlink() or not target.is_file():
                raise ValueError("Published media must exist inside the package media/ directory")
            published = {k: v for k, v in media.items() if k in {"path", "kind", "duration_seconds", "size_bytes", "profile", "sha256", "source_size_bytes"}}
            if published.get("kind") not in {"audio", "video"}:
                raise ValueError("media.kind must be audio or video")
            published["path"] = target.relative_to(folder).as_posix()
            published["present"] = True
            m["media"] = published
            m["revision"] = int(m.get("revision", 0)) + 1
            _atomic(folder / "manifest.json", m)
            return m

    def set_metadata(self, recording_id: str, metadata: dict) -> dict:
        """Store non-authoritative probe metadata and its provenance candidates."""
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a mapping")
        with _lock(self.root):
            m = self.get(recording_id)
            source = dict(m.get("source", {}))
            source_metadata = dict(source.get("metadata", {}))
            source_metadata.update({k:v for k,v in metadata.items() if k not in {"creation_candidates", "date_candidates"}})
            source["metadata"] = source_metadata
            candidates = metadata.get("creation_candidates", metadata.get("date_candidates"))
            if isinstance(candidates, list):
                # The media being probed is the archive's copy. Its filesystem
                # birthtime is the import time, so preserve only the original
                # source birthtime captured during import and merge embedded data.
                original_candidates = source.get("creation_candidates", [])
                merged = []
                embedded = [candidate for candidate in candidates
                            if not isinstance(candidate, dict) or "filesystem_birthtime" not in str(candidate.get("provenance", "")).casefold()]
                for candidate in [*(original_candidates if isinstance(original_candidates, list) else []), *embedded]:
                    if candidate not in merged:
                        merged.append(candidate)
                source["creation_candidates"] = merged
                m.setdefault("date", {}).setdefault("candidates", [])
                m["date"]["candidates"] = merged
            m["source"] = source
            m["revision"] = int(m.get("revision", 0)) + 1
            _atomic(self.directory(recording_id) / "manifest.json", m)
            return m

    def refresh(self, recording_id: str) -> dict:
        return self.get(recording_id)

    def delete_media(self, recording_id: str) -> dict:
        with _lock(self.root):
            m = self.get(recording_id)
            if m.get("schema_version") == 2:
                if self._has_active_work(recording_id, m):
                    raise RuntimeError("Cannot delete media while a stage is active")
                pa = self.part_archive(recording_id)
                updated = []
                for ref in m.get("parts", []):
                    part = pa.delete_media(ref["part_id"])
                    updated.append({**ref, "media": part.get("media", {"present": False})})
                m["parts"] = updated
                m["media"]["parts"] = updated
                m["media"]["present"] = False
                m["revision"] = int(m.get("revision", 0)) + 1
                _atomic(self.directory(recording_id) / "manifest.json", m)
                return m
            if any(isinstance(v, dict) and v.get("status") == "active" for v in m.get("stages", {}).values()):
                raise RuntimeError("Cannot delete media while a stage is active")
            folder = self.directory(recording_id)
            media_root = folder / "media"
            if media_root.is_symlink() or not media_root.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Media path resolves outside recording package")
            for part in media_root.iterdir() if media_root.exists() else ():
                if part.is_symlink() or not part.resolve().is_relative_to(media_root.resolve()):
                    raise ValueError("Refusing to delete media path outside package")
                if part.is_dir():
                    shutil.rmtree(part)
                else:
                    part.unlink()
            m["media"]["present"] = False
            m["revision"] = int(m.get("revision", 0)) + 1
            _atomic(folder / "manifest.json", m)
            return m

    def _has_active_work(self, recording_id: str, manifest: dict | None = None) -> bool:
        active = {"active", "queued", "running", "cancelling", "awaiting_cpu_approval"}
        if manifest is not None:
            for value in (manifest.get("stages") or {}).values():
                if isinstance(value, dict) and value.get("status") in active:
                    return True
            if manifest.get("schema_version") == 2:
                nested = self.part_archive(recording_id)
                for ref in manifest.get("parts", []):
                    try: child = nested.get(ref["part_id"])
                    except KeyError: continue
                    if nested._has_active_work(ref["part_id"], child):
                        return True
        db_path = self.root / "jobs.sqlite3"
        if db_path.is_file():
            try:
                with sqlite3.connect(db_path) as db:
                    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if "jobs" in tables and db.execute(
                        "SELECT 1 FROM jobs WHERE recording_id=? AND state IN (?,?,?,?) LIMIT 1",
                        (recording_id, "queued", "running", "cancelling", "awaiting_cpu_approval")).fetchone():
                        return True
            except sqlite3.Error as exc:
                raise RuntimeError(f"Cannot verify active jobs before deletion: {exc}") from exc
        return False

    def _remove_prepared_cache_references(self, package: Path) -> int:
        cache = self.root / ".prepared_media"
        if not cache.is_dir() or cache.is_symlink():
            return 0
        deleted = package.resolve()
        removed = 0
        for metadata_path in cache.glob("*/part.json"):
            if metadata_path.is_symlink() or not metadata_path.resolve().is_relative_to(cache.resolve()):
                continue
            metadata = _read(metadata_path)
            if not isinstance(metadata, dict):
                continue
            try:
                rid = self._id(metadata.get("recording_id"))
                archive_root = Path(metadata.get("archive_root", "")).expanduser().resolve()
                target = (archive_root / "meetings" / rid).resolve()
            except (TypeError, ValueError, OSError):
                continue
            if target != deleted and not target.is_relative_to(deleted):
                continue
            entry = metadata_path.parent
            metadata_path.unlink()
            removed += 1
            try: entry.rmdir()
            except OSError: pass
        return removed

    def _finalize_recording_delete(self, rid: str, marker: Path, replacement_recording_id: str | None) -> dict:
        try:
            from .catalog import Catalog
            Catalog(self.root).rebuild(semantic=False)
            marker.unlink(missing_ok=True)
        except Exception as exc:
            raise RuntimeError(f"Recording deletion incomplete: data removed, index cleanup failed; tombstone retained at {marker}: {exc}") from exc
        return {"recording_id": rid, "deleted": True, "replacement_recording_id": replacement_recording_id}

    def delete_recording(self, recording_id: str, confirmed: bool = False,
                         replacement_recording_id: str | None = None) -> dict:
        if not confirmed:
            raise ValueError("confirmed=True is required to delete a recording")
        rid = self._id(recording_id)
        with _lock(self.root):
            tombstone_dir = self.root / ".deletions"
            marker = tombstone_dir / f"{rid}.json"
            pending = _read(marker)
            if isinstance(pending, dict):
                requested_replacement = pending.get("replacement_recording_id")
                if replacement_recording_id is not None and replacement_recording_id != requested_replacement:
                    raise ValueError("A deletion retry must use the original replacement_recording_id")
                if self._has_active_work(rid, pending.get("manifest")):
                    raise RuntimeError("Cannot resume deletion while a job is active")
                folder = self.directory(rid)
                if folder.exists():
                    try:
                        shutil.rmtree(folder)
                    except OSError as exc:
                        raise RuntimeError(f"Recording deletion incomplete; tombstone retained at {marker}: {exc}") from exc
                try:
                    self._remove_prepared_cache_references(folder)
                except OSError as exc:
                    raise RuntimeError(f"Recording deletion incomplete; preparation index cleanup failed; tombstone retained at {marker}: {exc}") from exc
                return self._finalize_recording_delete(rid, marker, requested_replacement)
            manifest = self.get(rid)
            if self._has_active_work(rid, manifest):
                raise RuntimeError("Cannot delete a recording while a job is active")
            if replacement_recording_id is not None:
                replacement_id = self._id(replacement_recording_id)
                if replacement_id == rid:
                    raise ValueError("Replacement recording must differ from the recording being deleted")
                replacement = self.get(replacement_id)
                replacement_summary = replacement.get("stages", {}).get("summary", {})
                if (replacement.get("schema_version") != 2 or replacement_summary.get("status") != "ready" or
                        replacement_summary.get("transcript_revision") != replacement.get("transcript_revision") or
                        not replacement_summary.get("coverage_complete")):
                    raise ValueError("Replacement must be a summarized composite recording")
                old_parts = manifest.get("parts") if manifest.get("schema_version") == 2 else [{"source": manifest.get("source", {})}]
                new_parts = replacement.get("parts", [])
                old_hashes = {p.get("source", {}).get("sha256") for p in old_parts}
                new_hashes = {p.get("source", {}).get("sha256") for p in new_parts}
                if not old_hashes.issubset(new_hashes):
                    raise ValueError("Replacement does not contain independent copies of every source file")
                pa = self.part_archive(replacement_id)
                for p in new_parts:
                    part = pa.get(p["part_id"])
                    media = part.get("media", {})
                    rel = media.get("path")
                    part_folder = pa.directory(p["part_id"])
                    candidate = part_folder.joinpath(*Path(rel).parts) if isinstance(rel, str) and not Path(rel).is_absolute() and ".." not in Path(rel).parts else None
                    media_root = part_folder / "media"
                    if (not media.get("present") or candidate is None or candidate.is_symlink() or not candidate.is_file() or
                            media_root.is_symlink() or not candidate.resolve().is_relative_to(media_root.resolve())):
                        raise ValueError("Replacement part media is not independently retained")
                    if not technical_pipeline_is_ready(part):
                        raise ValueError("Replacement part technical pipeline is incomplete")
            folder = self.directory(rid)
            _atomic(marker, {"recording_id": rid, "replacement_recording_id": replacement_recording_id,
                             "parts": manifest.get("parts", []), "manifest": manifest})
            try:
                shutil.rmtree(folder)
            except OSError as exc:
                raise RuntimeError(f"Recording deletion incomplete; tombstone retained at {marker}: {exc}") from exc
            try:
                self._remove_prepared_cache_references(folder)
            except OSError as exc:
                raise RuntimeError(f"Recording removed, but preparation index cleanup incomplete; tombstone retained at {marker}: {exc}") from exc
            return self._finalize_recording_delete(rid, marker, replacement_recording_id)

    def migrate_legacy(self, legacy_root: str | Path) -> dict:
        from services.meeting_archive import MeetingArchive
        legacy = MeetingArchive(legacy_root, read_only=True)
        migrated, errors = [], []
        for old in legacy.list_meetings(limit=100000):
            old_id = old.get("meeting_id")
            try:
                source = legacy.original_path(old_id)
                legacy_sha = str(old.get("sha256") or "")
                if source is not None:
                    new = self.import_file(source, old.get("title"))
                    rid = new["recording_id"]
                else:
                    if not legacy_sha:
                        legacy_sha = hashlib.sha256(str(old_id).encode("utf-8")).hexdigest()
                    rid = str(uuid.uuid5(_NAMESPACE, legacy_sha))
                    folder_new = self.directory(rid)
                    if not (folder_new / "manifest.json").exists():
                        folder_new.mkdir(parents=True, exist_ok=True)
                        filename = old.get("source_filename") or "unknown"
                        ext = Path(filename).suffix.lower()
                        kind = "video" if ext in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"} else "audio" if ext in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"} else "unknown"
                        candidates = []
                        m = {"schema_version": 1, "recording_id": rid, "title": old.get("title") or Path(filename).stem,
                             "source": {"filename": filename, "sha256": legacy_sha, "size_bytes": None,
                                        "metadata": {"legacy_source_available": False}, "creation_candidates": candidates},
                             "media": {"path": None, "present": False, "kind": kind},
                             "stages": {"transcript": {"status": "pending"}, "summary": {"status": "pending"}},
                             "date": {"status": "unknown", "confirmed": None, "candidates": candidates},
                             "revision": 1, "transcript_revision": 0}
                        _atomic(folder_new / "manifest.json", m)
                        _atomic(folder_new / "transcript.json", {"segments": [], "execution": None})
                        (folder_new / "transcript.md").write_text("", encoding="utf-8")
                folder = self.directory(rid)
                if not (folder / "transcript.md").stat().st_size:
                    data = legacy._read_transcript(old_id)
                    segments = legacy._effective_segments(data)
                    speakers = _read(legacy.meeting_dir(old_id) / "speakers.json", {"confirmed": {}}).get("confirmed", {})
                    for s in segments:
                        speaker = s.get("speaker")
                        if speaker is not None and str(speaker) in speakers:
                            s["speaker"] = speakers[str(speaker)].get("name") or speaker
                    speech_status=str(old.get("speech_status") or "").casefold()
                    if segments:
                        self.write_transcript(rid, segments, execution={"source": "legacy_migration","speech_status":speech_status or "ready"})
                    elif speech_status in {"ready","completed"}:
                        self.write_transcript(rid, [], execution={"source":"legacy_migration","speech_status":speech_status})
                    else:
                        pending_status=speech_status if speech_status in {"cancelled","canceled","failed","unavailable"} else "pending"
                        limitations=old.get("speech_limitations") or old.get("limitations") or []
                        if not isinstance(limitations,list): limitations=[str(limitations)]
                        _atomic(folder/"transcript.json",{"segments":[],"execution":{"source":"legacy_migration","speech_status":pending_status,"limitations":limitations}})
                        current=self.get(rid); stages=dict(current.get("stages",{}))
                        stages["transcript"]={"status":"cancelled" if pending_status in {"cancelled","canceled"} else "failed" if pending_status=="failed" else "unavailable" if pending_status=="unavailable" else "pending",
                                              "legacy_status":pending_status,"limitations":limitations}
                        if stages.get("summary",{}).get("status")=="ready":
                            stages["summary"]={**stages["summary"],"status":"stale"}
                        self.update(rid,stages=stages)
                    old_frames = legacy.meeting_dir(old_id) / "frames"
                    if old_frames.is_dir() and self.get(rid).get("media", {}).get("kind") == "video":
                        shutil.copytree(old_frames, folder / "frames", dirs_exist_ok=True)
                    events = legacy.read_screen_events(old_id)
                    if events.get("events") and (folder / "manifest.json").exists() and self.get(rid).get("media", {}).get("kind") == "video":
                        converted = []
                        for i, event in enumerate(events["events"]):
                            frame_path = event.get("path") or event.get("frame_path") or event.get("frame")
                            converted.append({"id": str(event.get("id", i)), "start": event.get("start"),
                                              "end": event.get("end", event.get("start")),
                                              "path": Path(frame_path).as_posix() if frame_path else None,
                                              "width": event.get("width"), "height": event.get("height"),
                                              "reason": event.get("reason", "legacy_screen_event")})
                        _atomic(folder / "frames.json", {"frames": converted, "coverage": "legacy_import", "limitations": events.get("limitations", [])})
                confirmed_legacy = old.get("meeting_date_confirmed")
                if isinstance(confirmed_legacy, dict):
                    confirmed_legacy = confirmed_legacy.get("date") or confirmed_legacy.get("value")
                is_confirmed = confirmed_legacy is True or (isinstance(confirmed_legacy, int) and not isinstance(confirmed_legacy, bool) and confirmed_legacy == 1)
                confirmed_day = _valid_date(str(old.get("meeting_date") or "")[:10]) if is_confirmed else None
                if confirmed_day:
                    self.confirm_date(rid, confirmed_day, True, {"source": old.get("meeting_date_source") or "legacy_confirmed_date"})
                else:
                    # Preserve legacy timestamps as candidates. Neither started_at
                    # nor an unconfirmed meeting_date is sufficient to sort as a
                    # confirmed meeting date in the new archive.
                    candidates=[]
                    if old.get("started_at"):
                        candidates.append({"value":old.get("started_at"),"provenance":"legacy_started_at"})
                    if old.get("meeting_date"):
                        candidates.append({"value":old.get("meeting_date"),"provenance":old.get("meeting_date_source") or "legacy_unconfirmed_meeting_date"})
                    if candidates:
                        current=self.get(rid)
                        source_candidates=list(current.get("source",{}).get("creation_candidates",[]))
                        self.set_metadata(rid,{"creation_candidates":source_candidates+candidates})
                migrated.append(rid)
            except Exception as exc:
                errors.append({"legacy_id": old_id, "error": str(exc)})
        return {"migrated": migrated, "count": len(migrated), "errors": errors}
