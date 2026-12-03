"""Atomic filesystem storage for recording packages."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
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

    def write_transcript(self, recording_id: str, segments: list[dict], execution: dict | None = None) -> dict:
        with _lock(self.root):
            manifest = self.get(recording_id)
            folder = self.directory(recording_id)
            normalized = []
            for i, raw in enumerate(segments):
                s = dict(raw)
                normalized.append({"id": str(s.get("id", i)), "start": s.get("start"), "end": s.get("end"),
                                   "text": str(s.get("text", "")), "speaker": s.get("speaker")})
            manifest["transcript_revision"] = int(manifest.get("transcript_revision", 0)) + 1
            manifest["revision"] = int(manifest.get("revision", 0)) + 1
            manifest.setdefault("stages", {})["transcript"] = {"status": "ready" if normalized else "empty"}
            if manifest.get("stages", {}).get("summary", {}).get("status") == "ready":
                manifest["stages"]["summary"]["status"] = "stale"
            _atomic(folder / "transcript.json", {"segments": normalized, "execution": execution})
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
            if not str(text).strip():
                raise ValueError("Summary text must not be empty")
            if not coverage_complete:
                raise ValueError("Whole-transcript coverage must be explicitly complete")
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
