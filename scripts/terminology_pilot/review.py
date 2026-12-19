"""Read-only dataset preparation and self-contained human review page."""
from __future__ import annotations

import hashlib
import html
import json
import os
import subprocess
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_for_script(value: Any) -> str:
    # Prevent untrusted transcript text from closing a script element or being
    # interpreted as JavaScript line separators.
    return (json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _prepare_recording(archive: Path, rid: str, split: str, topic: str) -> tuple[dict, list[dict]]:
    folder = archive / "meetings" / rid
    if folder.is_symlink() or not _inside(folder, archive / "meetings"):
        raise ValueError(f"Unsafe recording directory for {rid}")
    manifest_path, transcript_path = folder / "manifest.json", folder / "transcript.json"
    manifest, transcript = _read(manifest_path), _read(transcript_path)
    if manifest.get("recording_id") != rid:
        raise ValueError(f"Recording id mismatch for {rid}")
    if int(manifest.get("schema_version", 1)) == 2:
        raise ValueError(f"Composite recording {rid} is unsupported by this pilot; prepare its individual part recordings")
    segments = transcript.get("segments")
    if not isinstance(segments, list):
        raise ValueError(f"Invalid transcript segments in {rid}")
    retained = [dict(segment) for segment in segments]
    source_hash = (manifest.get("source") or {}).get("sha256")
    if not isinstance(source_hash, str) or not source_hash:
        raise ValueError(f"Recording {rid} has no source SHA-256")
    relative = (Path("meetings") / rid / "transcript.json").as_posix()
    # Hash the exact retained JSON bytes, not a normalized representation.
    data = {"recording_id": rid, "split": split, "topic": topic,
            "transcript_revision": manifest.get("transcript_revision", 0),
            "segments": retained, "source_sha256": source_hash,
            "transcript_sha256": hashlib.sha256(transcript_path.read_bytes()).hexdigest(),
            "transcript_path": relative}
    return data, retained


def _candidate_records(recordings: list[dict], glossary: dict) -> list[dict]:
    from .core import generate_candidates
    candidates: list[dict] = []
    for recording in recordings:
        candidates.extend(generate_candidates(recording, glossary))
    ids = [candidate.get("id") for candidate in candidates]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Candidate generation produced duplicate or invalid ids")
    return candidates


def _initial_labels(candidates: list[dict], splits: dict[str, str]) -> list[dict]:
    return [{"candidate_id": c["id"], "recording_id": c["recording_id"],
             "segment_id": c["segment_id"], "start": c.get("start"), "end": c.get("end"),
             "source": c["source"], "kind": c["kind"],
             "split": splits[c["recording_id"]], "verified": False,
             "expected_target_id": None} for c in candidates]


def _media_for(archive: Path, recording: dict) -> Path | None:
    folder = archive / "meetings" / recording["recording_id"]
    manifest = _read(folder / "manifest.json")
    media = manifest.get("media") or {}
    rel = media.get("path")
    if not media.get("present") or not isinstance(rel, str) or not rel:
        return None
    relpath = Path(rel)
    root = folder / "media"
    path = folder / relpath
    if relpath.is_absolute() or ".." in relpath.parts or root.is_symlink() or path.is_symlink() or not _inside(path, root) or not path.is_file():
        raise ValueError(f"Unsafe or missing media path for {recording['recording_id']}")
    return path


def _write_review(path: Path, candidates: list[dict], recordings: list[dict],
                  labels: list[dict], clips: dict[str, str]) -> None:
    by_id = {r["recording_id"]: r for r in recordings}
    payload = {"candidates": candidates, "recordings": by_id,
               "labels": labels, "clips": clips}
    page = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Terminology pilot review</title><style>
body{font:16px system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#202124}article{border:1px solid #bbb;border-radius:8px;padding:1rem;margin:1rem 0}blockquote{white-space:pre-wrap;background:#f4f4f4;padding:.7rem}label{display:block;margin:.45rem 0}button{padding:.65rem 1rem}audio{display:block;margin:.6rem 0;max-width:100%}.warning{color:#8a3400}
</style><h1>Проверка терминологии</h1><p>Выберите подтверждённый вариант только после прослушивания аудио. Галочка подтверждения обязательна для любой проверенной метки.</p><div id="items"></div><button id="export">Скачать labels.json</button><script>
const DATA=__DATA__;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const root=document.querySelector('#items');
for(const c of DATA.candidates){const rec=DATA.recordings[c.recording_id], row=DATA.labels.find(x=>x.candidate_id===c.id), article=document.createElement('article');
let ctx=(c.context||[]).map(x=>esc(x.text)).join('\n');
let opts=(c.choices||[]).map(o=>`<label><input type="radio" name="${esc(c.id)}" value="${esc(o.id)}"> ${esc(o.text)} <small>${esc(o.description)}</small></label>`).join('');
const clip=DATA.clips[c.id];
article.innerHTML=`<h2>${esc(c.topic)} · ${esc(c.kind)} · ${esc(row.split)}</h2><p>Запись ${esc(c.recording_id)}, сегмент ${esc(c.segment_id)}, ${esc(c.start)}–${esc(c.end)} с. Источник: ${esc(c.source)}</p><blockquote>${ctx}\n
${esc(c.source)}</blockquote>${clip?`<audio controls preload="none" src="${esc(clip)}"></audio>`:'<p class="warning">Аудиофрагмент недоступен. Не отмечайте метку как проверенную.</p>'}${opts}<label><input type="radio" name="${esc(c.id)}" value="__nochange"> Нет исправления</label><label><input type="radio" name="${esc(c.id)}" value="__uncertain" checked> Не уверен(а)</label><label><input type="checkbox" data-confirm="${esc(c.id)}"> Я прослушал(а) аудио и подтверждаю правильную расшифровку</label>`;
article.addEventListener('change',()=>{const selected=article.querySelector('input[type=radio]:checked')?.value;row.expected_target_id=selected&&!selected.startsWith('__')?selected:null;row.verified=selected==='__nochange'||(Boolean(selected)&&!selected.startsWith('__')&&article.querySelector('[data-confirm]').checked);if(selected==='__uncertain'||!selected){row.verified=false;row.expected_target_id=null;} });
article.querySelector('[data-confirm]').addEventListener('change',e=>{const selected=article.querySelector('input[type=radio]:checked')?.value;if(selected&&!selected.startsWith('__'))row.verified=e.target.checked;});root.append(article);}
document.querySelector('#export').addEventListener('click',()=>{const blob=new Blob([JSON.stringify({schema_version:1,labels:DATA.labels},null,2)+'\n'],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='labels.json';a.click();URL.revokeObjectURL(a.href);});
</script></html>'''.replace("__DATA__", _json_for_script(payload))
    path.write_text(page, encoding="utf-8")


def prepare(*, archive_root: str | Path, development: list[str], holdout: list[str],
            glossary_file: str | Path, output_dir: str | Path, clips: bool = False,
            ffmpeg: str = "ffmpeg", force: bool = False) -> dict:
    archive = Path(archive_root).expanduser().resolve(strict=True)
    if not (archive / "meetings").is_dir():
        raise ValueError("Archive root must contain meetings/")
    output = Path(output_dir).expanduser().absolute()
    if _inside(output, archive):
        raise ValueError("Output directory cannot be inside the source archive")
    if not development or set(development) & set(holdout):
        raise ValueError("Provide development recordings and keep development/holdout disjoint")
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / "dataset.json", output / "labels.json", output / "review.html"]
    if not force and any(p.exists() for p in paths):
        raise FileExistsError("Output dataset/review files already exist; use --force to replace them")
    glossary = _read(Path(glossary_file).expanduser().resolve(strict=True))
    if glossary.get("schema_version") != 1 or not isinstance(glossary.get("entries"), list):
        raise ValueError("Unsupported glossary schema")
    recordings, seen_hashes = [], set()
    for split, ids in (("development", development), ("holdout", holdout)):
        for rid in ids:
            recording, _ = _prepare_recording(archive, rid, split, glossary.get("topic", ""))
            digest = recording["source_sha256"]
            if digest in seen_hashes:
                raise ValueError("Duplicate source hashes or development/holdout leakage")
            seen_hashes.add(digest)
            recordings.append(recording)
    ids = [r["recording_id"] for r in recordings]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording ids")
    candidates = _candidate_records(recordings, glossary)
    split_by_id = {r["recording_id"]: r["split"] for r in recordings}
    labels = _initial_labels(candidates, split_by_id)
    clip_paths: dict[str, str] = {}
    if clips:
        # Reject unsupported inputs before emitting any artifacts.
        manifests = {r["recording_id"]: _read(archive / r["transcript_path"].split("/", 2)[1] / "manifest.json") for r in recordings}
        if any(m.get("schema_version") == 2 for m in manifests.values()):
            raise ValueError("Clip extraction for composite recordings is unsupported")
        media = {rid: _media_for(archive, rec) for rid, rec in ((r["recording_id"], r) for r in recordings)}
        clips_dir = output / "clips"
        clips_dir.mkdir(exist_ok=True)
        for c in candidates:
            source = media[c["recording_id"]]
            start, end = c.get("start"), c.get("end")
            if source is None or not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or end <= start:
                continue
            clip_start, clip_end = max(0.0, float(start) - 3), min(float(end) + 3, float(start) + 30)
            target = clips_dir / f"{hashlib.sha256(c['id'].encode()).hexdigest()[:24]}.mp3"
            proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", str(clip_start), "-i", str(source), "-t", str(clip_end - clip_start), "-vn", "-ac", "1", "-ar", "16000", str(target)], shell=False, capture_output=True, text=True)
            if proc.returncode != 0:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg failed while extracting candidate clip: {proc.stderr.strip()[:500]}")
            clip_paths[c["id"]] = "clips/" + target.name
    dataset = {"schema_version": 1, "glossary": glossary, "recordings": recordings}
    dataset_bytes = (json.dumps(dataset, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    label_bytes = (json.dumps({"schema_version": 1, "labels": labels}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Review page written last, after all input/media validation and extraction.
    (output / "dataset.json").write_bytes(dataset_bytes)
    (output / "labels.json").write_bytes(label_bytes)
    _write_review(output / "review.html", candidates, recordings, labels, clip_paths)
    return {"recordings": len(recordings), "candidates": len(candidates), "output_dir": str(output)}
