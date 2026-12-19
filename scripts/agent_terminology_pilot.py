#!/usr/bin/env python3
"""Prepare audio-review evidence and evaluate a terminology pilot conservatively.

Only audio-verified human labels count. Missing quality or timing evidence stays
unknown and cannot produce a passing report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _json_for_script(value: Any) -> str:
    return (json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _folder(archive: Path, rid: str) -> Path:
    if not rid or Path(rid).name != rid or rid in {".", ".."}:
        raise ValueError(f"Invalid recording id: {rid!r}")
    folder = archive / "meetings" / rid
    if folder.is_symlink() or not _inside(folder, archive / "meetings"):
        raise ValueError(f"Unsafe recording directory for {rid}")
    return folder


def _prepare_recording(archive: Path, rid: str, meeting_id: str, split: str, topic: str) -> dict[str, Any]:
    folder = _folder(archive, rid)
    manifest_path, transcript_path = folder / "manifest.json", folder / "transcript.json"
    manifest, transcript = _read(manifest_path), _read(transcript_path)
    if manifest.get("recording_id") != rid:
        raise ValueError(f"Recording id mismatch for {rid}")
    if int(manifest.get("schema_version", 1)) == 2:
        raise ValueError(f"{rid} is composite; select an individual meeting/part archive id")
    segments = transcript.get("segments")
    if not isinstance(segments, list) or any(not isinstance(s, dict) or not isinstance(s.get("text"), str) for s in segments):
        raise ValueError(f"Invalid transcript segments in {rid}")
    source_hash = (manifest.get("source") or {}).get("sha256")
    if not isinstance(source_hash, str) or not source_hash:
        raise ValueError(f"Recording {rid} has no source SHA-256")
    return {"recording_id": rid, "meeting_id": meeting_id, "split": split, "topic": topic,
            "transcript_revision": manifest.get("transcript_revision", 0),
            "segments": [dict(s) for s in segments], "source_sha256": source_hash,
            "transcript_sha256": hashlib.sha256(transcript_path.read_bytes()).hexdigest(),
            "transcript_path": (Path("meetings") / rid / "transcript.json").as_posix()}


def _media_for(archive: Path, recording: dict[str, Any]) -> Path | None:
    folder = _folder(archive, recording["recording_id"])
    manifest = _read(folder / "manifest.json")
    media = manifest.get("media") or {}
    rel = media.get("path")
    if not media.get("present") or not isinstance(rel, str) or not rel:
        return None
    relpath, root, path = Path(rel), folder / "media", folder / rel
    if relpath.is_absolute() or ".." in relpath.parts or root.is_symlink() or path.is_symlink() or not _inside(path, root) or not path.is_file():
        raise ValueError(f"Unsafe or missing media path for {recording['recording_id']}")
    return path


def _candidates(recordings: list[dict[str, Any]], glossary: dict[str, Any]) -> list[dict[str, Any]]:
    """Use the production deterministic matcher without starting a correction run."""
    from video_transcribe.terminology import _generate_candidates

    out: list[dict[str, Any]] = []
    for recording in recordings:
        segments = recording["segments"]
        for candidate in _generate_candidates(recording["recording_id"], segments, glossary):
            segment = next(s for s in segments if str(s.get("segment_id", s.get("id", ""))) == candidate["segment_id"])
            candidate["segment_start"], candidate["segment_end"] = segment.get("start"), segment.get("end")
            out.append(candidate)
    ids = [row.get("id") for row in out]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Candidate generation produced duplicate or invalid ids")
    return out


def _initial_labels(candidates: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"candidate_id": c["id"], "meeting_id": by_id[c["recording_id"]]["meeting_id"],
             "recording_id": c["recording_id"], "segment_id": c["segment_id"],
             "start": c["start"], "end": c["end"], "source": c["source"],
             "segment_start": c.get("segment_start"), "segment_end": c.get("segment_end"),
             "kind": c["kind"], "canonicalization": bool(c.get("canonicalization")),
             "split": by_id[c["recording_id"]]["split"], "verified_audio": False,
             "expected_target_id": None, "actual_text": None} for c in candidates]


def _review_html(path: Path, candidates: list[dict[str, Any]], recordings: list[dict[str, Any]],
                 labels: list[dict[str, Any]], clips: dict[str, str]) -> None:
    payload = {"candidates": candidates, "recordings": {r["recording_id"]: r for r in recordings},
               "labels": labels, "clips": clips}
    page = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Terminology pilot audio review</title><style>
body{font:16px system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#202124}article{border:1px solid #bbb;border-radius:8px;padding:1rem;margin:1rem 0}blockquote{white-space:pre-wrap;background:#f4f4f4;padding:.7rem}label{display:block;margin:.5rem 0}button{padding:.65rem 1rem}audio{display:block;margin:.6rem 0;max-width:100%}.warning{color:#8a3400}
</style><h1>Проверка терминологии по аудио</h1><p>Для проверенной метки прослушайте аудио, выберите точную грамматическую форму или «без исправления» и подтвердите решение отдельной галочкой. Неуверенные случаи оставьте непроверенными.</p><div id="items"></div><button id="export">Скачать labels.json</button><script>
const DATA=__DATA__;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const root=document.querySelector('#items');
for(const c of DATA.candidates){const row=DATA.labels.find(x=>x.candidate_id===c.id), article=document.createElement('article');
const ctx=(c.context||[]).map(x=>esc(x.text)).join('\n');
const opts=(c.choices||[]).map(o=>`<label><input type="radio" name="${esc(c.id)}" value="${esc(o.id)}"> ${esc(o.text)} <small>${esc(o.description)}</small></label>`).join('');
const clip=DATA.clips[c.id];
article.innerHTML=`<h2>${esc(c.topic)} · ${esc(c.kind)} · ${esc(row.split)}</h2><p>Запись ${esc(c.recording_id)}, сегмент ${esc(c.segment_id)}, ${esc(c.start)}–${esc(c.end)} с. Источник: ${esc(c.source)}</p><blockquote>${ctx}\n
${esc(c.source)}</blockquote>${clip?`<audio controls preload="none" src="${esc(clip)}"></audio>`:'<p class="warning">Аудиофрагмент недоступен. Эту метку нельзя подтвердить.</p>'}${opts}<label><input type="radio" name="${esc(c.id)}" value="__nochange"> На слух исправление не нужно</label><label><input type="radio" name="${esc(c.id)}" value="__uncertain" checked> Не уверен(а)</label><label><input type="checkbox" data-confirm="${esc(c.id)}"> Я прослушал(а) аудио и подтверждаю выбранный вариант</label>`;
const update=()=>{const selected=article.querySelector('input[type=radio]:checked')?.value, checked=Boolean(article.querySelector('[data-confirm]').checked), verified=Boolean(clip)&&selected!=='__uncertain'&&Boolean(selected)&&checked;row.verified_audio=verified;row.expected_target_id=verified&&selected!=='__nochange'?selected:null;row.actual_text=verified&&selected!=='__nochange'?(c.choices||[]).find(o=>o.id===selected)?.text:(verified?c.source:null);};
article.addEventListener('change',update);root.append(article);}
document.querySelector('#export').addEventListener('click',()=>{const blob=new Blob([JSON.stringify({schema_version:2,labels:DATA.labels},null,2)+'\n'],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='labels.json';a.click();URL.revokeObjectURL(a.href);});
</script></html>'''.replace("__DATA__", _json_for_script(payload))
    path.write_text(page, encoding="utf-8")


def prepare(*, archive_root: str | Path, development: list[str], holdout: list[str],
            glossary_file: str | Path, output_dir: str | Path, clips: bool = True,
            ffmpeg: str = "ffmpeg", force: bool = False,
            confirm_independent_meetings: bool = False) -> dict[str, Any]:
    """Create a read-only archive snapshot, candidate audio clips, and review page."""
    archive = Path(archive_root).expanduser().resolve(strict=True)
    if not (archive / "meetings").is_dir():
        raise ValueError("Archive root must contain meetings/")
    output = Path(output_dir).expanduser().absolute()
    if _inside(output, archive):
        raise ValueError("Output directory cannot be inside the source archive")
    def refs(values: list[str]) -> list[tuple[str, str]]:
        parsed=[]
        for value in values:
            rid,sep,meeting=value.partition("=")
            parsed.append((rid,meeting if sep else rid))
        return parsed
    dev_refs, hold_refs = refs(development), refs(holdout)
    dev_ids, hold_ids = {rid for rid,_ in dev_refs}, {rid for rid,_ in hold_refs}
    dev_meetings, hold_meetings = {mid for _,mid in dev_refs}, {mid for _,mid in hold_refs}
    if not dev_refs or not hold_refs or dev_ids & hold_ids or dev_meetings & hold_meetings:
        raise ValueError("Provide disjoint development and holdout recordings and meeting ids")
    if any(not rid or not mid for rid,mid in dev_refs+hold_refs):
        raise ValueError("Recording and meeting ids must be non-empty")
    glossary = _read(Path(glossary_file).expanduser().resolve(strict=True))
    if glossary.get("schema_version") != 1 or not isinstance(glossary.get("entries"), list):
        raise ValueError("Unsupported glossary schema")
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / "dataset.json", output / "labels.json", output / "review.html"]
    if not force and any(path.exists() for path in paths):
        raise FileExistsError("Output dataset/review files already exist; use --force to replace them")
    recordings: list[dict[str, Any]] = []
    media: dict[str, Path | None] = {}
    hashes: set[str] = set()
    for split, refs_for_split in (("development", dev_refs), ("holdout", hold_refs)):
        for rid, meeting_id in refs_for_split:
            recording = _prepare_recording(archive, rid, meeting_id, split, glossary.get("topic", "Terminology"))
            if recording["source_sha256"] in hashes:
                raise ValueError("Duplicate source hashes or development/holdout leakage")
            hashes.add(recording["source_sha256"])
            media[rid] = _media_for(archive, recording)
            recordings.append(recording)
    if len({r["recording_id"] for r in recordings}) != len(recordings):
        raise ValueError("Duplicate recording ids")
    candidates = _candidates(recordings, glossary)
    by_id = {r["recording_id"]: r for r in recordings}
    labels = _initial_labels(candidates, by_id)
    clip_paths: dict[str, str] = {}
    if clips:
        clips_dir = output / "clips"
        clips_dir.mkdir(exist_ok=True)
        for candidate in candidates:
            source = media[candidate["recording_id"]]
            start, end = candidate.get("segment_start"), candidate.get("segment_end")
            if source is None or not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or end <= start:
                continue
            begin = max(0.0, float(start) - 2)
            finish = float(end) + 2
            target = clips_dir / f"{hashlib.sha256(candidate['id'].encode()).hexdigest()[:24]}.mp3"
            proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", str(begin), "-i", str(source),
                                  "-t", str(finish - begin), "-vn", "-ac", "1", "-ar", "16000", str(target)],
                                 shell=False, capture_output=True, text=True)
            if proc.returncode != 0:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg failed while extracting candidate audio: {proc.stderr.strip()[:500]}")
            clip_paths[candidate["id"]] = "clips/" + target.name
    dataset = {"schema_version": 2, "glossary": glossary, "recordings": recordings,
               "candidates": candidates,
               "split_independence_confirmed": bool(confirm_independent_meetings),
               "split_meetings": {split: sorted({r["meeting_id"] for r in recordings if r["split"] == split})
                                  for split in ("development", "holdout")}}
    (output / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "labels.json").write_text(json.dumps({"schema_version": 2, "labels": labels}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _review_html(output / "review.html", candidates, recordings, labels, clip_paths)
    return {"recordings": len(recordings), "candidates": len(candidates), "audio_clips": len(clip_paths),
            "output_dir": str(output), "archive_unchanged": True}


def _seconds(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number or null")
    return float(value)


def evaluate(dataset: dict[str, Any], labels_doc: dict[str, Any], results_doc: dict[str, Any],
             timing: dict[str, Any], *, minimum_holdout_applied: int = 200) -> dict[str, Any]:
    """Score only verified labels and return pass/fail/insufficient evidence."""
    if dataset.get("schema_version") != 2 or labels_doc.get("schema_version") != 2:
        raise ValueError("Pilot dataset and labels must use schema_version 2")
    recordings, candidates = dataset.get("recordings"), dataset.get("candidates")
    labels, results = labels_doc.get("labels"), results_doc.get("results")
    if not all(isinstance(value, list) for value in (recordings, candidates, labels, results)):
        raise ValueError("recordings, candidates, labels and results must be lists")
    recs: dict[str, dict[str, Any]] = {}
    meetings: dict[str, str] = {}
    for r in recordings:
        rid, meeting, split = r.get("recording_id"), r.get("meeting_id"), r.get("split")
        if not isinstance(rid, str) or not rid or rid in recs or not isinstance(meeting, str) or not meeting or split not in {"development", "holdout"}:
            raise ValueError("invalid or duplicate recording / meeting / split")
        if meeting in meetings and meetings[meeting] != split:
            raise ValueError(f"meeting leakage across splits: {meeting}")
        recs[rid], meetings[meeting] = r, split
    by_candidate: dict[str, dict[str, Any]] = {}
    for c in candidates:
        cid = c.get("id")
        if not isinstance(cid, str) or not cid or cid in by_candidate or c.get("recording_id") not in recs:
            raise ValueError("invalid or duplicate candidate id or recording reference")
        by_candidate[cid] = c
    by_label: dict[str, dict[str, Any]] = {}
    for label in labels:
        cid = label.get("candidate_id")
        if not isinstance(cid, str) or cid in by_label or cid not in by_candidate:
            raise ValueError("invalid, duplicate, or unknown candidate label")
        c, r = by_candidate[cid], recs[by_candidate[cid]["recording_id"]]
        if label.get("recording_id") != r["recording_id"] or label.get("split") != r["split"] or label.get("meeting_id") != r["meeting_id"]:
            raise ValueError(f"label recording, meeting, or split mismatch for {cid}")
        verified = label.get("verified_audio")
        if not isinstance(verified, bool):
            raise ValueError(f"verified_audio must be boolean for {cid}")
        if verified:
            actual, target = label.get("actual_text"), label.get("expected_target_id")
            if not isinstance(actual, str) or not actual:
                raise ValueError(f"audio-verified label requires actual_text: {cid}")
            if target is None:
                if actual != c.get("source"):
                    raise ValueError(f"negative label actual_text differs from ASR source: {cid}")
            else:
                choice = next((o for o in c.get("choices", []) if o.get("id") == target), None)
                if choice is None or actual != choice.get("text"):
                    raise ValueError(f"actual_text does not match approved grammar form for {cid}")
        by_label[cid] = label
    edits: list[dict[str, Any]] = []
    seen_result: set[str] = set()
    for result in results:
        rid = result.get("recording_id")
        if rid not in recs or rid in seen_result or not isinstance(result.get("edits"), list):
            raise ValueError("result has an unknown/duplicate recording or invalid edits")
        seen_result.add(rid)
        for edit in result["edits"]:
            if not isinstance(edit, dict) or edit.get("candidate_id") not in by_candidate or edit.get("recording_id", rid) != rid:
                raise ValueError("edit references unknown candidate or mismatched recording")
            edits.append({**edit, "recording_id": rid})
    edit_ids = [e["candidate_id"] for e in edits]
    if len(edit_ids) != len(set(edit_ids)):
        raise ValueError("duplicate applied edit for candidate")
    buckets = {s: {k: {"tp": 0, "fp": 0, "fn": 0, "verified": 0, "applied": 0}
                   for k in ("asr_error", "alias")} for s in ("development", "holdout")}
    canonical = {"tp": 0, "fp": 0, "fn": 0, "verified": 0, "applied": 0}
    applied = {e["candidate_id"]: e for e in edits}
    unverified_applied = 0
    for cid, c in by_candidate.items():
        label = by_label.get(cid)
        edit = applied.get(cid)
        if label is None or not label["verified_audio"]:
            unverified_applied += int(edit is not None)
            continue
        r = recs[c["recording_id"]]
        bucket = canonical if c.get("canonicalization") else buckets[r["split"]][c["kind"]]
        bucket["verified"] += 1
        if edit:
            bucket["applied"] += 1
            target = label["expected_target_id"]
            expected = next((o for o in c.get("choices", []) if o.get("id") == target), None) if target else None
            if expected and edit.get("target_id") == target and edit.get("replacement") == expected["text"]:
                bucket["tp"] += 1
            else:
                bucket["fp"] += 1
                bucket["fn"] += int(target is not None)
        elif label["expected_target_id"] is not None:
            bucket["fn"] += 1

    def measures(b: dict[str, int]) -> dict[str, Any]:
        pden, rden = b["tp"] + b["fp"], b["tp"] + b["fn"]
        return {**b, "precision": b["tp"] / pden if pden else None,
                "recall": b["tp"] / rden if rden else None}
    by_split = {split: {kind: measures(b) for kind, b in values.items()} for split, values in buckets.items()}
    canon = measures(canonical)
    technical = _seconds(timing.get("technical_baseline_seconds"), "technical_baseline_seconds")
    end_to_end = _seconds(timing.get("end_to_end_seconds"), "end_to_end_seconds")
    events, coverage = timing.get("usage_events"), timing.get("category_coverage")
    categories = {"parent_coordination", "subagent", "tool", "retry"}
    timing_complete = (technical is not None and technical > 0 and end_to_end is not None and end_to_end > 0
                       and end_to_end >= technical and isinstance(events, list) and isinstance(coverage, dict)
                       and categories.issubset(coverage)
                       and all(isinstance(coverage[k], int) and not isinstance(coverage[k], bool) and coverage[k] >= 0 for k in categories))
    incomplete_usage: list[int] = []
    if isinstance(events, list):
        for i, event in enumerate(events):
            if not isinstance(event, dict) or event.get("role") not in categories:
                incomplete_usage.append(i)
                continue
            for field in ("input_tokens", "output_tokens", "wall_time_seconds"):
                value = event.get(field)
                if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    incomplete_usage.append(i)
                    break
    ratio = end_to_end / technical if technical else None
    reasons: list[str] = []
    verified_count = sum(bool(x.get("verified_audio")) for x in by_label.values())
    unreviewed_candidates = sum(not bool(by_label.get(cid, {}).get("verified_audio")) for cid in by_candidate)
    holdout = by_split["holdout"]["asr_error"]
    if not verified_count:
        reasons.append("no_audio_verified_labels")
    if unreviewed_candidates:
        reasons.append("candidate_audio_labels_incomplete")
    if dataset.get("split_independence_confirmed") is not True:
        reasons.append("development_holdout_meeting_independence_unconfirmed")
    if holdout["applied"] < minimum_holdout_applied:
        reasons.append("holdout_verified_applied_asr_minimum_not_met")
    if holdout["precision"] is None or holdout["precision"] < 0.995:
        reasons.append("holdout_asr_precision_below_0.995")
    if holdout["recall"] is None or holdout["recall"] < 0.80:
        reasons.append("holdout_asr_recall_below_0.80")
    dev_positive = sum(b["tp"] + b["fn"] for b in buckets["development"].values())
    dev_missed = sum(b["fn"] for b in buckets["development"].values())
    if dev_positive == 0 or dev_missed:
        reasons.append("development_confirmed_cases_not_all_corrected")
    if unverified_applied:
        reasons.append("applied_edits_without_audio_verified_labels")
    if not timing_complete or incomplete_usage:
        reasons.append("incomplete_timing_or_token_usage_evidence")
    if ratio is None or ratio > 1.5:
        reasons.append("end_to_end_overhead_exceeds_50_percent")
    if canon["applied"] and (canon["precision"] is None or canon["precision"] < 0.995):
        reasons.append("canonicalization_precision_below_0.995")
    insufficient = (not verified_count or not timing_complete or bool(incomplete_usage)
                    or unreviewed_candidates > 0 or dataset.get("split_independence_confirmed") is not True)
    return {"schema_version": 1, "status": "insufficient_evidence" if insufficient else ("pass" if not reasons else "fail"),
            "reasons": reasons, "by_split": by_split, "canonicalization": canon,
            "counts": {"recordings": len(recs), "meetings": len(meetings), "candidate_labels": len(labels),
                       "verified_audio_labels": verified_count, "unverified_applied": unverified_applied,
                       "unreviewed_candidates": unreviewed_candidates,
                       "holdout_verified_applied_asr": holdout["applied"]},
            "timing": {"technical_baseline_seconds": technical, "end_to_end_seconds": end_to_end,
                       "overhead_ratio": ratio, "overhead_limit": 1.5, "category_coverage": coverage,
                       "usage_events": events, "incomplete_usage_event_indexes": sorted(set(incomplete_usage))}}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Create read-only snapshots and human audio-review package")
    prep.add_argument("--archive-root", required=True)
    prep.add_argument("--development", nargs="+", required=True)
    prep.add_argument("--holdout", nargs="+", required=True)
    prep.add_argument("--glossary", required=True)
    prep.add_argument("--output-dir", required=True)
    prep.add_argument("--ffmpeg", default="ffmpeg")
    prep.add_argument("--no-clips", action="store_true")
    prep.add_argument("--confirm-independent-meetings", action="store_true",
                      help="Attest that the declared meeting groups are independent across splits")
    prep.add_argument("--force", action="store_true")
    score = commands.add_parser("evaluate", help="Evaluate verified labels, edits and measured run evidence")
    for flag in ("dataset", "labels", "results", "timing"):
        score.add_argument("--" + flag, required=True)
    score.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare":
            report = prepare(archive_root=args.archive_root, development=args.development, holdout=args.holdout,
                             glossary_file=args.glossary, output_dir=args.output_dir, clips=not args.no_clips,
                             ffmpeg=args.ffmpeg, force=args.force,
                             confirm_independent_meetings=args.confirm_independent_meetings)
        else:
            report = evaluate(_read(Path(args.dataset)), _read(Path(args.labels)), _read(Path(args.results)),
                              _read(Path(args.timing)), minimum_holdout_applied=200)
            if args.output:
                Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "insufficient_evidence", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
