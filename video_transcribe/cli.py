"""JSON command line interface shared with the MCP implementation."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

from .archive import RecordingArchive, _read, transcript_is_ready
from .catalog import Catalog
from .config import resolve_config
from .jobs import JobManager
from .preparation import (find_active_preparation, inspect_media_files, prepare_media_files,
                          read_prepared_transcript, reuse_staged_part)
from .terminology import Terminology
from .transcript_view import project_transcript


def _catalog(config):
    env_model=os.environ.get("MEETING_EMBEDDING_MODEL") or os.environ.get("VT_MODEL_ROOT")
    model_path=None if env_model else config.model_dir/"multilingual-e5-small"/"onnx"
    return Catalog(config.root,embedding_model_path=model_path)


def _emit(value):
    sys.stdout.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def _parser():
    parser = argparse.ArgumentParser(prog="video-transcribe")
    parser.add_argument("--root", help="Archive root; defaults to VT_ARCHIVE_ROOT or the user data directory")
    parser.add_argument("--config", dest="config_file", help="Trusted JSON configuration file")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("prepare")
    p.add_argument("source", nargs="?", help="Recording ID or local source path")
    p.add_argument(
        "--paths",
        nargs="+",
        help="Two or more paths to import as one ordered composite recording",
    )
    p.add_argument("--title")
    p.add_argument(
        "--profile",
        choices=("parakeet", "qwen", "whisper", "nemotron", "kontur_punctuation"),
    )
    p.add_argument("--options-json", help="JSON object of preparation options")
    p.add_argument(
        "--reprocess",
        action="store_true",
        help="Explicitly rerun technical preparation for a retained transcript",
    )
    p.add_argument("--no-worker", action="store_true")
    p = subs.add_parser("setup-models")
    p.add_argument("--check", action="store_true", help="Show a read-only setup plan")
    p.add_argument("--profiles", nargs="+")
    p.add_argument("--backend")
    p = subs.add_parser("jobs")
    p.add_argument("--limit", type=int, default=50)
    p = subs.add_parser("status")
    p.add_argument("job_id")
    p = subs.add_parser("cancel")
    p.add_argument("job_id")
    p = subs.add_parser("resume")
    p.add_argument("job_id")
    p = subs.add_parser("approve-cpu")
    p.add_argument("job_id")
    p.add_argument("stage")
    p.add_argument("--approved", action=argparse.BooleanOptionalAction, default=True)
    p = subs.add_parser("list")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--date-from")
    p.add_argument("--date-to")
    p.add_argument("--undated", action="store_true")
    p.add_argument("--kind", choices=("audio", "video"))
    p.add_argument("--ready", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--has-media", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--sort", choices=("asc", "desc"), default="desc")
    p = subs.add_parser("search")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--mode", choices=("hybrid", "text", "semantic"), default="hybrid")
    p.add_argument("--date-from")
    p.add_argument("--date-to")
    p.add_argument("--undated", action="store_true")
    p.add_argument("--sort", choices=("asc", "desc"), default="desc")
    p.add_argument("--kind", choices=("audio", "video"))
    p.add_argument("--ready", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--has-media", action=argparse.BooleanOptionalAction, default=None)
    p = subs.add_parser("read-transcript")
    p.add_argument("recording_id")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--view", choices=("legacy", "compact", "detailed"), default="legacy"
    )
    p.add_argument("--evidence-id")
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--expected-revision", type=int)
    p = subs.add_parser("frames")
    p.add_argument("recording_id")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--crop", nargs=4, type=int)
    p = subs.add_parser("summary")
    p.add_argument("recording_id")
    p.add_argument("--text")
    p.add_argument("--transcript-revision", type=int, required=True)
    p.add_argument("--coverage-complete", action="store_true")
    p = subs.add_parser("date")
    p.add_argument("recording_id")
    p.add_argument("date", nargs="?")
    p.add_argument("--confirmed", action="store_true")
    p.add_argument(
        "--clear",
        action="store_true",
        help="Explicitly clear the confirmed meeting date and mark it undated",
    )
    p = subs.add_parser("migrate")
    p.add_argument("legacy_root")
    p = subs.add_parser("delete-media")
    p.add_argument("recording_id")
    p.add_argument("--confirm", action="store_true", required=True)
    p = subs.add_parser("inspect-media-files")
    p.add_argument("paths", nargs="+")
    p = subs.add_parser("prepare-media-files")
    p.add_argument("paths", nargs="+")
    p.add_argument("--options-json")
    p = subs.add_parser("read-prepared-transcript")
    p.add_argument("preparation_id")
    p.add_argument("--part-id")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    subs.add_parser("terminology-glossary")
    p = subs.add_parser("terminology-save-glossary")
    p.add_argument("file")
    p.add_argument("--expected-revision", type=int, required=True)
    p.add_argument("--confirmed", action="store_true", required=True)
    p = subs.add_parser("terminology-begin")
    p.add_argument("--recording-id")
    p.add_argument("--part-id")
    p.add_argument("--preparation-id")
    p.add_argument("--confirmed", action="store_true", required=True)
    p = subs.add_parser("terminology-status")
    p.add_argument("--recording-id")
    p.add_argument("--part-id")
    p.add_argument("--preparation-id")
    p = subs.add_parser("terminology-next-batch")
    p.add_argument("--recording-id")
    p.add_argument("--part-id")
    p.add_argument("--preparation-id")
    p = subs.add_parser("terminology-submit-batch")
    p.add_argument("batch_id")
    p.add_argument("--recording-id")
    p.add_argument("--part-id")
    p.add_argument("--preparation-id")
    p.add_argument("--decisions-json", required=True)
    p.add_argument("--transcript-revision", type=int, required=True)
    p.add_argument("--glossary-revision", type=int, required=True)
    p.add_argument("--provenance-json", required=True)
    p = subs.add_parser("delete-recording")
    p.add_argument("recording_id")
    p.add_argument("--confirm", action="store_true", required=True)
    p.add_argument("--replacement-recording-id")
    subs.add_parser("doctor")
    return parser


def _read_transcript(
    archive,
    recording_id,
    start=None,
    end=None,
    limit=100,
    offset=0,
    *,
    view="legacy",
    evidence_id=None,
    context=0,
    expected_revision=None,
):
    m = archive.get(recording_id)
    data = _read(archive.directory(recording_id) / "transcript.json", {"segments": []})
    projected = project_transcript(
        archive,
        recording_id,
        m,
        data,
        view=view,
        evidence_id=evidence_id,
        context=context,
        expected_revision=expected_revision,
        limit=limit,
        offset=offset,
        start=start,
        end=end,
    )
    if projected is not None:
        return projected
    rows = []
    for seg in data.get("segments",[]):
        try:
            s=float(seg["start"]) if seg.get("start") is not None else None
            e=float(seg["end"]) if seg.get("end") is not None else s
        except (TypeError,ValueError): s=e=None
        if start is not None and (e is None or e < start): continue
        if end is not None and (s is None or s > end): continue
        rows.append(seg)
    page = rows[max(0, offset) : max(0, offset) + max(0, min(limit, 500))]
    next_offset = offset + len(page)
    return {"recording_id":recording_id,"transcript_revision":m.get("transcript_revision",0),"segments":page,
            "total":len(rows),"next_offset":next_offset if next_offset<len(rows) else None,"complete":next_offset>=len(rows)}


def _frames(archive, recording_id, start=0, end=None, limit=8, offset=0, crop=None):
    folder=archive.directory(recording_id); manifest=_read(folder/"frames.json",{"frames":[]})
    values=manifest.get("frames",[]); total_before=len(values)
    selected=[]
    for frame in values:
        at=frame.get("start")
        if at is None: continue
        if float(at)<start or end is not None and float(at)>=end: continue
        selected.append(frame)
    total=len(selected); limit=max(0,min(int(limit),8)); page=selected[max(0,offset):max(0,offset)+limit]
    images=[]
    for item in page:
        rel=item.get("path")
        if not rel: continue
        path=folder.joinpath(*Path(rel).parts)
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file(): continue
        data=path.read_bytes()
        if crop is not None:
            if len(crop)!=4 or crop[0]<0 or crop[1]<0 or crop[2]<=0 or crop[3]<=0:
                raise ValueError("crop must be [x, y, width, height] with non-negative origin and positive size")
            from io import BytesIO
            from PIL import Image
            with Image.open(BytesIO(data)) as image:
                box=(crop[0],crop[1],crop[0]+crop[2],crop[1]+crop[3])
                if box[2]>image.width or box[3]>image.height: raise ValueError("crop exceeds frame dimensions")
                result=image.crop(box); out=BytesIO(); result.save(out,format="JPEG"); data=out.getvalue()
        metadata={key:value for key,value in item.items() if key != "path"}
        images.append({"metadata":metadata,"jpeg":data})
    next_offset=offset+len(page)
    return {"recording_id":recording_id,"items":[x["metadata"] for x in images],"total":total,"total_frames":total_before,
            "next_offset":next_offset if next_offset<total else None,"complete":next_offset>=total,"images":images}


def dispatch(args):
    config = resolve_config(args.root, args.config_file)
    if args.command=="inspect-media-files":
        return inspect_media_files(config,args.paths)
    if args.command == "read-prepared-transcript":
        return read_prepared_transcript(
            config,
            args.preparation_id,
            args.part_id,
            args.start,
            args.end,
            args.limit,
            args.offset,
            **(
                {
                    "view": args.view,
                    "evidence_id": args.evidence_id,
                    "context": args.context,
                    "expected_revision": args.expected_revision,
                }
                if args.view != "legacy"
                or args.evidence_id
                or args.context
                or args.expected_revision is not None
                else {}
            ),
        )
    archive = RecordingArchive(config.root)
    catalog = _catalog(config)
    jobs = JobManager(config.root, config)
    cmd = args.command
    if cmd == "terminology-glossary":
        return Terminology(config.root).get_glossary()
    if cmd == "terminology-save-glossary":
        document = json.loads(
            Path(args.file).expanduser().read_text(encoding="utf-8-sig")
        )
        if not isinstance(document, dict):
            raise ValueError("Glossary file must contain a JSON object")
        return Terminology(config.root).save_glossary(
            document, args.expected_revision, confirmed=args.confirmed
        )
    if (
        cmd.startswith("terminology-")
        and cmd != "terminology-save-glossary"
        and cmd != "terminology-glossary"
    ):
        service, term_id = _terminology_target(
            config, args.recording_id, args.part_id, args.preparation_id
        )
        if cmd == "terminology-begin":
            if not args.confirmed:
                raise ValueError(
                    "--confirmed is required to begin a terminology correction run"
                )
            return service.prepare(term_id, glossary_root=config.root)
        if cmd == "terminology-status":
            return service.status(term_id)
        if cmd == "terminology-next-batch":
            return service.next_batch(term_id)
        decisions = json.loads(args.decisions_json)
        provenance = json.loads(args.provenance_json)
        if not isinstance(decisions, list) or not isinstance(provenance, dict):
            raise ValueError(
                "decisions-json must be an array and provenance-json an object"
            )
        return service.submit_batch(
            term_id,
            args.batch_id,
            decisions,
            transcript_revision=args.transcript_revision,
            glossary_revision=args.glossary_revision,
            provenance=provenance,
        )
    if cmd=="prepare":
        if args.paths is not None:
            if args.source is not None or len(args.paths)<2: raise ValueError("Use --paths with at least two files and no source argument")
            manifest=archive.import_files(args.paths,args.title)
            rid=manifest["recording_id"]
        else:
            if args.source is None: raise ValueError("Provide source or --paths")
            try: archive.get(args.source); rid=args.source
            except (ValueError,KeyError):
                manifest=archive.import_file(Path(args.source),args.title); rid=manifest["recording_id"]
        options=json.loads(args.options_json) if args.options_json else {}
        if not isinstance(options,dict): raise ValueError("--options-json must contain a JSON object")
        if args.profile:
            role= "asr" if args.profile in {"parakeet","qwen","whisper"} else "diarization" if args.profile=="nemotron" else "punctuation"
            options.setdefault("roles",{}).setdefault(role,{})["profile"]=args.profile
        if args.reprocess: options["reprocess"]=True
        manifest=archive.get(rid)
        source_hashes=([item.get("sha256") for item in manifest.get("source",{}).get("parts",[])]
                       if args.paths is not None else [manifest.get("source",{}).get("sha256")])
        active=find_active_preparation(config,source_hashes,options,jobs=jobs)
        if active:
            return {"recording_id":rid,"manifest":manifest,"job":active["job"],
                    "preparation_id":active["preparation_id"],"publication_pending":True,
                    "next_actions":["status","prepare"]}
        if args.paths is None:
            reuse_staged_part(config.root, manifest.get("source", {}).get("sha256"), archive, rid, options)
            manifest=archive.get(rid)
        if transcript_is_ready(manifest) and not options.get("reprocess"):
            if options: raise ValueError("A retained transcript is already available; pass --reprocess to rerun technical stages.")
            existing=next((item for item in jobs.list_jobs() if item["recording_id"]==rid and item["state"] in {"queued","running","awaiting_cpu_approval","failed","cancelled","awaiting_summary"}),None)
            if existing:
                actions=["resume_job","job_status"] if existing["state"] in {"failed","cancelled"} else ["job_status"]
                if existing["state"]=="awaiting_summary": actions=["read_transcript","publish_summary"]
                return {"recording_id":rid,"manifest":manifest,"job":existing,"next_actions":actions}
            ready=manifest.get("stages",{}).get("summary",{})
            actions=["search_recordings","read_transcript"] if ready.get("status")=="ready" and ready.get("transcript_revision")==manifest.get("transcript_revision") else ["read_transcript","publish_summary"]
            return {"recording_id":rid,"manifest":manifest,"job":None,"next_actions":actions}
        return jobs.submit(rid,options,start_worker=not args.no_worker)
    if cmd=="setup-models":
        from .models.setup import plan_setup
        if args.check: return plan_setup(config,args.profiles,args.backend)
        return jobs.submit("__models__",{"kind":"model_setup","profiles":args.profiles,"backend":args.backend},start_worker=True)
    if cmd=="jobs": return jobs.list_jobs()[:max(0,args.limit)]
    if cmd in {"status","cancel","resume"}:
        return jobs.get(args.job_id) if cmd=="status" else getattr(jobs,cmd)(args.job_id)
    if cmd=="approve-cpu": return jobs.approve_cpu(args.job_id,args.stage,args.approved)
    if cmd=="list": return catalog.list_recordings(args.limit,args.offset,date_from=args.date_from,date_to=args.date_to,undated=args.undated,kind=args.kind,ready=args.ready,has_media=args.has_media,sort=args.sort)
    if cmd=="search": return catalog.search(args.query,args.limit,args.offset,mode=args.mode,date_from=args.date_from,date_to=args.date_to,undated=args.undated,sort=args.sort,kind=args.kind,ready=args.ready,has_media=args.has_media)
    if cmd == "read-transcript":
        return _read_transcript(
            archive,
            args.recording_id,
            args.start,
            args.end,
            args.limit,
            args.offset,
            view=args.view,
            evidence_id=args.evidence_id,
            context=args.context,
            expected_revision=args.expected_revision,
        )
    if cmd=="frames":
        value=_frames(archive,args.recording_id,args.start,args.end,args.limit,args.offset,args.crop)
        value["images"]=[{"metadata":item["metadata"],"jpeg_base64":base64.b64encode(item["jpeg"]).decode("ascii")} for item in value["images"]]
        return value
    if cmd=="summary":
        text=args.text if args.text is not None else sys.stdin.read()
        result=archive.write_summary(args.recording_id,text,args.transcript_revision,args.coverage_complete); jobs.summary_published(args.recording_id,args.transcript_revision); catalog.rebuild(semantic=False); return result
    if cmd=="date":
        if args.clear:
            if args.date is not None: raise ValueError("Do not supply a date with --clear")
            day=None
        else:
            if not args.confirmed or args.date is None: raise ValueError("Provide a date and explicit --confirmed, or use --clear")
            day=args.date
        result=archive.confirm_date(args.recording_id,day,True,{"source":"explicit_user_confirmation"}); catalog.rebuild(semantic=False); return result
    if cmd=="migrate":
        result=archive.migrate_legacy(args.legacy_root); catalog.rebuild(semantic=False); return result
    if cmd=="delete-media":
        if not args.confirm: raise ValueError("Explicit --confirm is required to delete recording media")
        result=archive.delete_media(args.recording_id); catalog.rebuild(semantic=False); return result
    if cmd=="prepare-media-files":
        options=json.loads(args.options_json) if args.options_json else {}
        if not isinstance(options,dict): raise ValueError("--options-json must contain a JSON object")
        return prepare_media_files(config,args.paths,options)
    if cmd=="delete-recording":
        result=archive.delete_recording(args.recording_id,confirmed=args.confirm,replacement_recording_id=args.replacement_recording_id)
        catalog.rebuild(semantic=False); return result
    if cmd=="doctor":
        return {"root":str(config.root),"root_writable":os_access(config.root),"model_dir":str(config.model_dir),"model_dir_writable":os_access(config.model_dir),"cache_dir":str(config.cache_dir),"cache_dir_writable":os_access(config.cache_dir),"profiles":__import__("video_transcribe.models",fromlist=["list_profiles"]).list_profiles(config.values.get("model_config"))}
    raise ValueError(f"Unsupported command {cmd}")


def _terminology_target(config, recording_id, part_id, preparation_id):
    """Resolve only an explicit recording or private preparation to its leaf archive."""
    from .archive import _read

    if (recording_id is None) == (preparation_id is None):
        raise ValueError("Provide exactly one of recording_id or preparation_id")
    root = config.root
    selected_id = recording_id
    if preparation_id is not None:
        if (
            not isinstance(preparation_id, str)
            or len(preparation_id) != 64
            or any(ch not in "0123456789abcdef" for ch in preparation_id.lower())
        ):
            raise ValueError("Invalid preparation_id")
        prep_dir = (root / ".preparations" / preparation_id).resolve()
        if not prep_dir.is_relative_to((root / ".preparations").resolve()):
            raise ValueError("Preparation is outside the archive preparation store")
        state = _read(prep_dir / "preparation.json", {})
        if state.get("preparation_id") != preparation_id:
            raise KeyError(preparation_id)
        root = prep_dir / "archive"
        selected_id = state.get("recording_id")
        if not selected_id:
            raise ValueError("Preparation has no recording id")
        target_archive = RecordingArchive(root)
        manifest = target_archive.get(selected_id)
        if manifest.get("schema_version") == 2:
            if not part_id:
                raise ValueError("A composite preparation requires part_id")
            allowed = {part.get("part_id") for part in manifest.get("parts", [])}
            if part_id not in allowed:
                raise ValueError("part_id is not part of this preparation")
            target_archive = target_archive.part_archive(selected_id)
            selected_id = part_id
        elif part_id is not None:
            raise ValueError("part_id is only valid for a composite preparation")
    else:
        target_archive = RecordingArchive(root)
        manifest = target_archive.get(recording_id)
        if manifest.get("schema_version") == 2:
            if not part_id:
                raise ValueError("A composite recording requires part_id")
            allowed = {part.get("part_id") for part in manifest.get("parts", [])}
            if part_id not in allowed:
                raise ValueError("part_id is not part of this composite recording")
            target_archive = target_archive.part_archive(recording_id)
            selected_id = part_id
        elif part_id is not None:
            raise ValueError("part_id is only valid for a composite recording")
    return Terminology(target_archive.root), selected_id


def os_access(path):
    try: Path(path).mkdir(parents=True,exist_ok=True); probe=Path(path)/".write-check"; probe.write_text("",encoding="utf-8"); probe.unlink(); return True
    except OSError: return False


def main(argv=None):
    for stream in (sys.stdin,sys.stdout,sys.stderr):
        reconfigure=getattr(stream,"reconfigure",None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8",errors="strict")
    parser=_parser()
    try:
        args=parser.parse_args(argv); _emit(dispatch(args)); return 0
    except Exception as exc:
        _emit({"error":{"type":type(exc).__name__,"message":str(exc)}}); return 1
