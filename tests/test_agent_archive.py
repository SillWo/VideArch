import hashlib
import json
import shutil

import pytest

from video_transcribe import RecordingArchive


def test_renamed_dedup_portable_and_source_hash_survives_delete(tmp_path):
    src = tmp_path / "call.wav"
    src.write_bytes(b"audio-bytes")
    archive = RecordingArchive(tmp_path / "archive")
    first = archive.import_file(src)
    renamed = tmp_path / "renamed.wav"
    shutil.copyfile(src, renamed)
    second = archive.import_file(renamed)
    assert first["recording_id"] == second["recording_id"]
    assert first["source"]["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    moved = tmp_path / "moved"
    shutil.copytree(archive.root, moved)
    relocated = RecordingArchive(moved)
    assert relocated.get(first["recording_id"])["source"]["sha256"] == first["source"]["sha256"]
    relocated.delete_media(first["recording_id"])
    assert relocated.get(first["recording_id"])["source"]["sha256"] == first["source"]["sha256"]
    assert not (relocated.directory(first["recording_id"]) / first["media"]["path"]).exists()


def test_reimport_restores_missing_media_without_resetting_archive_and_keeps_valid_compact_copy(tmp_path):
    source=tmp_path/"call.wav"; source.write_bytes(b"original source bytes")
    archive=RecordingArchive(tmp_path/"archive"); imported=archive.import_file(source)
    rid=imported["recording_id"]
    archive.write_transcript(rid,[{"id":"s","start":1,"end":2,"text":"retained speech"}])
    archive.write_summary(rid,"Retained summary",1,True)
    archive.confirm_date(rid,"2024-02-03",True)
    archive.delete_media(rid)
    after_delete=archive.get(rid); transcript_revision=after_delete["transcript_revision"]
    restored=archive.import_file(source)
    assert restored["recording_id"]==rid and restored["media"]["present"] is True
    assert restored["transcript_revision"]==transcript_revision
    assert restored["date"]["confirmed"]=="2024-02-03"
    assert archive.get(rid)["stages"]["summary"]["status"]=="ready"
    compact=archive.directory(rid)/"media"/"compact.opus"; compact.write_bytes(b"validated compact audio")
    archive.publish_media(rid,{"path":"media/compact.opus","kind":"audio","profile":{"codec":"test"}})
    revision=archive.get(rid)["revision"]
    duplicate=archive.import_file(source)
    assert duplicate["media"]["path"]=="media/compact.opus"
    assert duplicate["revision"]==revision


def test_summary_revision_and_coverage(tmp_path):
    f = tmp_path / "x.mp3"; f.write_bytes(b"x")
    a = RecordingArchive(tmp_path / "a"); m = a.import_file(f)
    with pytest.raises(ValueError): a.write_summary(m["recording_id"], "summary", 0)
    with pytest.raises(ValueError): a.write_summary(m["recording_id"], "   ", 0, True)
    a.write_transcript(m["recording_id"], [{"id": "1", "start": 1, "end": 2, "text": "hello", "speaker": None}])
    current = a.get(m["recording_id"])["transcript_revision"]
    with pytest.raises(ValueError): a.write_summary(m["recording_id"], "stale", current - 1, True)
    a.write_summary(m["recording_id"], "whole transcript", current, True)
    a.write_transcript(m["recording_id"], [])
    assert a.get(m["recording_id"])["stages"]["summary"]["status"] == "stale"


def test_confirmed_date_validation_update_guards_and_safe_delete(tmp_path):
    f = tmp_path / "x.mp4"; f.write_bytes(b"video")
    a = RecordingArchive(tmp_path / "a"); m = a.import_file(f)
    with pytest.raises(ValueError): a.confirm_date(m["recording_id"], "2025-02-30", True)
    a.confirm_date(m["recording_id"], "2025-02-28", True)
    cleared=a.confirm_date(m["recording_id"], None, True)
    assert cleared["date"]["status"]=="unknown" and cleared["date"]["confirmed"] is None
    with pytest.raises(ValueError): a.update(m["recording_id"], recording_id="outside")
    directory = a.directory(m["recording_id"])
    outside = tmp_path / "outside"; outside.write_text("keep")
    try:
        (directory / "media" / "evil").symlink_to(outside)
    except OSError:
        # Windows may not grant symlink creation to the current account.
        a.delete_media(m["recording_id"])
        assert outside.read_text() == "keep"
        return
    with pytest.raises(ValueError): a.delete_media(m["recording_id"])
    assert outside.read_text() == "keep"


def test_audio_has_no_screen_artifacts_and_active_delete_rejected(tmp_path):
    f = tmp_path / "x.wav"; f.write_bytes(b"audio")
    a = RecordingArchive(tmp_path / "a"); m = a.import_file(f); d = a.directory(m["recording_id"])
    assert not (d / "frames").exists() and not (d / "frames.json").exists()
    a.update(m["recording_id"], stages={"asr": {"status": "active"}})
    with pytest.raises(RuntimeError): a.delete_media(m["recording_id"])


def test_migration_preserves_legacy_effective_edit_frames_and_original(tmp_path):
    from services.meeting_archive import MeetingArchive
    old_root = tmp_path / "old"; old = MeetingArchive(old_root)
    source = tmp_path / "source.mp4"; source.write_bytes(b"untouched media")
    legacy = old.import_file(source, title="Legacy", started_at="2024-05-06T10:00:00Z")
    old.write_transcript(legacy["meeting_id"], [{"id": "s1", "start": 1, "end": 3, "text": "raw", "speaker": "spk1"}])
    old.edit_segment(legacy["meeting_id"], "s1", "edited wording")
    old.confirm_speaker(legacy["meeting_id"], "spk1", "Alex")
    frame_dir = old.meeting_dir(legacy["meeting_id"]) / "frames"; frame_dir.mkdir()
    (frame_dir / "frame.jpg").write_bytes(b"jpeg")
    before = source.read_bytes()
    result = RecordingArchive(tmp_path / "new").migrate_legacy(old_root)
    assert result["count"] == 1
    new = RecordingArchive(tmp_path / "new"); m = new.get(result["migrated"][0]); d = new.directory(m["recording_id"])
    data = json.loads((d / "transcript.json").read_text())
    assert data["segments"][0]["text"] == "edited wording"
    assert data["segments"][0]["speaker"] == "Alex"
    assert (d / "frames" / "frame.jpg").exists()
    assert source.read_bytes() == before
    assert m["stages"]["summary"]["status"] == "pending"
    assert m["date"]["status"]=="unknown" and m["date"]["confirmed"] is None
    assert any(candidate["provenance"]=="legacy_started_at" for candidate in m["date"]["candidates"])


def test_migration_keeps_missing_media_meeting_and_converts_frames(tmp_path):
    from services.meeting_archive import MeetingArchive
    old_root = tmp_path / "old"; old = MeetingArchive(old_root)
    source = tmp_path / "gone.mp4"; source.write_bytes(b"video")
    legacy = old.import_file(source, title="No source", started_at="2022-03-04T08:00:00Z")
    old.write_transcript(legacy["meeting_id"], [{"id":"s","start":2,"end":3,"text":"retained","speaker":"spk1"}])
    old.confirm_speaker(legacy["meeting_id"], "spk1", "Sam")
    old.write_screen_events(legacy["meeting_id"], [{"id":"frame-1","start":2,"end":2,"frame":"frames/f1.jpg","reason":"change"}], status="ready")
    frames=old.meeting_dir(legacy["meeting_id"])/"frames"; frames.mkdir(); (frames/"f1.jpg").write_bytes(b"jpeg")
    old.update_meeting(legacy["meeting_id"], meeting_date_confirmed=True, meeting_date="2023-07-08", meeting_date_source="user")
    old.original_path(legacy["meeting_id"]).unlink()
    target=RecordingArchive(tmp_path/"new")
    result=target.migrate_legacy(old_root)
    assert result["count"]==1
    m=target.get(result["migrated"][0]); d=target.directory(m["recording_id"])
    assert m["media"]["present"] is False and m["media"]["kind"]=="video"
    assert m["date"]["confirmed"]=="2023-07-08"
    assert json.loads((d/"transcript.json").read_text())["segments"][0]["speaker"]=="Sam"
    assert json.loads((d/"frames.json").read_text())["frames"][0]["path"]=="frames/f1.jpg"
    assert (d/"frames/f1.jpg").exists()


def test_cancelled_empty_legacy_speech_remains_cancelled_and_preserves_limitations(tmp_path):
    from services.meeting_archive import MeetingArchive
    old_root=tmp_path/"old"; old=MeetingArchive(old_root)
    source=tmp_path/"cancelled.mp4"; source.write_bytes(b"video")
    legacy=old.import_file(source,title="Cancelled speech",started_at="2025-02-03T10:00:00Z")
    old.update_meeting(legacy["meeting_id"],speech_status="cancelled",status="speech_cancelled",
                       speech_limitations=["Transcription was cancelled before completion."])
    migrated=RecordingArchive(tmp_path/"new").migrate_legacy(old_root)
    target=RecordingArchive(tmp_path/"new")
    manifest=target.get(migrated["migrated"][0])
    data=json.loads((target.directory(manifest["recording_id"])/"transcript.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["transcript"]["status"]=="cancelled"
    assert manifest["stages"]["transcript"]["legacy_status"]=="cancelled"
    assert data["segments"]==[]
    assert data["execution"]["limitations"]==["Transcription was cancelled before completion."]


def test_audio_legacy_migration_never_copies_screen_frames(tmp_path):
    from services.meeting_archive import MeetingArchive
    old=MeetingArchive(tmp_path/"old")
    source=tmp_path/"audio.wav"; source.write_bytes(b"audio")
    m=old.import_file(source)
    old.write_screen_events(m["meeting_id"],[{"id":"screen","start":1,"frame":"frames/f.jpg"}],status="ready")
    frames=old.meeting_dir(m["meeting_id"])/"frames"; frames.mkdir(); (frames/"f.jpg").write_bytes(b"frame")
    migrated=RecordingArchive(tmp_path/"new").migrate_legacy(tmp_path/"old")
    d=RecordingArchive(tmp_path/"new").directory(migrated["migrated"][0])
    assert not (d/"frames").exists() and not (d/"frames.json").exists()


def test_pipeline_media_publish_and_probe_metadata(tmp_path):
    f=tmp_path/"source.wav"; f.write_bytes(b"audio")
    a=RecordingArchive(tmp_path/"archive"); m=a.import_file(f); d=a.directory(m["recording_id"])
    target=d/"media"/"compressed.opus"; target.write_bytes(b"compressed")
    a.publish_media(m["recording_id"], {"path":"media/compressed.opus","kind":"audio","duration_seconds":12,"size_bytes":10})
    a.set_metadata(m["recording_id"], {"date_candidates":[{"value":"2024-01-02T00:00:00Z","provenance":"embedded"}],"streams":[{"codec":"opus"}]})
    updated=a.get(m["recording_id"])
    assert updated["media"]["path"]=="media/compressed.opus"
    assert any(item["provenance"]=="embedded" for item in updated["source"]["creation_candidates"])
    with pytest.raises(ValueError): a.publish_media(m["recording_id"], {"path":"../../outside","kind":"video"})


def test_probe_candidates_merge_original_source_birth_not_archive_copy_time(tmp_path):
    f=tmp_path/"original.wav"; f.write_bytes(b"audio")
    a=RecordingArchive(tmp_path/"archive"); m=a.import_file(f)
    original={"value":"2020-03-04T00:00:00+00:00","provenance":"filesystem_birthtime"}
    path=a.directory(m["recording_id"])/"manifest.json"
    data=json.loads(path.read_text(encoding="utf-8")); data["source"]["creation_candidates"]=[original]; data["date"]["candidates"]=[original]
    path.write_text(json.dumps(data),encoding="utf-8")
    embedded={"value":"2020-03-05T00:00:00Z","provenance":"embedded_creation_time"}
    a.set_metadata(m["recording_id"],{"date_candidates":[embedded],"filesystem_copy_birthtime":"2026-01-02T00:00:00Z"})
    updated=a.get(m["recording_id"])
    assert updated["source"]["creation_candidates"]==[original,embedded]
    assert updated["date"]["status"]=="unknown" and updated["date"]["confirmed"] is None


def test_corrupt_copy_is_rejected_before_manifest_publish(tmp_path, monkeypatch):
    import video_transcribe.archive as archive_module
    source=tmp_path/"moving.bin"; source.write_bytes(b"trusted source")
    original=archive_module.shutil.copy2
    def corrupted_copy(src,dst):
        result=original(src,dst)
        with open(dst,"ab") as stream: stream.write(b"corruption")
        return result
    monkeypatch.setattr(archive_module.shutil,"copy2",corrupted_copy)
    archive=RecordingArchive(tmp_path/"archive")
    with pytest.raises(OSError,match="changed while it was being copied"):
        archive.import_file(source)
    assert not list((archive.root/"meetings").glob("*/manifest.json"))


def test_full_transcript_is_exported_separately_from_summary(tmp_path):
    f=tmp_path/"a.wav"; f.write_bytes(b"a")
    a=RecordingArchive(tmp_path/"a"); m=a.import_file(f)
    a.write_transcript(m["recording_id"],[{"id":"s1","start":8,"end":9,"speaker":"A","text":"rare phrase absent from summary"}])
    a.write_summary(m["recording_id"],"Call navigation",1,True)
    d=a.directory(m["recording_id"])
    assert "rare phrase" in (d/"transcript.md").read_text()
    assert "rare phrase" not in (d/"summary.md").read_text()
