import json

import pytest

from video_transcribe import RecordingArchive
from video_transcribe.catalog import Catalog


def _ready_parts(archive, recording_id, refs, durations=(10, 20, 30)):
    parts = archive.part_archive(recording_id)
    for ref, duration in zip(refs, durations):
        part = parts.get(ref["part_id"])
        parts.set_metadata(ref["part_id"], {"duration_seconds": duration})
        (parts.directory(ref["part_id"]) / "frames").mkdir(exist_ok=True)
        (parts.directory(ref["part_id"]) / "frames" / "f.jpg").write_bytes(b"jpeg")
        (parts.directory(ref["part_id"]) / "frames.json").write_text(json.dumps({"frames": [{"id": "f", "start": 1, "end": 2, "path": "frames/f.jpg"}]}))
        parts.write_transcript(ref["part_id"], [{"id": "s", "start": 1, "end": 2, "text": f"speech {ref['part_id'][:4]}", "speaker": "spk1", "words": [{"start": 1.1, "end": 1.2, "text": "word"}]}])
        current = parts.get(ref["part_id"])
        stages = dict(current["stages"])
        stages.update({"media": {"status": "ready"}, "frames": {"status": "ready"},
                       "compression": {"status": "ready"}, "pipeline": {"status": "awaiting_summary"}})
        parts.update(ref["part_id"], stages=stages)


def test_import_files_keeps_order_independent_copies_and_rejects_duplicate_content(tmp_path):
    one, two = tmp_path / "same.wav", tmp_path / "same2.wav"
    one.write_bytes(b"one"); two.write_bytes(b"two")
    archive = RecordingArchive(tmp_path / "archive")
    old1 = archive.import_file(one); old2 = archive.import_file(two)
    composite = archive.import_files([one, two])
    assert composite["schema_version"] == 2
    assert composite["source"]["sha256"] != old1["source"]["sha256"]
    assert [p["source"]["sha256"] for p in composite["parts"]] == [old1["source"]["sha256"], old2["source"]["sha256"]]
    assert all((archive.directory(composite["recording_id"]) / p["directory"] / p["media"]["path"]).is_file() for p in composite["parts"])
    assert composite["recording_id"] == archive.import_files([one, two])["recording_id"]
    assert archive.import_files([two, one])["recording_id"] != composite["recording_id"]
    renamed = tmp_path / "renamed.wav"; renamed.write_bytes(one.read_bytes())
    with pytest.raises(ValueError): archive.import_files([one, renamed])
    before = len(list((archive.root / "meetings").glob("*/manifest.json")))
    assert archive.import_file(one)["recording_id"] == old1["recording_id"]
    assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == before == 4


def test_same_basename_parts_are_retained_separately(tmp_path):
    left = tmp_path / "left" / "segment.wav"; right = tmp_path / "right" / "segment.wav"
    left.parent.mkdir(); right.parent.mkdir(); left.write_bytes(b"left"); right.write_bytes(b"right")
    archive = RecordingArchive(tmp_path / "archive")
    composite = archive.import_files([left, right])
    paths = [(archive.directory(composite["recording_id"]) / ref["directory"] / ref["media"]["path"]) for ref in composite["parts"]]
    assert paths[0] != paths[1] and [path.read_bytes() for path in paths] == [b"left", b"right"]


def test_schema_one_search_hit_gets_local_global_and_media_provenance(tmp_path):
    archive = RecordingArchive(tmp_path / "archive")
    source = tmp_path / "single.wav"; source.write_bytes(b"audio")
    manifest = archive.import_file(source)
    archive.write_transcript(manifest["recording_id"], [{"id": "speech", "start": 3, "end": 5, "text": "single retained evidence", "speaker": "A"}])
    hit = Catalog(archive.root).search("retained", mode="text")["results"][0]
    assert hit["part_id"] == manifest["recording_id"]
    assert hit["local_start"] == hit["global_start"] == 3
    assert hit["local_end"] == hit["global_end"] == 5
    assert hit["media_uri"].startswith("file:")


def test_assemble_parts_mixed_parts_offsets_and_search_provenance(tmp_path):
    paths = [tmp_path / "a.wav", tmp_path / "b.mp4", tmp_path / "c.wav"]
    for p, content in zip(paths, (b"audio1", b"video", b"audio2")): p.write_bytes(content)
    archive = RecordingArchive(tmp_path / "archive")
    composite = archive.import_files(paths)
    rid = composite["recording_id"]
    assert composite["media"]["kind"] == "video"
    _ready_parts(archive, rid, composite["parts"])
    assembled = archive.assemble_parts(rid)
    data = json.loads((archive.directory(rid) / "transcript.json").read_text())
    segments = data["segments"]
    assert [s["start"] for s in segments] == [1, 11, 31]
    assert [s["local_start"] for s in segments] == [1, 1, 1]
    assert len({s["id"] for s in segments}) == 3
    assert all(s["speaker"].startswith(s["part_id"] + ":") for s in segments)
    assert all(s["local_speaker"] == "spk1" and s["words"] for s in segments)
    frames = json.loads((archive.directory(rid) / "frames.json").read_text())["frames"]
    assert [f["start"] for f in frames] == [1, 11, 31]
    assert frames[1]["path"].startswith("parts/meetings/")
    before_summary = Catalog(archive.root).search("speech", mode="text")
    assert not any(hit["recording_id"] == rid for hit in before_summary["results"])
    archive.write_summary(rid, "All three sections", assembled["transcript_revision"], True)
    results = Catalog(archive.root).search("speech", mode="text")
    hits = [hit for hit in results["results"] if hit["recording_id"] == rid]
    assert len(hits) == 3
    assert all(hit["scope"] == "part" and hit["global_start"] == hit["start"] and hit["media_uri"].startswith("file:") for hit in hits)
    assert len(hits[0]["parts"]) == 3
    page = Catalog(archive.root).search("speech", mode="text", limit=1, offset=1)
    assert page["total"] == 3 and page["results"][0]["part_id"] in {ref["part_id"] for ref in composite["parts"]}
    revision = archive.get(rid)["transcript_revision"]
    archive.assemble_parts(rid)
    assert archive.get(rid)["transcript_revision"] == revision
    assert archive.get(rid)["stages"]["summary"]["status"] == "ready"


def test_assembly_requires_probe_duration_zero_is_valid_and_summary_requires_parts(tmp_path):
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for i, p in enumerate(paths): p.write_bytes(f"audio{i}".encode())
    archive = RecordingArchive(tmp_path / "archive")
    composite = archive.import_files(paths)
    refs = composite["parts"]
    parts = archive.part_archive(composite["recording_id"])
    for ref in refs:
        parts.write_transcript(ref["part_id"], [])
        part = parts.get(ref["part_id"])
        stages = dict(part["stages"]); stages.update({"pipeline": {"status": "awaiting_summary"},
            "media": {"status": "ready"}, "compression": {"status": "ready"}})
        parts.update(ref["part_id"], stages=stages)
    with pytest.raises(ValueError, match="duration"):
        archive.assemble_parts(composite["recording_id"])
    parts.set_metadata(refs[0]["part_id"], {"duration_seconds": 0})
    parts.set_metadata(refs[1]["part_id"], {"duration_seconds": 3})
    assembled = archive.assemble_parts(composite["recording_id"])
    assert assembled["stages"]["transcript"]["status"] == "empty"


def test_composite_delete_requires_confirmation_and_completed_replacement(tmp_path, monkeypatch):
    paths = [tmp_path / "old1.wav", tmp_path / "old2.wav", tmp_path / "extra.wav"]
    for i, p in enumerate(paths): p.write_bytes(f"data-{i}".encode())
    archive = RecordingArchive(tmp_path / "archive")
    old = archive.import_files(paths[:2]); replacement = archive.import_files(paths)
    _ready_parts(archive, old["recording_id"], old["parts"])
    _ready_parts(archive, replacement["recording_id"], replacement["parts"])
    archive.assemble_parts(old["recording_id"]); archive.assemble_parts(replacement["recording_id"])
    archive.write_summary(old["recording_id"], "Old summary", 1, True)
    with pytest.raises(ValueError, match="confirmed"):
        archive.delete_recording(old["recording_id"])
    with pytest.raises(ValueError, match="summarized"):
        archive.delete_recording(old["recording_id"], confirmed=True, replacement_recording_id=replacement["recording_id"])
    archive.write_summary(replacement["recording_id"], "Replacement summary", 1, True)
    # Active stages block complete deletion.
    active = archive.get(old["recording_id"]); active["stages"]["transcript"] = {"status": "active"}
    (archive.directory(old["recording_id"]) / "manifest.json").write_text(json.dumps(active))
    with pytest.raises(RuntimeError, match="active"):
        archive.delete_recording(old["recording_id"], confirmed=True)
    active["stages"]["transcript"] = {"status": "ready"}
    (archive.directory(old["recording_id"]) / "manifest.json").write_text(json.dumps(active))
    # Removing old composite media does not alter replacement's independent part copies.
    archive.delete_media(old["recording_id"])
    assert all((archive.directory(replacement["recording_id"]) / ref["directory"] / ref["media"]["path"]).is_file() for ref in replacement["parts"])
    cache = archive.root / ".prepared_media"
    old_cache = cache / "old-key"; old_cache.mkdir(parents=True)
    (old_cache / "part.json").write_text(json.dumps({"archive_root": str(archive.directory(old["recording_id"]) / "parts"),
        "recording_id": old["parts"][0]["part_id"]}))
    replacement_cache = cache / "replacement-key"; replacement_cache.mkdir(parents=True)
    (replacement_cache / "part.json").write_text(json.dumps({"archive_root": str(archive.directory(replacement["recording_id"]) / "parts"),
        "recording_id": replacement["parts"][0]["part_id"]}))
    before = Catalog(archive.root).search("speech", mode="text")
    assert any(hit["recording_id"] == replacement["recording_id"] for hit in before["results"])
    import video_transcribe.archive as archive_module
    real_rmtree = archive_module.shutil.rmtree
    monkeypatch.setattr(archive_module.shutil, "rmtree", lambda path: (_ for _ in ()).throw(OSError("blocked")))
    with pytest.raises(RuntimeError, match="incomplete"):
        archive.delete_recording(old["recording_id"], confirmed=True, replacement_recording_id=replacement["recording_id"])
    assert (archive.root / ".deletions" / f"{old['recording_id']}.json").is_file()
    with pytest.raises(RuntimeError, match="pending"):
        archive.import_files(paths[:2])
    monkeypatch.setattr(archive_module.shutil, "rmtree", real_rmtree)
    assert not any(hit["recording_id"] == old["recording_id"] for hit in Catalog(archive.root).search("speech", mode="text")["results"])
    deleted = archive.delete_recording(old["recording_id"], confirmed=True, replacement_recording_id=replacement["recording_id"])
    assert deleted["deleted"]
    assert not (old_cache / "part.json").exists()
    assert (replacement_cache / "part.json").exists()


@pytest.mark.parametrize("state", ["queued", "running", "cancelling", "awaiting_cpu_approval"])
def test_composite_delete_checks_active_sqlite_job_states(tmp_path, state):
    import sqlite3
    source_a, source_b = tmp_path / "a.wav", tmp_path / "b.wav"
    source_a.write_bytes(b"a"); source_b.write_bytes(b"b")
    archive = RecordingArchive(tmp_path / "archive")
    composite = archive.import_files([source_a, source_b])
    with sqlite3.connect(archive.root / "jobs.sqlite3") as db:
        db.execute("CREATE TABLE jobs (recording_id TEXT, state TEXT)")
        db.execute("INSERT INTO jobs VALUES (?, ?)", (composite["recording_id"], state))
    with pytest.raises(RuntimeError, match="active"):
        archive.delete_recording(composite["recording_id"], confirmed=True)


def test_delete_reports_index_failure_and_retry_finishes_tombstone(tmp_path, monkeypatch):
    source = tmp_path / "delete.wav"; source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    manifest = archive.import_file(source)
    rid = manifest["recording_id"]
    archive.write_transcript(rid, [{"id": "s", "start": 0, "end": 1, "text": "remove me"}])
    archive.write_summary(rid, "Delete summary", 1, True)
    catalog = Catalog(archive.root); catalog.rebuild(semantic=False)
    original_rebuild = Catalog.rebuild
    monkeypatch.setattr(Catalog, "rebuild", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("database locked")))
    with pytest.raises(RuntimeError, match="deletion incomplete.*index cleanup failed"):
        archive.delete_recording(rid, confirmed=True)
    marker = archive.root / ".deletions" / f"{rid}.json"
    assert marker.is_file() and not archive.directory(rid).exists()
    monkeypatch.setattr(Catalog, "rebuild", original_rebuild)
    assert archive.delete_recording(rid, confirmed=True)["deleted"]
    assert not marker.exists()


@pytest.mark.parametrize("choice", ["keep_old", "new_only", "replace_old"])
def test_archived_existing_single_choices_keep_sources_and_independent_media(tmp_path, choice):
    old_source, new_source = tmp_path / "old.wav", tmp_path / "new.mp4"
    old_source.write_bytes(b"old original bytes"); new_source.write_bytes(b"new original bytes")
    original = {old_source: old_source.read_bytes(), new_source: new_source.read_bytes()}
    archive = RecordingArchive(tmp_path / "archive")
    old = archive.import_file(old_source)
    old_id = old["recording_id"]
    archive.write_transcript(old_id, [{"id": "old", "start": 0, "end": 1, "text": "old indexed evidence", "speaker": "A"}])
    archive.write_summary(old_id, "Old meeting summary", 1, True)
    if choice == "new_only":
        new = archive.import_file(new_source)
        assert new["schema_version"] == 1
        assert archive.get(old_id)["source"]["sha256"] == old["source"]["sha256"]
        assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == 2
    else:
        composite = archive.import_files([old_source, new_source])
        assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == 2
        if choice == "replace_old":
            _ready_parts(archive, composite["recording_id"], composite["parts"])
            assembled = archive.assemble_parts(composite["recording_id"])
            archive.write_summary(composite["recording_id"], "Combined replacement summary",
                                  assembled["transcript_revision"], True)
            archive.delete_media(old_id)
            assert (archive.directory(composite["recording_id"]) / composite["parts"][0]["directory"] /
                    composite["parts"][0]["media"]["path"]).is_file()
            archive.delete_recording(old_id, confirmed=True, replacement_recording_id=composite["recording_id"])
            assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == 1
            search = Catalog(archive.root).search("old indexed evidence", mode="text")
            assert not any(hit["recording_id"] == old_id for hit in search["results"])
            assert any(hit["recording_id"] == composite["recording_id"] for hit in Catalog(archive.root).search("speech", mode="text")["results"])
        else:
            assert archive.get(old_id)["source"]["sha256"] == old["source"]["sha256"]
    assert {path: path.read_bytes() for path in original} == original

