from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.catalog import Catalog
from video_transcribe.pipeline import prepare_recording
from video_transcribe.terminology import Terminology


def _glossary():
    return {"schema_version": 1, "revision": 0, "topic": "Approved names", "entries": [
        {"id": "acme", "canonical": "Acme", "forms": [{"id": "base", "text": "Acme"}],
         "aliases": [{"text": "Acm", "target_form_id": "base", "mode": "context"}],
         "observed_errors": []},
    ]}


def _pipeline_fixture(tmp_path, *, composite=False):
    root = tmp_path / "archive"
    archive = RecordingArchive(root)
    (root / "settings.json").write_text(
        json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    sources = []
    for index in range(2 if composite else 1):
        source = tmp_path / f"source-{index}.wav"
        source.write_bytes(f"source {index}".encode())
        sources.append(source)
    manifest = archive.import_files(sources) if composite else archive.import_file(sources[0], title="Protected title")
    calls = []

    def probe(_path):
        return {"kind": "audio", "duration_seconds": 4.0, "streams": [], "date_candidates": []}

    def prepare_audio(_path, workdir, **_kwargs):
        wav = Path(workdir) / "normalized.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        import wave
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(b"\0\0" * 64000)
        return {"path": str(wav), "duration_seconds": 4.0, "timeline_origin_seconds": 0}

    def frames(*_args, **_kwargs):
        return {"status": "not_applicable", "frames": []}

    def compress(_path, outdir, **_kwargs):
        media = Path(outdir) / "media" / "compact.mkv"
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"compact")
        return {"path": "media/compact.mkv", "kind": "audio", "duration_seconds": 4.0,
                "size_bytes": 7, "profile": {"name": "fixture"}}

    def runner(stage, source, _workdir, _options, *, input_data=None, **_kwargs):
        part_id = Path(source).parents[2].name
        calls.append((part_id, stage))
        if stage == "asr":
            if composite:
                return {"segments": [{"id": "s1", "start": .5, "end": 1.5, "text": "Acm roadmap"},
                                     {"id": "s2", "start": 4.5, "end": 5.5, "text": "Plain agenda"}],
                        "language": "en", "duration_seconds": 8., "execution": {}}
            text = "Acm roadmap" if not composite or part_id == manifest["parts"][0]["part_id"] else "Plain agenda"
            return {"segments": [{"id": "s", "start": 0.5, "end": 1.5, "text": text, "speaker": None}],
                    "language": "en", "duration_seconds": 4.0, "execution": {}}
        segments = [dict(item) for item in input_data["segments"]]
        return {"segments": segments, "execution": {}}

    media_ops = {"probe_media": probe, "prepare_audio": prepare_audio,
                 "extract_frames": frames, "compress_media": compress}
    return archive, manifest, calls, runner, media_ops


def _enable_glossary(root):
    engine = Terminology(root)
    engine.save_glossary(_glossary(), expected_revision=0, confirmed=True)
    return engine


def _abstain(engine, rid):
    packet = engine.next_batch(rid)
    assert packet["candidates"]
    decisions = [{"candidate_id": item["id"], "reason_code": "uncertain"} for item in packet["candidates"]]
    return engine.submit_batch(rid, packet["batch_id"], decisions,
                               transcript_revision=packet["transcript_revision"],
                               glossary_revision=packet["glossary_revision"], provenance={"reviewer": "test"})


class _Embedder:
    model_name = "integration-test"
    def encode_queries(self, texts): return [[1.0, 0.0] for _ in texts]
    def encode_passages(self, texts): return [[1.0, 0.0] for _ in texts]


def test_pending_terms_are_hidden_with_cached_vectors_and_summary_rejected(tmp_path):
    archive = RecordingArchive(tmp_path / "archive")
    source = tmp_path / "recording.wav"
    source.write_bytes(b"source")
    manifest = archive.import_file(source, title="Private until reviewed")
    rid = manifest["recording_id"]
    archive.write_transcript(rid, [{"id": "s", "start": 1, "end": 2, "text": "Acm roadmap"}])
    archive.write_summary(rid, "Roadmap summary", 1, True)
    catalog = Catalog(archive.root, embedder=_Embedder())
    catalog.search("roadmap", mode="semantic")
    with catalog._connect() as db:
        assert db.execute("SELECT count(*) FROM vectors").fetchone()[0] > 0

    engine = _enable_glossary(archive.root)
    assert engine.prepare(rid)["status"] == "awaiting_terminology"
    with pytest.raises(ValueError, match="terminology"):
        archive.write_summary(rid, "Premature summary", 1, True)
    catalog.rebuild()
    assert catalog.list_recordings()["recordings"] == []
    assert catalog.search("Private until reviewed", mode="text")["results"] == []
    with catalog._connect() as db:
        assert db.execute("SELECT count(*) FROM recordings").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM evidence").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0


def test_pipeline_resumes_terminology_without_rerunning_media_or_models(tmp_path):
    archive, manifest, calls, runner, media_ops = _pipeline_fixture(tmp_path)
    engine = _enable_glossary(archive.root)
    rid = manifest["recording_id"]

    first = prepare_recording(archive.root, rid, {}, stage_runner=runner, media_ops=media_ops)
    assert first["status"] == "awaiting_terminology"
    assert [stage for _, stage in calls] == ["asr", "diarization", "punctuation"]
    revision = archive.get(rid)["transcript_revision"]
    assert Catalog(archive.root).search("Acm", mode="text")["results"] == []

    ready = _abstain(engine, rid)
    assert ready["status"] == "ready"
    resumed = prepare_recording(archive.root, rid, {}, stage_runner=runner, media_ops=media_ops)
    assert resumed["status"] == "awaiting_summary"
    assert resumed["reused_completed_pipeline"] is True
    assert [stage for _, stage in calls] == ["asr", "diarization", "punctuation"]
    assert archive.get(rid)["transcript_revision"] == revision
    with pytest.raises(ValueError, match="coverage"):
        archive.write_summary(rid, "Whole call", revision, False)
    archive.write_summary(rid, "Whole call", revision, True)
    result = Catalog(archive.root).search("Acme", mode="text")
    assert result["results"][0]["text"] == "Acm roadmap"
    assert archive.get(rid)["stages"]["terminology"]["status"] == "ready"


def test_composite_waits_for_each_part_terminology_then_assembles(tmp_path):
    archive, composite, calls, runner, media_ops = _pipeline_fixture(tmp_path, composite=True)
    _enable_glossary(archive.root)
    rid = composite["recording_id"]
    first = prepare_recording(archive.root, rid, {}, stage_runner=runner, media_ops=media_ops)
    assert first["status"] == "awaiting_terminology"
    assert archive.get(rid)["stages"]["transcript"]["status"] == "pending"
    assert not (archive.directory(rid) / "transcript.json").exists() or json.loads(
        (archive.directory(rid) / "transcript.json").read_text(encoding="utf-8"))["segments"] == []
    assert [stage for _, stage in calls] == ["asr", "diarization", "punctuation"]

    nested = archive.part_archive(rid)
    first_part = composite["parts"][0]["part_id"]
    part_engine = Terminology(nested.root)
    _abstain(part_engine, first_part)
    resumed = prepare_recording(archive.root, rid, {}, stage_runner=runner, media_ops=media_ops)
    assert resumed["status"] == "awaiting_summary"
    assert len(calls) == 3
    current = archive.get(rid)
    assert current["stages"]["terminology"]["status"] == "ready"
    assert current["stages"]["terminology"]["transcript_revision"] == current["transcript_revision"]
    assert current["stages"]["transcript"]["status"] == "ready"


def test_alias_search_expands_queries_and_preserves_original_transcript(tmp_path):
    archive = RecordingArchive(tmp_path / "archive")
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    manifest = archive.import_file(source, title="Alias search")
    rid = manifest["recording_id"]
    archive.write_transcript(rid, [{"id": "s", "start": 2, "end": 3, "text": "Acm roadmap"}])
    engine = _enable_glossary(archive.root)
    assert engine.prepare(rid)["status"] == "awaiting_terminology"
    _abstain(engine, rid)
    revision = archive.get(rid)["transcript_revision"]
    archive.write_summary(rid, "Roadmap", revision, True)

    result = Catalog(archive.root).search("Acme", mode="text")
    assert result["results"][0]["text"] == "Acm roadmap"
    assert json.loads((archive.directory(rid) / "transcript.json").read_text(encoding="utf-8"))["segments"][0]["text"] == "Acm roadmap"


def test_confirmed_terminology_survives_resegmentation_and_repeated_transfer(tmp_path):
    archive=RecordingArchive(tmp_path/"archive")
    source=tmp_path/"meeting.wav"
    source.write_bytes(b"audio")
    rid=archive.import_file(source)["recording_id"]
    original={"id":"old","text":"Acm roadmap","start":0,"end":2,
              "words":[{"word_id":"a","text":"Acm"},{"word_id":"b","text":"roadmap"}]}
    archive.write_transcript(rid,[original])
    engine=_enable_glossary(archive.root)
    engine.prepare(rid)
    packet=engine.next_batch(rid)
    c=packet["candidates"][0]
    engine.submit_batch(rid,packet["batch_id"],[{"candidate_id":c["id"],"target_id":c["choices"][0]["id"]}],
                        transcript_revision=packet["transcript_revision"],glossary_revision=packet["glossary_revision"],
                        provenance={"reviewer":"test"})
    path=archive.directory(rid)/"transcript.json"
    assert json.loads(path.read_text())["segments"][0]["text"]=="Acme roadmap"
    def replace(rows):
        archive.write_transcript(rid,rows,execution={"speaker_attribution":{"fingerprint":"new"}})
        return json.loads(path.read_text())
    for text in ("Acm roadmap","Acme roadmap","Acm roadmap"):
        data=replace([{**original,"id":"new","text":text}])
        assert data["segments"][0]["text"]=="Acme roadmap"
        assert len(data["correction_transfer"]["applied"])==1
        assert not data["correction_transfer"]["needs_review"]
    for _ in range(2):
        data=replace([{**original,"start":5,"end":6}])
        assert data["segments"][0]["text"]=="Acm roadmap"
        assert len(data["correction_transfer"]["needs_review"])==1
        assert not data["correction_transfer"]["applied"]
