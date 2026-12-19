import json

import pytest

from video_transcribe import RecordingArchive
from video_transcribe.terminology import Terminology, expand_query


def _archive(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"not decoded by terminology")
    archive = RecordingArchive(tmp_path / "archive")
    manifest = archive.import_file(source)
    archive.write_transcript(manifest["recording_id"], [
        {"id": "s1", "start": 1.25, "end": 3.5, "text": "Vision, vision and VISION.", "speaker": "A",
         "words": [{"start": 1.25, "end": 1.7, "text": "Vision"}], "custom": {"retain": True}},
        {"id": "s2", "start": 4, "end": 5, "text": "uses Acm today", "speaker": "B"},
    ])
    return archive, manifest["recording_id"]


def _glossary():
    return {"schema_version": 1, "revision": 0, "topic": "Approved product terms", "entries": [
        {"id": "vision", "canonical": "вижен", "forms": [
            {"id": "nom", "text": "вижен"}, {"id": "gen", "text": "вижена"}, {"id": "dat", "text": "вижену"}],
         "aliases": [
             {"text": "Vision", "target_form_id": "nom", "mode": "context"},
             {"text": "Vision", "target_form_id": "gen", "mode": "context"},
             {"text": "Vision", "target_form_id": "dat", "mode": "context"}],
         "observed_errors": []},
        {"id": "acme", "canonical": "Acme", "forms": [{"id": "nom", "text": "Acme"}], "aliases": [],
         "observed_errors": [{"text": "Acm", "target_form_id": "nom", "mode": "context"}]},
    ]}


def test_glossary_confirmation_cas_and_context_schema(tmp_path):
    terminology = Terminology(tmp_path / "archive")
    assert terminology.get_glossary() == {"schema_version": 1, "revision": 0, "entries": []}
    with pytest.raises(ValueError, match="confirmation"):
        terminology.save_glossary(_glossary(), expected_revision=0)
    saved = terminology.save_glossary(_glossary(), expected_revision=0, confirmed=True)
    assert saved["revision"] == 1
    with pytest.raises(ValueError, match="stale"):
        terminology.save_glossary(_glossary(), expected_revision=0, confirmed=True)
    invalid = _glossary()
    invalid["entries"][1]["observed_errors"][0]["mode"] = "direct"
    with pytest.raises(ValueError, match="observed_errors mode"):
        terminology.save_glossary(invalid, expected_revision=1, confirmed=True)
    no_topic = {"schema_version": 1, "revision": 0, "entries": []}
    assert Terminology(tmp_path / "other").save_glossary(no_topic, 0, confirmed=True)["revision"] == 1
    invalid_topic = _glossary()
    invalid_topic.pop("topic")
    with pytest.raises(ValueError, match="topic"):
        terminology.save_glossary(invalid_topic, 1, confirmed=True)


def test_context_decisions_are_approved_form_ids_and_preserve_transcript_metadata(tmp_path):
    archive, rid = _archive(tmp_path)
    terminology = Terminology(archive.root)
    terminology.save_glossary(_glossary(), 0, confirmed=True)
    pending = terminology.prepare(rid)
    assert pending["status"] == "awaiting_terminology"
    assert pending["pending_candidates"] == 4  # three form choices at one span, plus the ASR error
    packet = terminology.next_batch(rid)
    assert packet["topic"] == "Approved product terms"
    assert len(packet["candidates"]) == 4
    decisions = []
    for candidate in packet["candidates"]:
        if candidate["source"].casefold() == "vision":
            choice = next(c for c in candidate["choices"] if c["form_id"] == "gen")
            decisions.append({"candidate_id": candidate["id"], "target_id": choice["id"]})
        else:
            decisions.append({"candidate_id": candidate["id"], "reason_code": "uncertain"})
    done = terminology.submit_batch(rid, packet["batch_id"], decisions,
        transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"],
        provenance={"model": "reviewer-v1", "decision_id": "d1"})
    assert done["status"] == "ready"
    assert done["applied_aliases"] == 3
    assert done["abstentions"] == 1
    data = json.loads((archive.directory(rid) / "transcript.json").read_text(encoding="utf-8"))
    assert data["segments"][0]["text"] == "вижена, вижена and вижена."
    assert data["segments"][0]["start"] == 1.25 and data["segments"][0]["end"] == 3.5
    assert data["segments"][0]["words"] == [{"start": 1.25, "end": 1.7, "text": "Vision"}]
    assert data["segments"][0]["terminology_alignment_status"] == "original_words_retained"
    assert data["segments"][0]["custom"] == {"retain": True}
    # A retry after the commit is idempotent and cannot apply text twice.
    retried = terminology.submit_batch(rid, packet["batch_id"], decisions,
        transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"],
        provenance={"model": "reviewer-v1", "decision_id": "d1"})
    assert retried["transcript_revision"] == done["transcript_revision"]


def test_stale_source_tampered_packet_unknown_and_duplicate_decisions_rejected(tmp_path):
    archive, rid = _archive(tmp_path)
    terminology = Terminology(archive.root)
    terminology.save_glossary(_glossary(), 0, confirmed=True)
    terminology.prepare(rid)
    packet = terminology.next_batch(rid)
    candidate = packet["candidates"][0]
    choice = candidate["choices"][0]["id"]
    valid = [{"candidate_id": candidate["id"], "target_id": choice}]
    args = dict(transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"],
                provenance={"reviewer": "test"})
    with pytest.raises(ValueError, match="duplicate"):
        terminology.submit_batch(rid, packet["batch_id"], valid * 2, **args)
    with pytest.raises(ValueError, match="unknown candidate"):
        terminology.submit_batch(rid, packet["batch_id"], [{"candidate_id": "unknown", "target_id": choice}], **args)
    with pytest.raises(ValueError, match="approved form"):
        invalid = [{"candidate_id": c["id"], "target_id": "not-approved" if c["id"] == candidate["id"] else None,
                    **({} if c["id"] == candidate["id"] else {"reason_code": "abstain"})} for c in packet["candidates"]]
        terminology.submit_batch(rid, packet["batch_id"], invalid, **args)
    # Tampering with the source quote in the packet snapshot is detected before choices apply.
    run_dir = archive.directory(rid) / "terminology" / terminology.status(rid)["run_id"]
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["candidates"][0]["source"] = "changed"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot was changed"):
        terminology.submit_batch(rid, packet["batch_id"], valid, **args)


def test_stale_transcript_revision_and_midrun_tampering_rejected(tmp_path):
    archive, rid = _archive(tmp_path)
    terminology = Terminology(archive.root)
    terminology.save_glossary(_glossary(), 0, confirmed=True)
    terminology.prepare(rid)
    packet = terminology.next_batch(rid)
    candidate = packet["candidates"][0]
    archive.write_transcript(rid, [{"id": "new", "start": 0, "end": 1, "text": "new"}])
    with pytest.raises(ValueError, match="stale"):
        terminology.submit_batch(rid, packet["batch_id"], [{"candidate_id": candidate["id"], "reason_code": "abstain"}],
            transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"], provenance={})


def test_no_candidates_is_ready_and_alias_search_expands_both_directions(tmp_path):
    archive, rid = _archive(tmp_path)
    terminology = Terminology(archive.root)
    terminology.save_glossary(_glossary(), 0, confirmed=True)
    status = terminology.prepare(rid)
    assert status["status"] == "awaiting_terminology"
    assert expand_query(archive.root, "Vision strategy") == ["Vision strategy", "вижен", "вижена", "вижену", "Vision"]
    expanded = expand_query(archive.root, "ищем Acme")
    assert "Acme" in expanded and "Acm" in expanded and "Vision" not in expanded
    other_source = tmp_path / "empty.wav"
    other_source.write_bytes(b"empty")
    other = archive.import_file(other_source)
    archive.write_transcript(other["recording_id"], [{"id": "x", "start": 0, "end": 1, "text": "No related terms."}])
    empty = terminology.prepare(other["recording_id"])
    assert empty["status"] == "ready" and empty["pending_candidates"] == 0


def test_pending_resume_and_write_ahead_crash_recovery(tmp_path):
    archive, rid = _archive(tmp_path)
    terminology = Terminology(archive.root)
    terminology.save_glossary(_glossary(), 0, confirmed=True)
    first = terminology.prepare(rid)
    packet = terminology.next_batch(rid)
    resumed = terminology.prepare(rid)
    packet_again = terminology.next_batch(rid)
    assert resumed["run_id"] == first["run_id"] and packet_again["batch_id"] == packet["batch_id"]
    decisions = [{"candidate_id": c["id"], "reason_code": "uncertain"} for c in packet["candidates"]]
    original_mark = terminology._mark_stage

    def fail_after_transcript_commit(recording_id, status, transcript_revision, glossary_revision, run_id):
        if status == "ready":
            raise RuntimeError("simulated process stop after transcript CAS")
        return original_mark(recording_id, status, transcript_revision, glossary_revision, run_id)

    terminology._mark_stage = fail_after_transcript_commit
    with pytest.raises(RuntimeError, match="simulated"):
        terminology.submit_batch(rid, packet["batch_id"], decisions,
            transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"], provenance={})
    revision_after_write = archive.get(rid)["transcript_revision"]
    terminology._mark_stage = original_mark
    recovered = terminology.prepare(rid)
    assert recovered["status"] == "ready"
    assert recovered["transcript_revision"] == revision_after_write
    assert terminology.prepare(rid)["transcript_revision"] == revision_after_write


def test_overlap_forces_context_and_abstention_avoids_ambiguous_edits(tmp_path):
    source = tmp_path / "one.wav"
    source.write_bytes(b"one")
    archive = RecordingArchive(tmp_path / "archive")
    manifest = archive.import_file(source)
    rid = manifest["recording_id"]
    archive.write_transcript(rid, [{"id": "s", "start": 0, "end": 1, "text": "New York"}])
    glossary = {"schema_version": 1, "revision": 0, "topic": "places", "entries": [
        {"id": "new", "canonical": "New England", "forms": [{"id": "f", "text": "New England"}],
         "aliases": [{"text": "New", "target_form_id": "f", "mode": "direct"}], "observed_errors": []},
        {"id": "place", "canonical": "New Place", "forms": [{"id": "f", "text": "New Place"}],
         "aliases": [{"text": "New York", "target_form_id": "f", "mode": "direct"}], "observed_errors": []},
    ]}
    terminology = Terminology(archive.root)
    terminology.save_glossary(glossary, 0, confirmed=True)
    pending = terminology.prepare(rid)
    assert pending["status"] == "awaiting_terminology"
    packet = terminology.next_batch(rid)
    assert len(packet["candidates"]) == 2 and all(c["mode"] == "context" for c in packet["candidates"])
    decisions = [{"candidate_id": c["id"], "reason_code": "overlap_uncertain"} for c in packet["candidates"]]
    ready = terminology.submit_batch(rid, packet["batch_id"], decisions,
        transcript_revision=packet["transcript_revision"], glossary_revision=packet["glossary_revision"], provenance={})
    assert ready["status"] == "ready"
    assert json.loads((archive.directory(rid) / "transcript.json").read_text())["segments"][0]["text"] == "New York"
