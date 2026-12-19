import json

from video_transcribe import RecordingArchive


def test_assemble_meeting_scoped_words_preserves_ids_and_projects_timeline(tmp_path):
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for path in paths:
        path.write_bytes(path.name.encode())
    archive = RecordingArchive(tmp_path / "archive")
    composite = archive.import_files(paths)
    parts = archive.part_archive(composite["recording_id"])
    for index, ref in enumerate(composite["parts"]):
        pid = ref["part_id"]
        parts.set_metadata(pid, {"duration_seconds": 10})
        parts.write_transcript(
            pid,
            [
                {
                    "id": f"turn-{index}",
                    "start": 9.5,
                    "end": 10,
                    "global_start": index * 10 + 9.5,
                    "global_end": index * 10 + (10.2 if index == 0 else 10),
                    "text": "word",
                    "speaker": "speaker_1",
                    "speaker_scope": "meeting",
                    "relations": [{"type": "overlap"}],
                    "words": [
                        {
                            "word_id": "w-1",
                            "text": "word",
                            "start": 9.75,
                            "end": 10,
                            "global_start": index * 10 + 9.75,
                            "global_end": index * 10 + (10.2 if index == 0 else 10),
                            "media_spans": [
                                {"part_id": pid, "local_start": 9.75, "local_end": 10}
                            ],
                        }
                    ],
                }
            ],
        )
        current = parts.get(pid)
        stages = dict(current["stages"])
        stages.update(
            {
                "media": {"status": "ready"},
                "compression": {"status": "ready"},
                "pipeline": {"status": "awaiting_summary"},
            }
        )
        parts.update(pid, stages=stages)
    execution = {"speaker_attribution": {"policy_version": "test"}}
    archive.assemble_parts(composite["recording_id"], execution=execution)
    doc = json.loads(
        (archive.directory(composite["recording_id"]) / "transcript.json").read_text()
    )
    scoped = [s for s in doc["segments"] if s["speaker_scope"] == "meeting"]
    assert [s["id"] for s in scoped] == ["turn-0", "turn-1"]
    assert scoped[0]["speaker"] == scoped[1]["speaker"] == "speaker_1"
    assert scoped[1]["global_start"] == 19.5
    assert scoped[1]["words"][0]["global_start"] == 19.75
    assert scoped[1]["words"][0]["local_start"] == 9.75
    assert scoped[0]["relations"] == [{"type": "overlap"}]
    assert doc["execution"] == execution
    assert scoped[0]["global_end"] == 10.2
    assert scoped[0]["words"][0]["global_end"] == 10.2
    changed = {"speaker_attribution": {"policy_version": "test-v2"}}
    archive.assemble_parts(composite["recording_id"], execution=changed)
    reread = json.loads(
        (archive.directory(composite["recording_id"]) / "transcript.json").read_text()
    )
    assert reread["execution"] == changed


def test_confirmed_terminology_edit_transfers_once_and_ambiguous_match_needs_review(
    tmp_path,
):
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    rid = archive.import_file(source)["recording_id"]
    folder = archive.directory(rid)
    run = folder / "terminology" / "run-a"
    run.mkdir(parents=True)
    edit = {
        "candidate_id": "edit-a",
        "segment_id": "old",
        "source": "teh",
        "replacement": "the",
        "provenance": {
            "transfer_anchor": {
                "segment_text": "we saw teh cat",
                "left_context": "we saw ",
                "right_context": " cat",
                "start": 1,
                "end": 3,
                "word_ids": ["w1"],
            }
        },
    }
    (run / "provenance.json").write_text(
        json.dumps({"edits": [edit]}), encoding="utf-8"
    )
    segments = [{"id": "new-1", "start": 1, "end": 3, "text": "we saw teh cat"}]
    execution = {"speaker_attribution": {"policy_version": "test"}}
    archive.write_transcript(rid, segments, execution=execution)
    first = json.loads((folder / "transcript.json").read_text())
    assert first["segments"][0]["text"] == "we saw the cat"
    archive.write_transcript(rid, segments, execution=execution)
    second = json.loads((folder / "transcript.json").read_text())
    assert second["segments"][0]["text"] == "we saw the cat"
    assert len(second["correction_transfer"]["applied"]) == 1
    ambiguous = [
        {"id": "a", "start": 1, "end": 3, "text": "we saw teh cat"},
        {"id": "b", "start": 1, "end": 3, "text": "we saw teh cat"},
    ]
    archive.write_transcript(rid, ambiguous, execution=execution)
    third = json.loads((folder / "transcript.json").read_text())
    assert all("teh" in segment["text"] for segment in third["segments"])
    assert third["correction_transfer"]["needs_review"]
