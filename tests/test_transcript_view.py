import json

from video_transcribe.archive import RecordingArchive
from video_transcribe.cli import _parser, _read_transcript
from video_transcribe import mcp


def test_compact_projection_paginates_and_checks_revision(tmp_path):
    archive = RecordingArchive(tmp_path)
    source = tmp_path / "a.wav"
    source.write_bytes(b"audio")
    manifest = archive.import_file(source)
    rid = manifest["recording_id"]
    archive.write_transcript(
        rid,
        [
            {
                "id": "turn-1",
                "start": 1,
                "end": 2,
                "text": "hello",
                "speaker_scope": "meeting",
                "words": [{"word_id": "w1", "text": "hello", "start": 1.1, "end": 1.5}],
            },
            {
                "id": "turn-2",
                "start": 3,
                "end": 4,
                "text": "world",
                "speaker_scope": "meeting",
                "words": [{"word_id": "w2", "text": "world", "start": 3.1, "end": 3.5}],
            },
        ],
    )
    result = _read_transcript(
        archive, rid, view="compact", limit=1, offset=1, expected_revision=1
    )
    assert result["segments"][0]["id"] == "turn-2"
    assert result["segments"][0]["word_times_ms"] == [[3100, 3500]]
    assert result["segments"][0]["speaker_scope"] == "meeting"
    assert result["next_offset"] is None and result["complete"] is True
    try:
        _read_transcript(archive, rid, view="compact", expected_revision=0)
    except ValueError as exc:
        assert "revision mismatch" in str(exc)
    else:
        raise AssertionError("stale revision accepted")


def test_cli_parser_and_mcp_signature_expose_view_parameters(tmp_path):
    args = _parser().parse_args(
        [
            "read-transcript",
            "recording",
            "--view",
            "detailed",
            "--evidence-id",
            "turn-1",
            "--context",
            "2",
            "--expected-revision",
            "4",
        ]
    )
    assert (args.view, args.evidence_id, args.context, args.expected_revision) == (
        "detailed",
        "turn-1",
        2,
        4,
    )
    import pytest
    pytest.importorskip("mcp")
    server = mcp.create_server(tmp_path/"archive")
    for name in ("read_transcript","read_prepared_transcript"):
        schema=server._tool_manager._tools[name].parameters["properties"]
        assert schema["view"]["default"]=="legacy"
        assert {"expected_revision","evidence_id","context"}.issubset(schema)


def test_context_links_are_bidirectional_and_tied_to_revision(tmp_path):
    archive = RecordingArchive(tmp_path / "archive")
    source = tmp_path / "a.wav"
    source.write_bytes(b"audio")
    rid = archive.import_file(source)["recording_id"]
    rows = [
        {"id": "a", "text": "old", "start": 1, "end": 2},
        {
            "id": "b",
            "text": "new",
            "part_id": "p",
            "start": 12,
            "end": 13,
            "local_start": 2,
            "global_start": 12,
            "words": [{"word_id": "w", "text": "new", "start": 2.1, "end": 2.5}],
        },
        {
            "id": "c",
            "text": "again",
            "start": 14,
            "end": 15,
            "relations": [{"target_id": "b", "type": "possible_continuation"}],
        },
    ]
    archive.write_transcript(
        rid, rows, execution={"speaker_attribution": {"fingerprint": "matched"}}
    )
    checkpoint = (
        archive.directory(rid) / "work" / "checkpoints" / "speaker_attribution.json"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(
        json.dumps(
            {
                "fingerprint": "matched",
                "result": {"decisions": [{"word_id": "w", "reason": "ambiguous"}]},
            }
        )
    )
    view = _read_transcript(archive, rid, view="detailed", evidence_id="b", context=1)
    assert [s["context_role"] for s in view["segments"]] == [
        "hit",
        "neighbor",
        "related",
    ]
    hit = view["segments"][0]
    assert hit["word_times_ms"] == [[12100, 12500]]
    assert hit["words"][0]["decision"]["reason"] == "ambiguous"
    assert _read_transcript(archive, rid, view="compact", end=7)["total"] == 1
    archive.write_transcript(rid, rows, execution=None)
    assert not _read_transcript(archive, rid, view="detailed")["decisions_available"]
