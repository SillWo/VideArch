import json

import pytest

from video_transcribe import RecordingArchive
from video_transcribe.inspection import inspect_media_files


def test_inspection_preserves_input_order_and_classifies_adjacency_boundaries(tmp_path):
    paths = [tmp_path / f"p{i}.wav" for i in range(6)]
    for i, path in enumerate(paths): path.write_bytes(f"file-{i}".encode())
    starts = ["2024-12-31T23:59:50+00:00", "2025-01-01T00:00:00Z", "2025-01-01T00:00:20Z",
              "2025-01-01T00:00:40Z", "2025-01-01T00:00:40Z", None]
    def probe(path):
        idx = paths.index(path)
        result = {"kind": "audio", "duration_seconds": 10}
        if starts[idx]: result["date_candidates"] = [{"value": starts[idx], "provenance": "ffprobe"}]
        return result
    result = inspect_media_files(tmp_path / "not-created", paths, probe=probe)
    assert [item["filename"] for item in result["files"]] == [p.name for p in paths]
    assert [item["reason"] for item in result["adjacency"]] == ["adjacent", "adjacent", "adjacent", "overlap", "unknown_time"]
    assert result["adjacency"][0]["gap_seconds"] == 0
    assert result["adjacency"][1]["gap_seconds"] == 10
    assert result["adjacency"][2]["gap_seconds"] == 10
    assert result["adjacency"][3]["gap_seconds"] == -10
    assert not (tmp_path / "not-created").exists()


def test_inspection_gap_sixty_unknown_duration_and_timezone_required(tmp_path):
    paths = [tmp_path / f"g{i}.wav" for i in range(5)]
    for i, path in enumerate(paths): path.write_bytes(bytes([i]))
    infos = [
        {"duration_seconds": 10, "date_candidates": [{"value": "2025-01-01T00:00:00+00:00", "provenance": "ffprobe"}]},
        {"duration_seconds": None, "date_candidates": [{"value": "2025-01-01T00:01:10Z", "provenance": "ffprobe"}]},
        {"duration_seconds": None, "date_candidates": [{"value": "2025-01-01T00:01:20Z", "provenance": "ffprobe"}]},
        {"duration_seconds": 0, "date_candidates": [{"value": "2025-01-01T00:01:30", "provenance": "ffprobe"}]},
        {"duration_seconds": 0, "date_candidates": [{"value": "2025-01-01T00:01:40Z", "provenance": "filesystem_birthtime"}]},
    ]
    result = inspect_media_files(tmp_path, paths, probe=lambda p: infos[paths.index(p)])
    assert result["adjacency"][0]["gap_seconds"] == 60 and result["adjacency"][0]["eligible"]
    assert result["adjacency"][1]["reason"] == "unknown_duration"
    assert result["files"][3]["recording_time"]["status"] == "unknown"
    assert result["files"][4]["recording_time"]["status"] == "unknown"
    assert result["adjacency"][2]["reason"] == "unknown_time"
    assert result["adjacency"][3]["reason"] == "unknown_time"


def test_inspection_marks_gap_over_sixty_seconds_ineligible(tmp_path):
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for path in paths: path.write_bytes(b"audio")
    values = [{"duration_seconds": 10, "date_candidates": [{"value": "2025-01-01T00:00:00Z", "provenance": "ffprobe"}]},
              {"duration_seconds": 10, "date_candidates": [{"value": "2025-01-01T00:02:00Z", "provenance": "ffprobe"}]}]
    result = inspect_media_files(tmp_path, paths, probe=lambda p: values[paths.index(p)])
    assert result["adjacency"] == [{"from_index": 0, "to_index": 1, "gap_seconds": 110.0,
                                    "eligible": False, "reason": "gap"}]


def test_inspection_marks_conflicting_embedded_times_and_reports_archive_matches(tmp_path):
    archive = RecordingArchive(tmp_path / "archive")
    first, second = tmp_path / "one.wav", tmp_path / "two.wav"
    first.write_bytes(b"first"); second.write_bytes(b"second")
    composite = archive.import_files([first, second])
    renamed = tmp_path / "renamed.wav"; renamed.write_bytes(first.read_bytes())
    probe = lambda _: {"duration_seconds": 1, "date_candidates": [
        {"value": "2024-01-01T00:00:00Z", "provenance": "ffprobe"},
        {"value": "2024-01-02T00:00:00Z", "provenance": "ffprobe"},
        {"value": "2024-01-03T00:00:00Z", "provenance": "filesystem_birthtime"}]}
    result = inspect_media_files(archive.root, [renamed], probe=probe)
    info = result["files"][0]
    assert info["recording_time"]["status"] == "ambiguous"
    assert info["matches"] == [{"recording_id": composite["recording_id"], "title": composite["title"],
                                "part_id": composite["parts"][0]["part_id"], "schema_version": 2}]


def test_inspection_does_not_ignore_timezone_less_candidate_beside_aware_candidate(tmp_path):
    source = tmp_path / "mixed.wav"; source.write_bytes(b"media")
    candidates = [{"value": "2025-01-01T10:00:00Z", "provenance": "ffprobe"},
                  {"value": "2025-01-01T10:00:00", "raw_value": "2025-01-01T10:00:00", "timezone_known": False, "provenance": "ffprobe"}]
    info = inspect_media_files(tmp_path, [source], probe=lambda _: {"date_candidates": candidates})["files"][0]["recording_time"]
    assert info["status"] == "ambiguous" and info["value"] is None
    assert info["candidates"] == candidates


def test_inspection_rejects_symlink_and_probe_retains_raw_timezone_evidence(tmp_path):
    source = tmp_path / "source.wav"; source.write_bytes(b"x")
    alias = tmp_path / "alias.wav"
    try: alias.symlink_to(source)
    except OSError: pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="Symlink"):
        inspect_media_files(tmp_path, [alias], probe=lambda _: {})
    # The probe itself is injected by the existing media test doubles in unit tests;
    # this direct parser assertion proves offset-less times stay visibly naive.
    from video_transcribe.media import _parse_timestamp
    assert _parse_timestamp("2024-01-01T12:00:00") == "2024-01-01T12:00:00"
    assert _parse_timestamp("2024-01-01T12:00:00Z").endswith("+00:00")

