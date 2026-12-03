import json

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.jobs import JobManager
from video_transcribe.mcp import create_server


def test_composite_mcp_schema_import_exclusivity_and_read_delete_guards(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    root = tmp_path / "archive"
    server = create_server(root)
    tools = server._tool_manager._tools
    assert {"inspect_media_files", "prepare_media_files", "read_prepared_transcript",
            "delete_recording", "prepare_recording"}.issubset(tools)
    assert tools["inspect_media_files"].annotations.readOnlyHint is True
    assert "paths" in tools["prepare_recording"].parameters["properties"]
    assert "preparation_id" in tools["read_prepared_transcript"].parameters["properties"]
    assert tools["delete_recording"].annotations.destructiveHint is True

    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    first.write_bytes(b"first"); second.write_bytes(b"second")
    with pytest.raises(ValueError, match="exactly one"):
        tools["prepare_recording"].fn(path=str(first), recording_id="existing")

    submitted = []

    def fake_submit(self, recording_id, options=None, start_worker=True):
        submitted.append((recording_id, options))
        return {"job_id": "fixture-job", "recording_id": recording_id, "state": "queued"}

    monkeypatch.setattr(JobManager, "submit", fake_submit)
    response = json.loads(tools["prepare_recording"].fn(paths=[str(first), str(second)]))
    assert response["manifest"]["schema_version"] == 2
    assert len(response["manifest"]["parts"]) == 2
    assert response["job"]["job_id"] == "fixture-job"
    assert len(submitted) == 1
    with pytest.raises(ValueError, match="confirmed=true"):
        tools["delete_recording"].fn(recording_id=response["recording_id"], confirmed=False)
    with pytest.raises(ValueError, match="Invalid preparation_id"):
        tools["read_prepared_transcript"].fn(preparation_id="../../etc/passwd")


def test_inspect_media_files_mcp_tool_does_not_import_sources(tmp_path):
    pytest.importorskip("mcp")
    root = tmp_path / "archive"
    source = tmp_path / "source.wav"; source.write_bytes(b"source")
    server = create_server(root)
    tool = server._tool_manager._tools["inspect_media_files"]
    before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    result = json.loads(tool.fn(paths=[str(source)]))
    assert result["files"][0]["filename"] == source.name
    after = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    assert after == before
    assert not list((root / "meetings").glob("*/manifest.json"))
