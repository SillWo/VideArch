from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.catalog import Catalog
from video_transcribe.cli import _frames, _read_transcript
from video_transcribe.inspection import inspect_media_files
from video_transcribe.media import probe_media
from video_transcribe.pipeline import prepare_recording


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="FFmpeg and ffprobe are required")


def _run(*args: str) -> None:
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert result.returncode == 0, result.stderr


def _make_audio(path: Path, *, frequency: int, duration: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"sine=frequency={frequency}:sample_rate=44100:duration={duration}",
         "-ac", "2", "-c:a", "pcm_s16le", str(path))


def _make_video(path: Path, *, duration: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"color=c=red:s=96x64:r=12:d={duration}",
         "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=44100:duration={duration}",
         "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "64k", str(path))


def _fake_gpu_stages(paths):
    seen_devices: list[str] = []
    counts = {"asr": 0, "diarization": 0, "punctuation": 0}
    offsets=[]
    cursor=0.0
    for path in paths:
        duration=probe_media(path)["duration_seconds"]
        offsets.append((cursor,duration)); cursor+=duration

    def run(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        seen_devices.append(options["device"])
        if stage == "asr":
            counts[stage]+=1
            segments = [{"id": f"word-{i}", "start": offset+0.1, "end": offset+0.35,
                         "text": f"integrationneedlepart{i}", "speaker": None,
                         "words":[{"text":f"integrationneedlepart{i}","start":offset+0.1,"end":offset+0.35}]}
                        for i,(offset,_) in enumerate(offsets,1)]
            return {"segments": segments, "language": "en", "duration_seconds": 1,
                    "execution": {"device": options["device"], "fixture": True}}
        if stage == "diarization":
            counts[stage]+=1
            return {"intervals":[{"start":0.0,"end":cursor,"speaker":"speaker_1"}],
                    "execution":{"device":options["device"],"fixture":True}}
        if stage == "punctuation":
            counts[stage]+=1
            return {"segments":[{**segment,"text":segment["text"]+"!"} for segment in input_data["segments"]],
                    "execution":{"device":options["device"],"fixture":True}}
        raise AssertionError(f"Unexpected stage: {stage}")

    return run, seen_devices, counts


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("part_count", [2, 3])
def test_composite_real_media_pipeline_and_evidence_provenance(tmp_path: Path, part_count: int) -> None:
    first = tmp_path / "first" / "same.wav"
    video = tmp_path / "middle" / "scene.mp4"
    third = tmp_path / "third" / "same.wav"
    _make_audio(first, frequency=440, duration=1.3)
    _make_video(video, duration=1.7)
    _make_audio(third, frequency=880, duration=0.8)
    paths = [first, video, third][:part_count]
    source_hashes = [_hash(path) for path in paths]

    archive = RecordingArchive(tmp_path / "archive")
    imported = archive.import_files(paths)
    (archive.root / "settings.json").write_text(
        json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    recording_id = imported["recording_id"]
    assert imported["schema_version"] == 2
    assert len(imported["parts"]) == part_count
    assert [Path(item["source"]["filename"]).name for item in imported["parts"]] == [path.name for path in paths]
    assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == 1

    stage_runner, seen_devices, stage_counts = _fake_gpu_stages(paths)
    prepared = prepare_recording(archive.root, recording_id, {}, stage_runner=stage_runner)
    assert prepared["status"] == "awaiting_summary"
    assert set(seen_devices) == {"gpu"}
    assert stage_counts == {"asr": 1, "diarization": 1, "punctuation": 1}

    composite = archive.get(recording_id)
    part_archive = archive.part_archive(recording_id)
    source_durations = [probe_media(path)["duration_seconds"] for path in paths]
    expected_offset = 0.0
    for index, (ref, duration) in enumerate(zip(composite["parts"], source_durations), start=1):
        assert ref["duration_seconds"] == pytest.approx(duration, abs=0.03)
        assert ref["offset_seconds"] == pytest.approx(expected_offset, abs=0.03)
        part = part_archive.get(ref["part_id"])
        part_folder = part_archive.directory(ref["part_id"])
        assert part["stages"]["transcript"]["status"] == "ready"
        assert part["stages"]["pipeline"]["status"] == "awaiting_summary"
        retained = json.loads((part_folder / "transcript.json").read_text(encoding="utf-8"))
        assert len(retained["segments"]) == 1
        assert retained["segments"][0]["text"] == f"integrationneedlepart{index}!"
        assert retained["segments"][0]["speaker_scope"] == "meeting"
        assert retained["segments"][0]["speaker"] == "speaker_1"
        assert list((part_folder / "media").iterdir())
        if paths[index - 1] == video:
            assert (part_folder / "frames.json").is_file()
            assert json.loads((part_folder / "frames.json").read_text(encoding="utf-8"))["frames"]
        else:
            assert not (part_folder / "frames.json").exists()
        expected_offset += duration

    assert len(list((archive.root / "meetings").glob("*/manifest.json"))) == 1
    assert all(_hash(path) == digest for path, digest in zip(paths, source_hashes))

    transcript = json.loads((archive.directory(recording_id) / "transcript.json").read_text(encoding="utf-8"))
    segments = transcript["segments"]
    assert len(segments) == part_count
    for index, segment in enumerate(segments):
        assert segment["local_start"] == pytest.approx(0.1)
        assert segment["global_start"] == pytest.approx(composite["parts"][index]["offset_seconds"] + 0.1, abs=0.03)
        assert segment["start"] == pytest.approx(segment["global_start"])
        assert segment["speaker_scope"] == "meeting"
        assert segment["speaker"] == "speaker_1"
        assert segment["id"] == f"turn-{index + 1}"

    second_segment = segments[1]
    page = _read_transcript(archive, recording_id, start=second_segment["start"], end=second_segment["end"], limit=20)
    assert [item["part_id"] for item in page["segments"]] == [second_segment["part_id"]]
    assert page["complete"] is True

    video_ref = next(ref for ref in composite["parts"] if ref["media"]["kind"] == "video")
    video_frames = [frame for frame in json.loads(
        (archive.directory(recording_id) / "frames.json").read_text(encoding="utf-8"))["frames"]
        if frame["part_id"] == video_ref["part_id"]]
    assert video_frames
    frame = video_frames[0]
    returned_frames = _frames(archive, recording_id, start=frame["start"], end=frame["end"] + 0.01, limit=8)
    frame_evidence = next(item for item in returned_frames["images"]
                          if item["metadata"]["part_id"] == video_ref["part_id"])
    from PIL import Image
    from io import BytesIO
    image = Image.open(BytesIO(frame_evidence["jpeg"]))
    assert image.format == "JPEG"
    assert frame_evidence["metadata"]["media_uri"] == video_frames[0]["media_uri"]

    before_summary = Catalog(archive.root).search("integrationneedlepart2", mode="text")
    assert not any(hit["recording_id"] == recording_id for hit in before_summary["results"])
    archive.write_summary(recording_id, "All prepared parts are covered.", composite["transcript_revision"], True)
    results = Catalog(archive.root).search("integrationneedlepart2", mode="text")["results"]
    hit = next(item for item in results if item["recording_id"] == recording_id)
    assert hit["part_id"] == second_segment["part_id"]
    assert hit["local_start"] == pytest.approx(second_segment["local_start"])
    assert hit["global_start"] == pytest.approx(second_segment["global_start"])
    assert hit["scope"] == "part"

    uri_path = Path(url2pathname(urlparse(hit["media_uri"]).path)).resolve()
    expected_media = (archive.directory(recording_id) / video_ref["directory"] / video_ref["media"]["path"]).resolve()
    assert uri_path == expected_media
    assert uri_path.is_file()
    assert uri_path.is_relative_to(archive.directory(recording_id).resolve())
    assert len(hit["parts"]) == part_count

    before_reimport = archive.get(recording_id)
    revision = before_reimport["revision"]
    transcript_revision = before_reimport["transcript_revision"]
    reimported = archive.import_files(paths)
    assert reimported["recording_id"] == recording_id
    assert reimported["revision"] == revision
    assert reimported["transcript_revision"] == transcript_revision
    assert all(_hash(path) == digest for path, digest in zip(paths, source_hashes))


def test_inspection_uses_timezone_aware_embedded_dates_and_reports_unknown_gap(tmp_path: Path) -> None:
    aware = tmp_path / "aware.mkv"
    naive = tmp_path / "naive.mkv"
    for path, tag in ((aware, "2025-03-04T05:06:07Z"), (naive, "2025-03-04T05:06:08")):
        _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
             "sine=frequency=440:sample_rate=44100:duration=0.4", "-c:a", "libopus",
             "-metadata", f"DATE={tag}", "-f", "matroska", str(path))

    aware_probe = probe_media(aware)
    naive_probe = probe_media(naive)
    aware_candidate = next(item for item in aware_probe["date_candidates"] if item["field"].lower() == "date")
    naive_candidate = next(item for item in naive_probe["date_candidates"] if item["field"].lower() == "date")
    assert aware_candidate["raw_value"] == "2025-03-04T05:06:07Z"
    assert aware_candidate["timezone_known"] is True
    assert naive_candidate["raw_value"] == "2025-03-04T05:06:08"
    assert naive_candidate["timezone_known"] is False

    archive_root = tmp_path / "not-created-by-inspection"
    inspected = inspect_media_files(archive_root, [aware, naive])
    assert inspected["files"][0]["recording_time"]["status"] == "known"
    assert inspected["files"][1]["recording_time"]["status"] == "unknown"
    assert inspected["adjacency"] == [{"from_index": 0, "to_index": 1, "gap_seconds": None,
                                        "eligible": False, "reason": "unknown_time"}]
    assert not archive_root.exists()
