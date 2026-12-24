import io
import json
import hashlib
import time
import zipfile

import pytest

from video_transcribe import update_feed as feed


def test_version_numeric_and_strict():
    assert feed._status("1.9.9", "1.10.0") == "update_available"
    for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc1"):
        with pytest.raises(ValueError):
            feed._version(bad)


def test_cache_ttl_and_recompute(monkeypatch, tmp_path):
    monkeypatch.setattr(feed, "_current", lambda: "1.0.0")
    monkeypatch.setattr(feed, "_cache_path", lambda: tmp_path / "updates/latest.json")
    now = time.time()
    feed._atomic(feed._cache_path(), {"status": "update_available", "latest_version": "1.2.0",
                "release_url": "https://github.com/SillWo/VideArch/releases/tag/v1.2.0", "release_notes": "notes",
                "checked_at": "x", "checked_epoch": now})
    monkeypatch.setattr(feed, "_request", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert feed.check_update()["status"] == "update_available"
    monkeypatch.setattr(feed, "_current", lambda: "2.0.0")
    assert feed.check_update()["status"] == "up_to_date"
    assert feed.cached_notice() is None
    feed._atomic(feed._cache_path(), {"status": "up_to_date", "latest_version": "1.2.0", "checked_epoch": now - 90000})
    assert feed.check_update()["status"] == "unavailable"  # expired cache; mocked network fails


def test_failure_cached_with_bounded_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(feed, "_current", lambda: "1.0.0")
    monkeypatch.setattr(feed, "_cache_path", lambda: tmp_path / "updates/latest.json")
    monkeypatch.setattr(feed, "_request", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert feed.check_update()["status"] == "unavailable"
    monkeypatch.setattr(feed, "_request", lambda *a: pytest.fail("failure retry window should apply"))
    assert feed.check_update()["status"] == "unavailable"


def test_stable_and_preview_release_checks_and_force(monkeypatch, tmp_path):
    monkeypatch.setattr(feed, "_current", lambda: "1.0.0")
    monkeypatch.setattr(feed, "_cache_path", lambda: tmp_path / "latest.json")
    responses = [json.dumps({"tag_name": "v1.2.0", "body": "<unsafe>\x00notes"}).encode(),
                 json.dumps({"tag_name": "v1.3.0", "prerelease": True}).encode()]
    calls = []
    def request(url, limit):
        calls.append(url)
        return responses.pop(0)
    monkeypatch.setattr(feed, "_request", request)
    result = feed.check_update()
    assert result["status"] == "update_available"
    assert "\x00" not in result["release_notes"]
    assert feed.check_update()["latest_version"] == "1.2.0"
    assert len(calls) == 1
    assert feed.check_update(force=True)["status"] == "unavailable"
    assert len(calls) == 2


def _wheel(version="1.0.0", name="video-transcribe-agent"):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(f"video_transcribe_agent-1.0.0.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n")
    return data.getvalue()


def _marketplace(version="1.0.0", wheel=None, plugin_name="videarch", path="./.agents/plugins/videarch"):
    wheel = wheel or _wheel(version)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("INSTALL.md", "Install")
        archive.writestr(".agents/plugins/marketplace.json", json.dumps({"name": "videarch", "plugins": [
            {"name": "videarch", "source": {"source": "local", "path": path}}]}))
        archive.writestr(".agents/plugins/videarch/plugin.json", json.dumps({"name": plugin_name, "version": version}))
        archive.writestr(".agents/plugins/videarch/mcp.json", "{}")
        archive.writestr(".agents/plugins/videarch/server.py", "")
        archive.writestr(f".agents/plugins/videarch/artifacts/video_transcribe_agent-{version}-py3-none-any.whl", wheel)
    return data.getvalue()


def _stage_mock(monkeypatch, market, version="1.0.0", wheel=None, sums_wheel=None):
    wheel_name = f"video_transcribe_agent-{version}-py3-none-any.whl"
    market_name = f"videarch-marketplace-{version}.zip"
    wheel = wheel or _wheel(version)
    sums_wheel = sums_wheel if sums_wheel is not None else wheel
    sums = f"{hashlib.sha256(market).hexdigest()}  {market_name}\n{hashlib.sha256(sums_wheel).hexdigest()}  {wheel_name}\n".encode()
    def request(url, limit):
        if url.endswith("SHA256SUMS"): return sums
        if url.endswith(market_name): return market
        raise AssertionError(f"Unexpected download URL {url}")
    monkeypatch.setattr(feed, "_request", request)


def test_prepare_release_stages_verified_marketplace(monkeypatch, tmp_path):
    market = _marketplace()
    _stage_mock(monkeypatch, market)
    destination = tmp_path / "stage"
    destination.mkdir()
    feed.prepare_release("1.0.0", destination)
    assert (destination / ".agents/plugins/videarch/plugin.json").is_file()
    assert (destination / "INSTALL.md").read_text() == "Install"


@pytest.mark.parametrize("market_kwargs", [
    {"plugin_name": "other"},
    {"path": "https://example.com/plugin"},
])
def test_prepare_release_rejects_wrong_identity(monkeypatch, tmp_path, market_kwargs):
    _stage_mock(monkeypatch, _marketplace(**market_kwargs))
    destination = tmp_path / "stage"
    destination.mkdir()
    with pytest.raises(ValueError):
        feed.prepare_release("1.0.0", destination)


def test_prepare_release_rejects_corrupt_zip_and_wheel_hash(monkeypatch, tmp_path):
    for market, sums_wheel in ((_marketplace()[:-10], None), (_marketplace(wheel=_wheel()), b"wrong wheel")):
        _stage_mock(monkeypatch, market, sums_wheel=sums_wheel)
        destination = tmp_path / f"stage{len(list(tmp_path.iterdir()))}"
        destination.mkdir()
        with pytest.raises((ValueError, zipfile.BadZipFile)):
            feed.prepare_release("1.0.0", destination)


def test_prepare_release_rejects_unsafe_paths_and_versions(monkeypatch, tmp_path):
    for name in ("../escape", "a//b", "a/./b", "CON.txt", "bad. "):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr(name, "x")
        with zipfile.ZipFile(io.BytesIO(data.getvalue())) as archive:
            with pytest.raises(ValueError):
                feed._safe_zip(archive)
    destination = tmp_path / "stage"
    destination.mkdir()
    with pytest.raises(ValueError):
        feed.prepare_release("v1.0.0", destination)


def test_corrupt_checksums_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(feed, "_request", lambda url, limit: b"0" * 64 + b"  videarch-marketplace-1.0.0.zip\n" if url.endswith("SHA256SUMS") else b"bad")
    with pytest.raises(ValueError):
        feed.prepare_release("1.0.0", tmp_path)


def test_zip_traversal_and_case_collision_rejected():
    for names in (("../escape",), ("A", "a")):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for name in names:
                archive.writestr(name, "x")
        with zipfile.ZipFile(io.BytesIO(data.getvalue())) as archive:
            with pytest.raises(ValueError):
                feed._safe_zip(archive)
