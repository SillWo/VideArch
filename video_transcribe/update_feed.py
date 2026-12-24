"""Check GitHub releases and safely stage a verified VideArch marketplace."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import email
import re
import shutil
import stat
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from email import message_from_bytes
from pathlib import Path, PurePosixPath

from .setup import user_state_root

_API = "https://api.github.com/repos/SillWo/VideArch/releases/latest"
_ASSET = "https://github.com/SillWo/VideArch/releases/download/v{version}/"
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
_TTL = 24 * 60 * 60
_RETRY = 15 * 60
_MAX_TEXT = 4000
_MAX_ASSET = 100 * 1024 * 1024
_MAX_FILES = 500
_MAX_TOTAL = 250 * 1024 * 1024


def _version(value: str) -> tuple[int, int, int]:
    match = _VERSION.fullmatch(value) if isinstance(value, str) else None
    if not match:
        raise ValueError("Version must be strict X.Y.Z")
    return tuple(map(int, match.groups()))


def _current() -> str:
    return importlib.metadata.version("video-transcribe-agent")


def _request(url: str, limit: int) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("HTTPS required")
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "VideArch-updater"})
    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            from urllib.parse import urlparse
            parsed = urlparse(newurl)
            allowed = {"api.github.com", "github.com", "objects.githubusercontent.com",
                       "release-assets.githubusercontent.com", "github-releases.githubusercontent.com"}
            if parsed.scheme != "https" or parsed.hostname not in allowed:
                raise ValueError("Release redirected outside GitHub HTTPS infrastructure")
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    opener = urllib.request.build_opener(Redirect())
    with opener.open(request, timeout=8) as response:
        if response.geturl().split(":", 1)[0].lower() != "https":
            raise ValueError("HTTPS redirect required")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Response exceeds size limit")
    return data


def _cache_path() -> Path:
    return user_state_root() / "updates" / "latest.json"


def _atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _status(current: str, latest: str) -> str:
    return "update_available" if _version(latest) > _version(current) else "up_to_date"


def _result(current: str, latest: str, url: str, notes: str, checked: str) -> dict:
    return {"status": _status(current, latest), "current_version": current, "latest_version": latest,
            "release_url": url, "release_notes": notes[:_MAX_TEXT], "checked_at": checked}


def check_update(*, force: bool = False) -> dict:
    current = _current()
    path = _cache_path()
    now = time.time()
    cached = None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        checked_epoch = float(obj["checked_epoch"])
        if isinstance(obj, dict) and 0 <= now - checked_epoch < (_RETRY if obj.get("status") == "unavailable" else _TTL):
            cached = obj
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if cached and not force:
        if cached.get("status") == "unavailable":
            return {"status": "unavailable", "current_version": current, "latest_version": None,
                    "release_url": None, "release_notes": "", "checked_at": cached.get("checked_at"), "error": cached.get("error", "Check failed")}
        try:
            return _result(current, cached["latest_version"], cached["release_url"], cached.get("release_notes", ""), cached["checked_at"])
        except (ValueError, KeyError, TypeError):
            pass
    checked = datetime.now(timezone.utc).isoformat()
    try:
        payload = json.loads(_request(_API, 1024 * 1024))
        if payload.get("draft") is True or payload.get("prerelease") is True:
            raise ValueError("Latest GitHub release is not stable")
        tag = str(payload["tag_name"])
        if not re.fullmatch(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", tag):
            raise ValueError("Release tag is not a stable vX.Y.Z tag")
        version = tag[1:]
        _version(version)
        notes = "".join(ch for ch in str(payload.get("body") or "") if ch in "\n\r\t" or ord(ch) >= 32)
        result = _result(current, version, f"https://github.com/SillWo/VideArch/releases/tag/v{version}", notes[:_MAX_TEXT], checked)
        try: _atomic(path, {**result, "checked_epoch": now})
        except OSError: pass
        return result
    except Exception:
        result = {"status": "unavailable", "current_version": current, "latest_version": None,
                  "release_url": None, "release_notes": "", "checked_at": checked, "error": "Release check failed"}
        try: _atomic(path, {**result, "checked_epoch": now})
        except OSError: pass
        return result


def cached_notice() -> dict | None:
    try:
        obj = json.loads(_cache_path().read_text(encoding="utf-8"))
        age = time.time() - float(obj["checked_epoch"])
        if obj.get("status") != "update_available" or age < 0 or age >= _TTL:
            return None
        result = _result(_current(), obj["latest_version"], obj["release_url"], obj.get("release_notes", ""), obj["checked_at"])
        return result if result["status"] == "update_available" else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _safe_zip(archive: zipfile.ZipFile) -> list[str]:
    infos = archive.infolist()
    if not infos or len(infos) > _MAX_FILES:
        raise ValueError("Invalid marketplace file count")
    seen: set[str] = set()
    total = 0
    for info in infos:
        name = info.filename
        raw_parts = name.split("/")
        parts = PurePosixPath(name).parts
        mode = info.external_attr >> 16
        windows_devices = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$")
        if (not name or name.startswith("/") or "\\" in name or ":" in name
                or any(p in {"", ".", ".."} for p in raw_parts)
                or any(p.endswith((".", " ")) or windows_devices.fullmatch(p) for p in raw_parts)
                or stat.S_ISLNK(mode)):
            raise ValueError("Unsafe marketplace ZIP path")
        key = name.rstrip("/").casefold()
        if key in seen:
            raise ValueError("Duplicate or case-colliding ZIP path")
        seen.add(key)
        total += info.file_size
        if info.file_size > _MAX_ASSET or total > _MAX_TOTAL:
            raise ValueError("Marketplace ZIP exceeds size limits")
    return [i.filename for i in infos]


def prepare_release(version: str, destination: Path) -> None:
    if not isinstance(version, str) or not re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version):
        raise ValueError("Version must be strict X.Y.Z")
    parsed = _version(version)
    version = ".".join(map(str, parsed))
    destination = Path(destination)
    if not destination.is_dir() or any(destination.iterdir()):
        raise ValueError("Destination must be an existing empty directory")
    base = _ASSET.format(version=version)
    sums = _request(base + "SHA256SUMS", 64 * 1024).decode("ascii")
    expected: dict[str, str] = {}
    for line in sums.splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})  ([A-Za-z0-9_.-]+)", line)
        if match:
            if match[2] in expected:
                raise ValueError("Duplicate checksum entry")
            expected[match[2]] = match[1].lower()
    marketplace_name = f"videarch-marketplace-{version}.zip"
    wheel_name = f"video_transcribe_agent-{version}-py3-none-any.whl"
    if marketplace_name not in expected or wheel_name not in expected:
        raise ValueError("SHA256SUMS is missing required release assets")
    market = _request(base + marketplace_name, _MAX_ASSET)
    if hashlib.sha256(market).hexdigest() != expected[marketplace_name]:
        raise ValueError("Release asset checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(market)) as archive:
        names = _safe_zip(archive)
        plugin = ".agents/plugins/videarch/plugin.json"
        market_manifest = ".agents/plugins/marketplace.json"
        embedded = f".agents/plugins/videarch/artifacts/{wheel_name}"
        if not {plugin, market_manifest, embedded, "INSTALL.md"}.issubset(names):
            raise ValueError("Marketplace layout is incomplete")
        wheel_entries = [name for name in names if name.lower().endswith(".whl")]
        if wheel_entries != [embedded]:
            raise ValueError("Marketplace must contain exactly one embedded wheel")
        wheel = archive.read(embedded)
        if hashlib.sha256(wheel).hexdigest() != expected[wheel_name]:
            raise ValueError("Embedded wheel checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(wheel)) as wheel_zip:
            _safe_zip(wheel_zip)
            metadata_paths = [name for name in wheel_zip.namelist() if name.endswith(".dist-info/METADATA")]
            if len(metadata_paths) != 1:
                raise ValueError("Wheel must contain exactly one dist-info/METADATA")
            metadata = email.message_from_bytes(wheel_zip.read(metadata_paths[0]))
            if metadata.get("Version") != version or metadata.get("Name", "").lower().replace("_", "-") != "video-transcribe-agent":
                raise ValueError("Wheel metadata identity or version mismatch")
        manifest = json.loads(archive.read(plugin))
        market_json = json.loads(archive.read(market_manifest))
        if manifest.get("name") != "videarch" or manifest.get("version") != version:
            raise ValueError("Plugin identity or version mismatch")
        if market_json.get("name") != "videarch" or not isinstance(market_json.get("plugins"), list):
            raise ValueError("Marketplace identity mismatch")
        local_plugins = [entry for entry in market_json["plugins"] if isinstance(entry, dict)
                         and entry.get("source", {}).get("source") == "local"
                         and entry.get("source", {}).get("path") == "./.agents/plugins/videarch"]
        if len(local_plugins) != 1 or local_plugins[0].get("name") != "videarch":
            raise ValueError("Marketplace plugin path mismatch")
        entries = [n for n in names if n.startswith(".agents/plugins/videarch/")]
        if not {".agents/plugins/videarch/mcp.json", ".agents/plugins/videarch/server.py"}.issubset(entries):
            raise ValueError("Plugin entrypoints are missing")
        for info in archive.infolist():
            name = info.filename
            if name.endswith("/"): continue
            target = destination.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
