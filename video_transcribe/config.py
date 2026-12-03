"""Portable configuration resolution for local archive state."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def default_data_root(env=None) -> Path:
    env = os.environ if env is None else env
    if os.name == "nt":
        base = env.get("LOCALAPPDATA")
        if base:
            return Path(base) / "VideoTranscribe"
    xdg = env.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "video-transcribe"
    return Path.home() / ".local" / "share" / "video-transcribe"


@dataclass(frozen=True)
class AppConfig:
    root: Path
    model_dir: Path
    cache_dir: Path
    config_file: Path | None
    values: dict[str, Any]

    def as_dict(self):
        return {"root": str(self.root), "model_dir": str(self.model_dir), "cache_dir": str(self.cache_dir),
                "config_file": str(self.config_file) if self.config_file else None, "values": self.values}


def resolve_config(root: str | Path | None = None, config_file: str | Path | None = None,
                   config_values: dict[str, Any] | None = None) -> AppConfig:
    # Explicit snapshots are used by detached jobs; do not silently reopen a
    # possibly changed VT_CONFIG_FILE when the caller supplied frozen values.
    configured_file = config_file or (None if config_values is not None else os.environ.get("VT_CONFIG_FILE"))
    path = Path(configured_file).expanduser().resolve() if configured_file else None
    values = {}
    if path:
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read configuration file {path}: {exc}") from exc
        if not isinstance(values, dict):
            raise ValueError("Configuration file must contain a JSON object")
    if config_values is not None:
        if not isinstance(config_values, dict):
            raise ValueError("Configuration values must be a JSON object")
        values.update(config_values)
    resolved_root = Path(root or os.environ.get("VT_ARCHIVE_ROOT") or values.get("root") or default_data_root()).expanduser().resolve()
    # A setup job without an explicit config file persists its patch beside the
    # archive. Only load that trusted file for ordinary config resolution; a
    # frozen job snapshot (config_values is not None) never reads it.
    if path is None and config_values is None:
        settings_path=resolved_root/"settings.json"
        if settings_path.is_file():
            try: settings=json.loads(settings_path.read_text(encoding="utf-8"))
            except (OSError,ValueError) as exc: raise ValueError(f"Could not read settings file {settings_path}: {exc}") from exc
            if not isinstance(settings,dict): raise ValueError("Settings file must contain a JSON object")
            values.update(settings)
    state_root = Path(values.get("state_dir") or resolved_root).expanduser().resolve()
    model_dir = Path(values.get("model_dir") or os.environ.get("VT_MODEL_ROOT") or state_root / "models").expanduser().resolve()
    cache_dir = Path(values.get("cache_dir") or state_root / "cache").expanduser().resolve()
    return AppConfig(resolved_root, model_dir, cache_dir, path, values)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return trusted JSON settings without importing model or UI code."""
    resolved = Path(path).expanduser().resolve() if path else None
    if not resolved:
        return {}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid configuration file {resolved}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    return data
