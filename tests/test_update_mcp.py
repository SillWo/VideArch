from __future__ import annotations

import json
import sys
import types

from video_transcribe import mcp


class _Server:
    def __init__(self, *_args, **_kwargs):
        self.tools = {}

    def tool(self, *, name=None, **_kwargs):
        def register(function):
            self.tools[name or function.__name__] = function
            return function
        return register


def _server(monkeypatch, notice=None):
    instance = _Server()
    class FastMCP:
        def __new__(cls, *args, **kwargs):
            return instance
    fake_server = types.ModuleType("mcp.server.fastmcp")
    fake_server.FastMCP = FastMCP
    fake_types = types.ModuleType("mcp.types")
    fake_types.ImageContent = type("ImageContent", (), {})
    fake_types.TextContent = type("TextContent", (), {})
    monkeypatch.setitem(sys.modules, "mcp", types.ModuleType("mcp"))
    monkeypatch.setitem(sys.modules, "mcp.server", types.ModuleType("mcp.server"))
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fake_server)
    monkeypatch.setitem(sys.modules, "mcp.types", fake_types)
    class Setup:
        def __init__(self, **_kwargs): pass
        def status(self, _context): return {"configured": False}
    monkeypatch.setattr(mcp, "ArchiveSetup", Setup)
    feed = types.ModuleType("video_transcribe.update_feed")
    feed.cached_notice = lambda: notice
    feed.check_update = lambda *, force=False: {"force": force}
    monkeypatch.setitem(sys.modules, "video_transcribe.update_feed", feed)
    updater = types.ModuleType("video_transcribe.plugin_update")
    updater.apply_update = lambda *, confirmed=False, expected_version=None: {"confirmed": confirmed, "expected_version": expected_version}
    updater.rollback_update = lambda *, confirmed=False: {"confirmed": confirmed}
    monkeypatch.setitem(sys.modules, "video_transcribe.plugin_update", updater)
    mcp.create_server(contextual=True)
    return instance


def test_update_tools_force_and_require_confirmation_arguments(monkeypatch):
    server = _server(monkeypatch)
    assert json.loads(server.tools["check_plugin_update"]()) == {"force": True}
    assert json.loads(server.tools["check_plugin_update"](False)) == {"force": False}
    assert json.loads(server.tools["update_plugin"]()) == {"confirmed": False, "expected_version": None}
    assert json.loads(server.tools["update_plugin"](True, "0.6.0")) == {"confirmed": True, "expected_version": "0.6.0"}
    assert json.loads(server.tools["rollback_plugin_update"]()) == {"confirmed": False}


def test_setup_status_includes_notice_and_honors_optout(monkeypatch):
    monkeypatch.delenv("VT_UPDATE_CHECK", raising=False)
    notice = {"status": "update_available", "current_version": "0.5.0", "latest_version": "0.6.0",
              "release_url": "https://github.com/SillWo/VideArch/releases/tag/v0.6.0", "release_notes": "untrusted"}
    server = _server(monkeypatch, notice)
    assert json.loads(server.tools["archive_setup_status"]())["plugin_update"] == notice
    monkeypatch.setenv("VT_UPDATE_CHECK", "0")
    assert "plugin_update" not in json.loads(server.tools["archive_setup_status"]())




def test_background_check_only_for_plugin_launched_contextual_main(monkeypatch):
    calls = []
    feed = types.ModuleType("video_transcribe.update_feed")
    feed.check_update = lambda *, force=False: calls.append(force)
    monkeypatch.setitem(sys.modules, "video_transcribe.update_feed", feed)
    class FakeServer:
        def run(self, **_kwargs): pass
    monkeypatch.setattr(mcp, "create_server", lambda *args, **kwargs: FakeServer())
    class InlineThread:
        def __init__(self, *, target, **_kwargs): self.target = target
        def start(self): self.target()
    monkeypatch.setattr(mcp.threading, "Thread", InlineThread)
    monkeypatch.setenv("VT_PLUGIN_LAUNCHED", "1")
    monkeypatch.delenv("VT_UPDATE_CHECK", raising=False)
    assert mcp.main(["--contextual"]) == 0
    assert calls == [False]
    calls.clear()
    monkeypatch.setenv("VT_UPDATE_CHECK", "0")
    assert mcp.main(["--contextual"]) == 0
    assert calls == []
    monkeypatch.delenv("VT_PLUGIN_LAUNCHED")
    monkeypatch.delenv("VT_UPDATE_CHECK")
    assert mcp.main(["--contextual"]) == 0
    assert calls == []
