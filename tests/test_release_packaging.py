from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from scripts.build_release import assemble_release


def test_release_assembly_layout_and_checksums(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin.zip"
    wheel = tmp_path / "video_transcribe_agent-0.3.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("video_transcribe_agent-0.3.1.dist-info/METADATA", "Name: video-transcribe-agent\nVersion: 0.3.1\n")
    with zipfile.ZipFile(plugin, "w") as z:
        z.writestr("plugin.json", '{"name":"videarch","version":"0.3.1"}')
        z.writestr("mcp.json", "{}")
        z.writestr("server.py", "server")
        z.writestr("install.ps1", "install")
        z.writestr("install.sh", "install")
        z.writestr("references/archive-setup.md", "reference")
        z.writestr("skills/add-recording/SKILL.md", "skill")
        z.writestr("skills/search-meetings/SKILL.md", "skill")
        z.writestr("skills/setup-archive/SKILL.md", "skill")
        z.writestr("skills/update-plugin/SKILL.md", "skill")
        z.write(wheel, "artifacts/" + wheel.name)
    source = tmp_path / "plugin-source"
    (source / "artifacts").mkdir(parents=True)
    (source / "plugin.json").write_text('{"name":"videarch","version":"0.3.1"}', encoding="utf-8")
    (source / "install.ps1").write_text("install", encoding="utf-8")
    (source / "install.sh").write_text("install", encoding="utf-8")
    (source / "connection.json").write_text('{"token":"private"}', encoding="utf-8")
    marketplace = tmp_path / "marketplace.json"
    marketplace.write_text('{"plugins":[]}', encoding="utf-8")
    # Assembly gets its marketplace manifest from the repository root; replace the test root references.
    output = tmp_path / "dist"
    from scripts import build_release
    old_root = build_release.ROOT
    try:
        build_release.ROOT = tmp_path
        (tmp_path / ".agents/plugins").mkdir(parents=True)
        (tmp_path / ".agents/plugins/marketplace.json").write_text(marketplace.read_text(), encoding="utf-8")
        paths = assemble_release(output, "0.3.1", plugin, wheel, source)
    finally:
        build_release.ROOT = old_root
    market = output / "videarch-marketplace-0.3.1.zip"
    with zipfile.ZipFile(market) as z:
        names = set(z.namelist())
        assert {"INSTALL.md", ".agents/plugins/marketplace.json", ".agents/plugins/videarch/plugin.json",
                ".agents/plugins/videarch/artifacts/" + wheel.name}.issubset(names)
        assert not any(name.startswith(".git/") for name in names)
        assert not any("connection.json" in name for name in names)
        install = z.read("INSTALL.md").decode()
        assert "install.ps1" in install and "install.sh" in install
        assert "codex plugin add videarch@videarch" in install
    lines = (output / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == sorted(p.name for p in paths[:3])
    for line in lines:
        digest, name = line.split("  ", 1)
        assert digest == hashlib.sha256((output / name).read_bytes()).hexdigest()
    assert len(lines) == 3


def test_release_rejects_plugin_version_disagreement(tmp_path: Path) -> None:
    source = tmp_path / "plugin"
    source.mkdir()
    (source / "plugin.json").write_text('{"version":"0.3.0"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Version mismatch"):
        assemble_release(tmp_path / "dist", "0.3.1", tmp_path / "plugin.zip", tmp_path / "wheel.whl", source)


def test_release_rejects_noncanonical_plugin_wheel_path(tmp_path: Path) -> None:
    wheel = tmp_path / "video_transcribe_agent-0.3.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("video_transcribe_agent-0.3.1.dist-info/METADATA", "Name: video-transcribe-agent\nVersion: 0.3.1\n")
    source = tmp_path / "plugin"
    source.mkdir()
    (source / "plugin.json").write_text('{"version":"0.3.1"}', encoding="utf-8")
    plugin_zip = tmp_path / "plugin.zip"
    with zipfile.ZipFile(plugin_zip, "w") as z:
        for name in (
            "plugin.json", "mcp.json", "server.py", "install.ps1", "install.sh",
            "references/archive-setup.md", "skills/add-recording/SKILL.md",
            "skills/search-meetings/SKILL.md", "skills/setup-archive/SKILL.md", "skills/update-plugin/SKILL.md",
        ):
            z.writestr(name, "{}")
        z.write(wheel, "artifacts/nested/" + wheel.name)
    with pytest.raises(ValueError, match="invalid root layout"):
        assemble_release(tmp_path / "dist", "0.3.1", plugin_zip, wheel, source)
