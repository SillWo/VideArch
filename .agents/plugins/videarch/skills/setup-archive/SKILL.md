---
name: setup-archive
description: Set up or recover the Video Transcribe archive for the current project or personal workspace. Use before archive work on first use, when project folders change, when the bound archive is missing or unreadable, when legacy global archive settings are present, when a replacement is requested, when a requested operation lacks runtime/models/backend, or when the user asks to set up, connect, or move an archive.
---

# Set up the archive

Resolve archive context before using any archive data tool. Read [the setup workflow](../../references/archive-setup.md) for context selection, setup and recovery choices, relocation, and runtime/model readiness. Existing archive skills must route through this skill before their first archive call.

Keep the context derived from trusted chat or desktop project context. Never infer it from the plugin's install location, its current working directory, or the set of paths the process can access. Pass the selected `archive_root` explicitly to every archive data tool after setup; do not rely on a process-global archive selection.
