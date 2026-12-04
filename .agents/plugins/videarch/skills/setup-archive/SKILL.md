---
name: setup-archive
description: Set up or recover the VideArch local meeting archive on first use, in a new project context, when its archive is missing or unreadable, when legacy global settings exist, when a requested operation lacks runtime, models, or backend, or when the user asks to configure, connect, or move an archive.
---

# Set up VideArch

Reply in the user's language. First read [the setup and recovery workflow](../../references/archive-setup.md) for context selection, setup choices, local installation recovery, relocation, and model readiness. For an already working installation, check archive status and continue the user's original search or recording task immediately.

Resolve the archive from trusted chat or desktop project context. A list of filesystem locations the process may access is not a project list. Never infer the project from the plugin directory or current working directory. Call `archive_setup_status` with the supported context, then follow its status. Pass the resolved `archive_root` explicitly to every contextual archive call.

Finish by verifying `archive_setup_status` reports `ready`, then make the harmless `archive_status(archive_root=<resolved root>)` call. Report retained archive reading readiness from the checks performed. Report media/model preparation as not checked unless its relevant readiness was actually verified; it can be checked when the user asks to add a recording. Reading retained transcripts must not trigger model downloads.

For setup-only requests, finish with the archive path and two simple examples, such as “Найди решение по срокам” and “Добавь эту запись”. When setup was triggered from search or recording work, return directly to that task; do not ask the user to repeat it.
