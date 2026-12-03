# Universal archive setup (0.3)

## System prerequisites and model explanations (0.3)

The plugin includes native `install.ps1` and `install.sh` entry points, which do
not require Python to start. They inspect Python 3.12+ with venv/ensurepip, the
unversioned `python` command, FFmpeg/ffprobe and the encoders used by media
compression. Explicit installation uses WinGet on Windows or apt/dnf/pacman on
supported Linux distributions; it reuses healthy dependencies and stops on a
package-manager or permission failure. It does not add third-party OS repositories.
`-Check` / `--check` only reports readiness. Missing prerequisites may require
administrator approval in the user's terminal. Restart Codex after installing
system dependencies so its process receives the package manager's PATH changes.

The native installer then invokes the existing Python bootstrap. The launcher
persists working media-tool paths and restores them in its child environment.
`preparation_ready` includes media-tool usability; archive reading still does not
require FFmpeg or inference assets. Neither installation nor MCP startup downloads
model weights.

Model planning reports each profile's name, purpose, canonical selector and chosen
ASR profile. Explicit preparation adds `setup_action`, `assets_downloaded` and
download evidence plus `setup_summary`. Cached roles report reuse, runtime-only
preparation is not described as a model download, and unavailable transfer evidence
remains unknown. The setup skill explains the planned models before downloading
and presents the actual result afterward. Optional ASR profiles are prepared only
when selected; automatic Whisper preparation remains unsupported. A saved ASR
choice is respected unless the request explicitly selects another profile.

This workflow replaces the Codex plugin's single global archive selection.
It applies to every installation; user-specific paths are configuration, not code.
Explicit CLI and MCP `--root` integrations remain supported.

## Context and persistence

The agent obtains the actual project folders or the projectless designation from
trusted chat context. Plugin working directories, input file locations and the
complete filesystem permission list do not identify a project.

- One project folder proposes its `meeting-archive` child.
- Multiple project folders require a user choice, persisted across chats for the
  canonical, order-independent set of folders. A changed set requires selection
  again, with the old choice available as a suggestion.
- Projectless chats share one personal archive. Its base is the common Codex
  projectless workspace directory, not an individual chat's `outputs` directory.
  An unavailable base must be supplied by the user; no plugin-cwd fallback.
- An explicitly requested other archive applies to that request only.
- Unknown context requires clarification before archive access.

A versioned user-owned registry outside the installed plugin stores bindings and
archive identities. Atomic updates and interprocess locking protect concurrent
chats. Each archive has its own identity marker. A missing, inaccessible or
replaced previously configured archive enters recovery rather than silently
creating an empty replacement. Project bindings survive plugin updates.

## Setup protocol

The contextual MCP server does not create an archive on startup. The read-only
`archive_setup_status(context)` reports `ready`, `needs_setup`, `needs_selection`,
`needs_context` or `needs_recovery`, together with a resolved path or candidates.
`configure_archive` creates or connects an archive and persists the binding.
Unambiguous first creation in a one-folder project or known personal location may
proceed automatically. Adoption, recovery and multi-folder selection require the
user's choice. Subsequent archive tools receive `archive_root` on every call;
there is no server-wide mutable current archive.

Setup triggers on first use, new/changed project folders, recovery, old global
configuration, a missing prerequisite for the requested operation, or an explicit
setup/connect/move request. Reading retained speech requires no ASR/GPU readiness.
Existing model setup actions and consent rules handle missing inference assets.
Setup status does not install dependencies, download models or execute inference.

Shared model/runtime settings are separated from archive selection. Per-archive
settings, catalog and jobs stay with their archive. A legacy configured `root` is
offered as a migration candidate, never used as the contextual default.

## Relocation

`relocate_archive` requires a confirmed source and destination. Queued/running work
or a live coordinator makes the archive busy: preserve the confirmed intent in
the user registry, report it and retry through the workflow once processing ends.
Do not cancel existing work, grant CPU consent or rerun completed stages.

An idle relocation preserves recording IDs, user-edited text, frames, media,
dates, revisions, jobs and permissions. Validate destination paths, verify copied
bytes where copying is required, and rebase only operational paths owned by the
archive. Switch bindings after successful publication. Shared model runtimes and
the caller's original recordings stay in place. A persisted launcher setting
inside the old archive must be redirected to preserved shared model settings.
If an old installation has actual shared weights or runtime environments inside
the archive, relocation reports `needs_runtime_setup` before moving anything.
Prepare or configure shared assets outside the archive with the usual consent,
then retry; relocating a Python venv is not a supported migration strategy.

## Acceptance

Verify independent users, personal sharing, cross-project and concurrent-chat
isolation, persisted/reordered/changed multi-root context, missing or replaced
archive recovery, explicit request-only overrides, and reading without inference
assets. Exercise real contextual MCP and an installed plugin outside the source
checkout. Verify old explicit-root clients, archive relocation with busy work and
restart, and preservation of configured model runtimes.
