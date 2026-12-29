# Agent meeting archive: implementation contract

Version 0.4 adds multipart recordings and private media preparation. It preserves
the [universal archive setup](SETUP.md) introduced in 0.2: context-bound selection
and a user registry replace the plugin's former single global archive root. The
explicit-root CLI and MCP integration remain compatible.

## Accepted product

Replace the desktop-first product with a local, agent-operated archive. The first
client is a Codex plugin (skills and MCP); CLI and archive formats remain usable by
other clients. Windows and Ubuntu LTS are first-version qualification targets.

Two required journeys:

1. Local audio/video path plus question: identify an existing recording by content;
   otherwise prepare it, let the agent create a whole-recording navigation summary,
   publish it to the catalog, and answer using timestamped primary evidence.
2. A work question: search/filter the archive, ask useful clarifications when broad,
   read relevant speech, and inspect images on explicit request or after consent to
   deeper visual investigation when speech does not answer the question.

No OCR, recording/OBS, or desktop UI belongs to the new entry point. Existing user
archives and original source files are preserved. Legacy code can supply model
implementations but the shared core must not import FastAPI, Electron or Windows
APIs. Necessary OS-specific process launch belongs to a lazy platform adapter.

## Recording package and storage interface

The new Python package is `video_transcribe`. The canonical archive contains
`meetings/<recording-id>/manifest.json`, `transcript.md`, `summary.md`, optional
`frames.json` and `frames/` for video, and separately removable `media/`.
Auxiliary transcript JSON is permitted for reliable indexing/recovery; Markdown is
the single combined agent-facing transcript with timestamps, speakers and text.
Use relative artifact paths, UTF-8, atomic replacement and a versioned manifest.
SQLite is a rebuildable catalog, not the authoritative meeting store.

`video_transcribe.archive.RecordingArchive(root)` exposes:

- `import_file(path, title=None) -> dict`: copy/hash safely, deduplicate identical
  bytes including renamed files, preserve original hash/filename/metadata. Return
  manifest containing `recording_id`, `source`, `media`, `stages`, `date`, `revision`.
- `import_files(paths, title=None) -> dict`: import at least two distinct files as
  an ordered schema-2 composite. Reject duplicate content within one group. Store
  each part as its own schema-1 recording under that composite's
  `meetings/<composite-id>/parts/meetings/<part-id>` directory; its manifest lists
  ordered `{part_id, directory}` references. Each composite owns independent copies
  of all required part artifacts, so deleting old records cannot affect it.
- `get(recording_id) -> dict`, `directory(recording_id) -> Path`.
- `write_transcript(recording_id, segments, execution=None) -> dict`: segments have
  `id`, `start`, `end`, `text`, `speaker`; unknown times/speakers remain unknown.
- `write_summary(recording_id, text, transcript_revision, coverage_complete=False)
  -> dict`: revision checked, explicitly complete whole-transcript coverage before
  marking summary ready; summary becomes stale after transcript changes.
- `confirm_date(recording_id, date, confirmed, provenance=None) -> dict`: only
  confirmed ISO calendar days sort as meeting dates. Candidates and rejected or
  unknown dates remain separate. No import/mtime/Unix ctime substitution.
- `update(recording_id, **changes) -> dict`, `refresh(recording_id) -> dict`.
- `delete_media(recording_id) -> dict`: only media inside that package; keep
  transcript, summary, frames, source identity and date. Reject active jobs.
- `migrate_legacy(legacy_root) -> dict`: copy existing speech, edits, speakers,
  frames and media into new packages, preserve confirmed dates; no OCR or ASR rerun,
  no source mutations. Summaries remain pending where absent.

`video_transcribe.catalog.Catalog(root, embedder=None)` exposes `rebuild()`,
`search(query, limit=20, offset=0, **filters)` and `list_recordings(...)`.
Filter on confirmed date range/undated, audio/video, readiness and media presence;
sort confirmed date ascending/descending with undated separately, stable paging.
Search title + summary + full timestamped transcript, lexical and local semantic
retrieval, return recording IDs and evidence ranges; disclose unavailable semantic
models and coverage/truncation. Do not initialize/download embeddings on import.

## Media interface

`video_transcribe.media` is independent of archive/model/client modules:

- `probe_media(source) -> dict`: kind, duration, dimensions, streams and timestamp
  candidates with provenance, raw metadata value and timezone-known status. It may
  report embedded creation metadata and platform birthtime for the existing date
  confirmation flow; it never treats Linux ctime as creation time. Media grouping
  uses embedded metadata only: filesystem modification time, birthtime and copy
  time are not grouping evidence. Conflicting or timezone-less embedded times are
  unknown for grouping.
- `extract_frames(source, output_dir, *, sample_seconds=1.0,
  checkpoint_seconds=30.0, progress=None, cancelled=None) -> dict`: native-resolution
  JPEGs under `frames/`, atomic `frames.json`, timestamps in seconds relative to the
  recording, pixel-change selection plus periodic checkpoints, no OCR or image
  interpretation. Audio produces no frames files. Record coverage and limitations.
- `compress_media(source, output_dir, *, progress=None, cancelled=None) -> dict`:
  publish a validated compact audio/video file under `media/`, prioritize small size
  and intelligible speech, record actual path/profile/duration/size. Never overwrite
  the caller's source. Preserve time alignment and distinct audio tracks where
  present. Extract screenshots before compression. Cancellation leaves no ready
  partial output. Keep the smaller validated copy when re-encoding expands media.

Callbacks receive dictionaries; cancellation callback returning true must stop the
owned subprocess/decode and raise an explicit cancellation exception.

## Model interface

Use GigaAM v4 E2E CTC as the only ASR profile for Russian and English. Its transcript includes punctuation and casing, so the separate Kontur model is used only when explicitly configured. Nemotron and WeSpeaker are enabled for diarization by default; `roles.diarization.wespeaker_enabled=false` is the explicit opt-out. E5 supplies semantic search. A task interface
separates model ID, weights/configuration, runtime executable/Python, and compute
backend/device. Compatible weights swap by config; other model architectures use
small task adapters. No fake model implementations in production.

`video_transcribe.models.run_stage(stage, source, workdir, options, *,
input_data=None, progress=None, cancelled=None) -> dict` executes a concrete adapter.
Stages are `asr`, `diarization`, `punctuation`. ASR returns `segments`, `language`,
`duration_seconds`, `execution`. With `output_kind=intervals`, diarization returns
overlapping activity intervals and execution diagnostics. `output_kind=voice_vectors`
returns WeSpeaker embeddings for requested spans. `output_kind=voice_window` accepts
one center and a 16- or 30-second duration and returns one temporary, full-attention
Nemotron window with absolute meeting times. The compatibility API also supports
diarized segments. The model-independent `speaker_attribution` stage performs the
grouping and word decisions on CPU and can request these local windows for flagged
areas. Their results are not stored as checkpoints. After local review, the
windowed path requests separate WeSpeaker embeddings for continuous solo speech
and checks assigned words against meeting-local profiles. The transfer pass
protects mixed spans and confirmed local transfers. A separate recovery step
can fill an unassigned `no_activity` word when another window identifies solo
speech and the audio matches a meeting profile. The neighbor supplies the time
interval. Its speaker label does not determine the result. Unresolved overlaps
and other unknown words remain unchanged. Only the decision evidence and counts
persist. See [the acoustic review rules](DIARIZATION.md).
Punctuation changes displayed text while preserving turn IDs, order, times and
original words.
GigaAM's built-in punctuation runs without an additional model stage.
Each inference identifies the model, requested/effective device and backend.

GPU is the requested default for all three inference stages. On missing/failed GPU,
raise a structured failure that requires the agent to obtain user consent before
resuming that stage on CPU. Existing automatic CPU fallback must not execute in
this strict path (including punctuation). Preparation and media
operations may use CPU. GigaAM requests GPU by default, using DirectML on Windows
and CUDA on Linux. Runtime preparation needs a separate available Python 3.11 or
3.12. CPU inference requires explicit user consent and uses the prepared runtime
without switching backend. Availability is not proof of actual GPU execution.
Report experiments honestly; completion requires real inference. GigaAM code and
weights come from `ai-sage/GigaAM-v4`, pinned to the CTC model and verified with
SHA256. Download them only during an explicit model installation. Audio is
processed in 30-second chunks, where recognition errors can occur at boundaries.
AMD Windows and Ubuntu LTS remain target qualification paths. Windows NVIDIA
and Intel Arc are future extensions. Linux CUDA for GigaAM has not yet been
verified on real GPU hardware.

## Durable orchestration and clients

Persistent SQLite jobs, one owned worker coordinator, atomic claims/checkpoints,
independent lifetime from MCP/Codex. Submit returns promptly; status/cancel/resume
and per-stage CPU consent are explicit operations. Completed technical stages are
reused. Agent summary and user date confirmation are explicit pending states.
Rebuild catalog after publication, summary/date edits and media deletion.

Expose these capabilities through a headless CLI and MCP tools: import/prepare,
job status/cancel/resume/CPU approval, catalog/search, bounded transcript ranges,
actual JPEG frames, summary publication, date confirmation, migration and explicit
single-recording media deletion. Read-only calls never trigger preparation.

The default transcript response remains compatible. With `view=compact`, turn
times are seconds and `word_times_ms` holds ASR intervals in milliseconds from
meeting start, with null for missing timing. Check `text_words_mismatch` before
associating words with displayed text. With `view=detailed`, inspect original
words, compatible decisions, diagnostics and correction references. Request
`evidence_id`, `context` (up to 20 turns on either side), and the search hit's
`expected_revision` to retrieve the hit first, then neighbors and linked turns.
Follow `next_offset` with that revision. See [the design](DIARIZATION.md).

For multipart ingestion, `inspect_media_files(paths)` is read-only and never
creates catalog entries. Group only whole files whose embedded metadata supports
an ordered gap from 0 to 60 seconds, or files known to continue one specific
conversation; a shared topic or participant set is insufficient. Ambiguous order
requires the user's choice. `prepare_media_files(paths, options)` stages uncertain
files outside the catalog; `read_prepared_transcript(preparation_id, part_id, ...)`
reads bounded staged speech. Semantic group decisions use full page coverage and
context from each candidate part.

`prepare_recording(path=..., recording_id=..., paths=..., options=...)` accepts
exactly one of `path`, `recording_id`, or an ordered `paths` list. An explicitly
ordered user group of two or more files goes directly to `paths`; inferred groups
are confirmed once before publication. A repeated call reuses compatible hashes,
options, stages and active jobs. If it reports an active compatible preparation,
wait for that job and retry the same chosen path or paths. A composite whose part
or summary work is incomplete remains pending until every part and the complete
composite summary are ready. Do not start duplicate active preparation or append
new parts to an existing composite.

Private staging lives at `<archive>/.preparations/<preparation-id>/archive` and
is outside the catalog. A `preliminary_ready` transcript is timed ASR for one
source, available through `read_prepared_transcript`. It has no speaker attribution.
After ordering the sources, normalize and concatenate PCM in order, preserving
full part durations. Run ASR and diarization once for the complete meeting.
The parent owns speech checkpoints. Each part retains media, frames and its
projection under `parts/meetings/<uuid>`. A turn ends at a part boundary.
A word spanning the boundary occurs once, with both local media spans.
New speaker labels have meeting scope. Legacy composite labels remain part-local.
If joint processing stops, expose stage, original error and affected part via
`job_status`. Preserve the previous transcript and require explicit consent for
any CPU inference retry. The summary covers all parts.
Changed membership or order creates a new composite rather than appending parts to
an existing one. Summary and date edits continue through their revision-checked
workflows.

Plugin skills describe work-question discovery, file+question ingestion, whole-call
summary coverage, primary evidence, date confirmation, visual investigation consent,
strict GPU consent and handoff after interruption. Package using portable root
`plugin.json`, `mcp.json`, `skills/`; optional Codex metadata is isolated.

### Integration interfaces

`video_transcribe.jobs.JobManager(root, config=None)` owns `jobs.sqlite3` and a
cross-process coordinator lock. `submit(recording_id, options=None,
start_worker=True)` deduplicates active equivalent work, returns promptly and
launches `python -m video_transcribe.jobs --worker --root <root>`. Other methods:
`get(job_id)`, `list_jobs()`, `cancel(job_id)`, `resume(job_id)`, and
`approve_cpu(job_id, stage, approved)` (only valid for the currently waiting stage).
Persist options, execution diagnostics, errors, per-stage CPU consent, worker
identity/heartbeat and completed checkpoint paths. Multiple submits never create
concurrent processing of the same recording. Worker launch is detached using an OS
adapter; closing the MCP process must leave the technical work running.

`video_transcribe.pipeline.prepare_recording(root, recording_id, options,
progress=None, cancelled=None)` executes probe/normalization, ASR, diarization, attribution,
punctuation, full-resolution frames (video only), compact media, and catalog
publication. Reuse valid checkpoints of the same source/config fingerprint.
Keep ASR, intervals, attribution and punctuation checkpoints separate. A policy
change can reuse compatible words and intervals even after media removal.
Reprocessing increments the transcript revision, invalidates the previous
summary and transfers confirmed glossary changes only at unambiguous anchors.
Read `correction_transfer.needs_review` for conflicting or unlocated decisions.
Normalize audio onto the original media timeline before model stages. The default
ASR profile is `gigaam`; `nemotron` and `wespeaker` are the default diarization
profiles, with `roles.diarization.wespeaker_enabled=false` as explicit opt-out.
Kontur remains an explicit punctuation selection. Model setup profiles are
`gigaam`, `nemotron`, `wespeaker`, and `e5`. Existing explicit role selections remain effective.
Request GPU by default and pass profile/runtime configuration to model adapters.
CPU execution requires explicit persisted consent for that particular stage.
GPU unavailability produces `awaiting_cpu_approval`; missing weights/runtime is an
actionable failure, not a reason to run another model or silently choose CPU.
Completion of technical work reports `awaiting_summary`. Date may remain unknown.
Publishing a revision-checked complete agent summary makes the package ready.

`video_transcribe.config` resolves an explicit `--root` or `VT_ARCHIVE_ROOT`, then
the user's platform data directory (LOCALAPPDATA or XDG_DATA_HOME/home fallback).
Model/cache directories are explicit writable state directories, never installed
site-packages. Trusted JSON configuration supplies per-role runtime/model/backend
overrides. With no explicit configuration, `settings.json` beside the archive is
loaded automatically. Detached jobs freeze their settings and do not reopen a
changed configuration file. Core configuration import loads no ML/UI modules.

`video_transcribe.cli` provides JSON-output commands for prepare, jobs/status,
cancel/resume/approve-cpu, list/search, read-transcript, frames, summary, date,
migrate, delete-media, inspect-media-files, prepare-media-files,
read-prepared-transcript, delete-recording, doctor and setup-models. `prepare
--paths <path>...` prepares one ordered composite; the inspection and staged-read
commands do not publish catalog entries. `setup-models --check` only reports
readiness; setup-models submits a durable setup job. `python -m video_transcribe`
is equivalent.
Commands work from arbitrary working directories and require no Electron/FastAPI.

`video_transcribe.mcp` is a FastMCP STDIO server using the same capabilities.
Mutation tools are prepare_recording, cancel_job, resume_job, approve_cpu_fallback,
publish_summary, confirm_recording_date, migrate_archive, delete_recording,
delete_recording_media and prepare_models (explicit durable model setup).
Read tools are archive_status, list_recordings, search_recordings, job_status,
read_transcript, get_frames, model_setup_status, inspect_media_files and
read_prepared_transcript. `prepare_media_files` is a durable staging mutation.
Read-only calls never enqueue work. Transcript
pages include revision, total/next_offset/complete and bounded evidence ranges.
Image responses contain actual JPEG ImageContent and metadata; safe native-pixel
crop is supported. Single-recording media deletion additionally requires an
explicit confirmation argument. Worker/model diagnostics go to stderr; STDIO
protocol output stays clean. Summary/date mutations refresh catalog visibility.

`delete_recording(recording_id, confirmed, replacement_recording_id=None)` removes
only an archive record. Replacement deletion requires an explicit prior user choice
and a ready schema-2 replacement with every part and its summary complete. Delete
selected old records only after replacement readiness; active work blocks deletion.
Never delete or modify caller-owned source files.

The portable plugin bundles workflow skills plus an OS-neutral Python launcher.
Its bootstrap prepares an isolated writable venv/wheel installation or reports
precisely what is missing, and starts the installed MCP module. The package uses
root plugin.json/mcp.json/skills and a repo marketplace for local discovery. Model
downloads/preparation are explicit setup actions; they are never triggered by read
tools. CLI and MCP share this implementation rather than duplicating behavior.

Run the launcher's explicit `--install` before connecting the plugin for the
first time. Installing dependencies can exceed Codex's MCP handshake timeout;
normal STDIO startup must use an already installed runtime or fail promptly with
the exact setup command. Do not invent timeout fields outside the portable MCP
schema. Building also stages the wheel inside the local marketplace plugin so
its installed cache is self-contained outside the source checkout.

`--install --config <settings.json>` validates and saves the absolute configuration
path plus selected interpreter in the launcher's user-data connection file. An
explicit environment configuration overrides the saved path. This avoids reliance
on the client forwarding shell variables. Inference subprocesses resolve only
project namespaces from the installed package; their third-party dependencies
come from their selected runtime, not the bootstrap environment's site-packages.

## Acceptance evidence

Qualification update (2026-12-02): the user has no Linux GPU host available and
explicitly deferred actual Linux GPU qualification until later. Keep portable
implementation and Ubuntu CPU CI coverage in the current scope; report Linux GPU
as unqualified, not as a blocker to the current delivery. Windows AMD inference
still requires real evidence.

- Renamed-source dedup, portable copied package and catalog rebuild.
- Combined Markdown transcript, native frames and timestamps; audio has no frames.
- Summary completeness/revision enforcement; confirmed/unknown date flow.
- Search filters/paging, rare transcript detail absent from summary, semantic
  paraphrase, no answer, clarification and explicitly approved image investigation.
- Independent worker survives MCP parent exit; restart reuses finished stages;
  cancellation stops owned work; CPU fallback waits for explicit consent.
- Legacy migration preserves source bytes/edits and leaves old archive untouched.
- Real local media, model and MCP runs; Windows + Ubuntu checks; actual AMD GPU
  inference for each relevant model stage, not provider-presence assertions.
- Installable plugin and wheel; commands work outside repository working directory.

## Work ownership

Parent defines interfaces, diagnoses failures, reviews diffs and runs acceptance.
All code changes are delegated to Luna agents with explicit scopes and criteria.
Archive/catalog, media and model-adapter slices have disjoint file ownership.
Orchestration/client/package work starts after the corresponding interfaces exist.
