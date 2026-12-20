"""Durable job queue and detached, single-coordinator worker."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib
import json
import os
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from .config import resolve_config

_ACTIVE = ("queued", "running", "awaiting_cpu_approval")
_NEXT_ACTIONS = {
    "device_unavailable": "Verify GPU/runtime availability or approve CPU processing for this stage.",
    "part_audio_unavailable": "Restore or reimport the affected part audio, then retry the preparation.",
    "model_unavailable": "Install or select an available model, then retry the stage.",
    "checkpoint_unavailable": "Restore required checkpoints or rerun the dependent stages.",
    "invalid_stage_output": "Check the model/runtime output and configuration, then retry the stage.",
}


def _failure_next_action(error):
    return _NEXT_ACTIONS.get(error.get("code"))


def _now(): return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _json(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _process_created(pid: int):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def _process_alive(pid, created=None):
    if os.name == "nt":
        # On Windows, os.kill(pid, 0) is not a harmless liveness probe: it can
        # terminate the target. Use process metadata only.
        try:
            import psutil
            process=psutil.Process(int(pid))
            if not process.is_running() or process.status()==psutil.STATUS_ZOMBIE:
                return False
            return created is None or abs(process.create_time()-float(created))<=2
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    if created is not None:
        actual = _process_created(int(pid))
        if actual is not None and abs(actual - float(created)) > 2:
            return False
    return True


def _update_manifest_job(root, recording_id, job_id, status, error=None, clear_waiting=False):
    try:
        from .archive import RecordingArchive
        archive=RecordingArchive(root)
        manifest=archive.get(recording_id)
        stages=dict(manifest.get("stages",{}))
        if clear_waiting:
            for name,value in list(stages.items()):
                if isinstance(value,dict) and value.get("status") in {"active","awaiting_cpu_approval"}:
                    stages[name]={"status":"cancelled" if status=="cancelled" else "failed","error":error}
        stages["job"]={"status":status,"job_id":job_id,**({"error":error} if error else {})}
        archive.update(recording_id,stages=stages)
    except (KeyError,ValueError):
        # JobManager can also be used independently of a recording archive.
        return


@contextlib.contextmanager
def _coordinator_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0: stream.write(b"0"); stream.flush()
            stream.seek(0)
            while True:
                try: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError: time.sleep(.15)
            try: yield
            finally: stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class JobManager:
    def __init__(self, root, config=None, *, suppress_config_env=False):
        raw_config = config.as_dict() if hasattr(config, "as_dict") else dict(config or {})
        config_file = raw_config.get("config_file")
        config_values = raw_config.get("values", raw_config) if config is not None else ({} if suppress_config_env else None)
        resolved = resolve_config(root, config_file, config_values)
        self.root = resolved.root
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "jobs.sqlite3"
        self.lock_path = self.root / ".job-coordinator.lock"
        effective_values={**dict(resolved.values),"model_dir":str(resolved.model_dir),"cache_dir":str(resolved.cache_dir)}
        effective_values.setdefault("runtime_root",str(resolved.cache_dir/"runtimes"))
        self.config = {"config_file": str(resolved.config_file) if resolved.config_file else None,
                       "values": effective_values, "model_dir": str(resolved.model_dir),
                       "cache_dir": str(resolved.cache_dir), "model_config": dict(resolved.values)}
        test_adapter=raw_config.get("test_worker_adapter") or resolved.values.get("test_worker_adapter")
        if test_adapter:
            self.config["test_worker_adapter"] = test_adapter
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, recording_id TEXT NOT NULL, state TEXT NOT NULL, options TEXT NOT NULL, options_hash TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, stage TEXT, cpu_approved TEXT NOT NULL DEFAULT '[]', pid INTEGER, pid_created REAL, heartbeat TEXT, progress TEXT, execution TEXT NOT NULL DEFAULT '{}', error TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0, launch_mode TEXT, result TEXT, checkpoints TEXT NOT NULL DEFAULT '[]')")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_recording_state ON jobs(recording_id,state)")
            db.execute("CREATE TABLE IF NOT EXISTS coordinator (id INTEGER PRIMARY KEY CHECK(id=1), state TEXT, pid INTEGER, pid_created REAL, heartbeat TEXT, launch_mode TEXT)")
            db.execute("INSERT OR IGNORE INTO coordinator(id,state) VALUES(1,'idle')")
            db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
            if config is not None:
                db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('config',?)", (_json(self.config),))
            else:
                db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES('config','{}')")
            if "checkpoints" not in {row[1] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN checkpoints TEXT NOT NULL DEFAULT '[]'")

    @contextlib.contextmanager
    def _db(self):
        db = sqlite3.connect(self.db_path, timeout=30, isolation_level="DEFERRED")
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    @contextlib.contextmanager
    def _recording_submission_guard(self, recording_id):
        value = str(recording_id)
        try:
            parsed = uuid.UUID(value)
        except (ValueError, AttributeError, TypeError):
            yield
            return
        if str(parsed) != value:
            yield
            return
        from .archive import _lock
        with _lock(self.root):
            tombstone = self.root / ".deletions" / f"{value}.json"
            manifest = self.root / "meetings" / value / "manifest.json"
            if tombstone.exists():
                raise RuntimeError(f"Recording deletion is in progress for {value}")
            if not manifest.is_file():
                raise KeyError(f"Recording package no longer exists: {value}")
            yield

    def _reclaim_dead(self):
        with self._db() as db:
            rows = db.execute("SELECT job_id,pid,pid_created FROM jobs WHERE state='running'").fetchall()
            for row in rows:
                if row["pid"] and not _process_alive(row["pid"], row["pid_created"]):
                    db.execute("UPDATE jobs SET state='queued',pid=NULL,pid_created=NULL,updated_at=?,error=? WHERE job_id=?",
                               (_now(), _json({"code":"worker_lost","details":"Worker process exited before job completion; completed checkpoints will be reused."}), row["job_id"]))

    def submit(self, recording_id, options=None, start_worker=True):
        self._reclaim_dead()
        options = dict(options or {})
        options.setdefault("_runtime_config", self.config)
        model_config=options.get("model_config")
        if isinstance(model_config,(str,os.PathLike)):
            try: options["_frozen_model_config"]=json.loads(Path(model_config).expanduser().read_text(encoding="utf-8"))
            except (OSError,ValueError) as exc: raise ValueError(f"Could not freeze model configuration: {exc}") from exc
        elif isinstance(model_config,dict):
            options["_frozen_model_config"]=model_config
        encoded = _json(options)
        import hashlib
        options_hash = hashlib.sha256(encoded.encode()).hexdigest()
        with self._recording_submission_guard(recording_id):
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                candidates = db.execute("SELECT * FROM jobs WHERE recording_id=? AND state IN ('queued','running','awaiting_cpu_approval','awaiting_summary','awaiting_terminology') ORDER BY created_at DESC", (recording_id,)).fetchall()
                existing = next((row for row in candidates if row["options_hash"]==options_hash), None)
                if existing:
                    job_id = existing["job_id"]
                elif any(row["state"] in {"running","awaiting_cpu_approval","awaiting_terminology"} for row in candidates):
                    raise RuntimeError("Another job for this recording is running or waiting for consent or terminology.")
                else:
                    job_id = str(uuid.uuid4())
                    now = _now()
                    db.execute("INSERT INTO jobs(job_id,recording_id,state,options,options_hash,created_at,updated_at,heartbeat) VALUES(?,?,?,?,?,?,?,?)",
                               (job_id, recording_id, "queued", encoded, options_hash, now, now, now))
        if start_worker:
            try: self._ensure_worker()
            except RuntimeError:
                state=self.get(job_id)
                if state["state"]!="failed": raise
                return state
        return self.get(job_id)

    def _ensure_worker(self):
        launch_pid = os.getpid()
        launch_pid_created = _process_created(launch_pid)
        intended_launch_mode = "windows_shell_parent" if os.name == "nt" else "posix_new_session"
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            coordinator = db.execute("SELECT * FROM coordinator WHERE id=1").fetchone()
            if coordinator["state"] == "running" and coordinator["pid"] and _process_alive(coordinator["pid"], coordinator["pid_created"]):
                return
            if coordinator["state"] == "launching" and coordinator["heartbeat"]:
                try: age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(coordinator["heartbeat"])).total_seconds()
                except ValueError: age = 999
                if age < 15: return
            db.execute("UPDATE coordinator SET state='launching',pid=?,pid_created=?,heartbeat=?,launch_mode=? WHERE id=1",
                       (launch_pid, launch_pid_created, _now(), intended_launch_mode))
        package_root = Path(__file__).resolve().parents[1]
        from utils.runtime_entry import isolated_env, runtime_command
        env = isolated_env()
        if self.config.get("test_worker_adapter"):
            env["PYTHONPATH"] = str(package_root/"tests")
        log_path=self.root/"logs"/"worker.log"
        env["VT_WORKER_LOG"]=str(log_path)
        args=runtime_command(sys.executable,"video_transcribe.jobs",["--worker","--root",str(self.root)])
        try:
            from .processes import spawn_worker
            child=spawn_worker(args,cwd=package_root,env=env)
        except Exception as exc:
            details={"code":"worker_launch_failed","details":f"{type(exc).__name__}: {exc}","log_path":str(log_path)}
            with self._db() as db:
                db.execute("UPDATE coordinator SET state='idle',pid=NULL,pid_created=NULL,heartbeat=?,launch_mode='failed' WHERE id=1",(_now(),))
                db.execute("UPDATE jobs SET state='failed',error=?,updated_at=?,pid=NULL,pid_created=NULL WHERE state='queued'",(_json(details),_now()))
            raise RuntimeError(f"Detached worker could not start: {details['details']}. Worker log: {log_path}") from exc
        with self._db() as db:
            db.execute("UPDATE coordinator SET state='launching',pid=?,pid_created=?,heartbeat=?,launch_mode=? "
                       "WHERE id=1 AND state='launching' AND pid=? AND pid_created IS ?",
                       (child.pid, _process_created(child.pid), _now(), child.launch_mode,
                        launch_pid, launch_pid_created))

    def get(self, job_id):
        self._reclaim_dead()
        with self._db() as db: row = db.execute("SELECT * FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
        if row is None: raise KeyError(job_id)
        return self._public(row)

    def list_jobs(self):
        self._reclaim_dead()
        with self._db() as db: rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
        return [self._public(row) for row in rows]

    @staticmethod
    def _public(row):
        value={key: (json.loads(row[key]) if key in {"options","cpu_approved","progress","execution","error","result","checkpoints"} and row[key] else row[key])
               for key in row.keys()}
        if isinstance(value.get("options"),dict): value["options"].pop("_runtime_config",None)
        if value.get("state") == "awaiting_terminology":
            value["next_action"] = "resolve_terminology"
        return value

    def cancel(self, job_id):
        with self._db() as db:
            row = db.execute("SELECT state,recording_id FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
            if not row: raise KeyError(job_id)
            previous=row["state"]
            if row["state"] == "queued":
                db.execute("UPDATE jobs SET state='cancelled',cancel_requested=1,updated_at=? WHERE job_id=?", (_now(),job_id))
            elif row["state"] in {"running","awaiting_cpu_approval","awaiting_terminology"}:
                db.execute("UPDATE jobs SET cancel_requested=1,state=CASE WHEN state IN ('awaiting_cpu_approval','awaiting_terminology') THEN 'cancelled' ELSE state END,updated_at=? WHERE job_id=?", (_now(),job_id))
        if previous in {"queued","awaiting_cpu_approval","awaiting_terminology"}:
            _update_manifest_job(self.root,row["recording_id"],job_id,"cancelled",clear_waiting=True)
        return self.get(job_id)

    def resume(self, job_id):
        with self._db() as db:
            selected = db.execute("SELECT recording_id FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
        if not selected:
            raise KeyError(job_id)
        with self._recording_submission_guard(selected["recording_id"]):
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT state FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
                if not row: raise KeyError(job_id)
                if row["state"] not in {"failed","cancelled","awaiting_terminology"}: raise ValueError("Only failed, cancelled, or terminology-waiting jobs can be resumed")
                db.execute("UPDATE jobs SET state='queued',cancel_requested=0,error=NULL,updated_at=? WHERE job_id=?", (_now(),job_id))
        self._ensure_worker()
        return self.get(job_id)

    def approve_cpu(self, job_id, stage, approved):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,stage,cpu_approved,error,recording_id FROM jobs WHERE job_id=?", (str(job_id),)).fetchone()
            if not row: raise KeyError(job_id)
            if row["state"] != "awaiting_cpu_approval" or row["stage"] != stage:
                raise ValueError("CPU consent only applies to the currently waiting stage")
            if approved:
                choices = set(json.loads(row["cpu_approved"] or "[]")); choices.add(stage)
                db.execute("UPDATE jobs SET state='queued',cpu_approved=?,error=NULL,updated_at=? WHERE job_id=?", (_json(sorted(choices)),_now(),job_id))
            else:
                cause = json.loads(row["error"] or "{}")
                denied = {"code":"cpu_fallback_denied", "details":"CPU fallback was not approved.", "cause":cause,
                          "stage":row["stage"], "recording_id":cause.get("recording_id", row["recording_id"]), "retryable":True}
                denied["next_action"] = _failure_next_action(cause)
                db.execute("UPDATE jobs SET state='failed',error=?,updated_at=? WHERE job_id=?", (_json(denied),_now(),job_id))
            recording=db.execute("SELECT recording_id FROM jobs WHERE job_id=?",(job_id,)).fetchone()[0]
        if not approved:
            _update_manifest_job(self.root,recording,job_id,"failed",denied,clear_waiting=True)
        if approved: self._ensure_worker()
        return self.get(job_id)

    def summary_published(self, recording_id, transcript_revision):
        """Close technical jobs waiting on a summary for this transcript revision."""
        with self._db() as db:
            rows=db.execute("SELECT job_id,result FROM jobs WHERE recording_id=? AND state='awaiting_summary'",(str(recording_id),)).fetchall()
            completed=[row["job_id"] for row in rows if (json.loads(row["result"] or "{}").get("transcript_revision")==int(transcript_revision))]
            for job_id in completed:
                db.execute("UPDATE jobs SET state='completed',stage='complete',updated_at=?,error=NULL WHERE job_id=?",(_now(),job_id))
        for job_id in completed:
            _update_manifest_job(self.root,recording_id,job_id,"completed")
        return self.list_jobs()


def _worker_loop(root):
    manager = JobManager(root,suppress_config_env=True)
    with _coordinator_lock(manager.lock_path):
        with manager._db() as db:
            db.execute("UPDATE coordinator SET state='running',pid=?,pid_created=?,heartbeat=?,launch_mode=COALESCE(launch_mode,'unknown') WHERE id=1",
                       (os.getpid(),_process_created(os.getpid()),_now()))
        while True:
            with manager._db() as db:
                db.execute("BEGIN IMMEDIATE")
                job = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created_at LIMIT 1").fetchone()
                if job is None:
                    db.execute("UPDATE coordinator SET state='idle',pid=NULL,pid_created=NULL,heartbeat=?,launch_mode=launch_mode WHERE id=1", (_now(),))
                    return
                db.execute("UPDATE jobs SET state='running',pid=?,pid_created=?,stage='starting',heartbeat=?,updated_at=?,launch_mode=(SELECT launch_mode FROM coordinator WHERE id=1) WHERE job_id=?",
                           (os.getpid(),_process_created(os.getpid()),_now(),_now(),job["job_id"]))
            _run_job(manager, job["job_id"])


def _deep_merge(base, patch):
    merged=dict(base) if isinstance(base,dict) else {}
    for key,value in patch.items():
        if isinstance(value,dict) and isinstance(merged.get(key),dict):
            merged[key]=_deep_merge(merged[key],value)
        else:
            merged[key]=value
    return merged


def _persist_setup_patch(root, runtime_config, patch):
    config_file=runtime_config.get("config_file") if isinstance(runtime_config,dict) else None
    target=Path(config_file).expanduser().resolve() if config_file else Path(root).resolve()/"settings.json"
    if target.is_file():
        try: base=json.loads(target.read_text(encoding="utf-8"))
        except (OSError,ValueError) as exc: raise ValueError(f"Could not read configuration for model setup: {exc}") from exc
        if not isinstance(base,dict): raise ValueError("Configuration file must contain a JSON object")
    else:
        base=(runtime_config.get("values",{}) if isinstance(runtime_config,dict) else {})
    asr_patch=(patch.get("roles",{}) if isinstance(patch,dict) else {}).get("asr",{})
    old_asr=(base.get("roles",{}) if isinstance(base,dict) else {}).get("asr",{})
    if isinstance(asr_patch,dict) and asr_patch.get("profile")=="gigaam" and isinstance(old_asr,dict) and old_asr.get("profile") not in (None,"gigaam"):
        clean=dict(base)
        clean_roles=dict(clean.get("roles",{})); clean_roles.pop("asr",None); clean["roles"]=clean_roles
        clean.pop("runtime_pythons",None)
        base=clean
    merged=_deep_merge(base,patch)
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("w",encoding="utf-8",newline="\n") as stream:
            json.dump(merged,stream,ensure_ascii=False,indent=2); stream.write("\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temp,target)
    finally:
        if temp.exists(): temp.unlink()
    return target


def _run_model_setup(manager, options, runtime_config, progress, cancelled=None):
    from .config import resolve_config
    from .models.setup import prepare_setup
    from .pipeline import PipelineFailure
    def report(event):
        if cancelled and cancelled():
            raise PipelineFailure("model_setup",{"code":"cancelled","details":"Model setup cancellation requested."})
        progress(event)
    values=runtime_config.get("values",{}) if isinstance(runtime_config,dict) else {}
    config=resolve_config(manager.root,None,values)
    if cancelled and cancelled():
        raise PipelineFailure("model_setup",{"code":"cancelled","details":"Model setup cancellation requested."})
    result=prepare_setup(config,options.get("profiles"),options.get("backend"),progress=report)
    if cancelled and cancelled():
        raise PipelineFailure("model_setup",{"code":"cancelled","details":"Model setup cancellation requested."})
    patch=result.get("config_patch")
    if not isinstance(patch,dict):
        raise ValueError("Model setup returned no configuration patch")
    result["config_file"]=str(_persist_setup_patch(manager.root,runtime_config,patch))
    return result


def _run_job(manager: JobManager, job_id):
    def cancel_check():
        with manager._db() as db:
            row=db.execute("SELECT cancel_requested FROM jobs WHERE job_id=?",(job_id,)).fetchone()
        return not row or bool(row[0])
    def progress(event):
        with manager._db() as db:
            row=db.execute("SELECT checkpoints FROM jobs WHERE job_id=?",(job_id,)).fetchone()
            paths=set(json.loads(row[0] or "[]")) if row else set()
            if event.get("checkpoint_path"): paths.add(event["checkpoint_path"])
            db.execute("UPDATE jobs SET stage=?,progress=?,checkpoints=?,heartbeat=?,updated_at=? WHERE job_id=?",
                       (event.get("phase") or event.get("stage") or "running",_json(event),_json(sorted(paths)),_now(),_now(),job_id))
            db.execute("UPDATE coordinator SET heartbeat=? WHERE id=1",(_now(),))
        print(_json({"job_id":job_id,"progress":event}),file=sys.stderr,flush=True)
    with manager._db() as db:
        row=db.execute("SELECT * FROM jobs WHERE job_id=?",(job_id,)).fetchone()
        options=json.loads(row["options"]); approved=json.loads(row["cpu_approved"] or "[]")
        stored=json.loads(db.execute("SELECT value FROM settings WHERE key='config'").fetchone()[0] or "{}")
    runtime_config=options.get("_runtime_config") or stored
    archive=None
    try:
        if options.get("kind") not in {"model_setup", "media_preparation"}:
            from .archive import RecordingArchive
            archive=RecordingArchive(manager.root); manifest=archive.get(row["recording_id"])
            stages=dict(manifest.get("stages",{})); stages["job"]={"status":"active","job_id":job_id}
            archive.update(row["recording_id"],stages=stages)
    except Exception:
        archive=None
    options["cpu_approved_stages"]=approved
    try:
        if options.get("kind")=="model_setup":
            result=_run_model_setup(manager,options,runtime_config,progress,cancel_check)
            state="completed" if result.get("status")=="ready" else "failed"
            error=None if state=="completed" else {"code":"model_setup_incomplete","details":"One or more selected model assets or runtimes still need setup."}
            with manager._db() as db:
                db.execute("UPDATE jobs SET state=?,stage='complete',result=?,execution=?,error=?,heartbeat=?,updated_at=?,pid=NULL,pid_created=NULL WHERE job_id=?",
                           (state,_json(result),_json(result.get("roles",{})),_json(error) if error else None,_now(),_now(),job_id))
            return
        if options.get("kind") == "media_preparation":
            from .pipeline import prepare_recording
            pipeline_options = dict(options.get("pipeline_options") or {})
            pipeline_options["cpu_approved_stages"] = approved
            pipeline_options["_preparation_cache_root"] = str(manager.root)
            pipeline_options["_preliminary_asr"] = True
            if runtime_config:
                pipeline_options["_runtime_config"] = runtime_config
            result = prepare_recording(options["staging_root"], options["recording_id"],
                                       pipeline_options, progress, cancel_check)
            result["preparation_id"] = options["preparation_id"]
            result_status = result.get("status") or "awaiting_summary"
            state = "completed" if result_status in {"awaiting_summary", "preliminary_ready"} else result_status
            if result_status == "awaiting_summary":
                _record_prepared_cache(manager.root, options, result)
            with manager._db() as db:
                db.execute("UPDATE jobs SET state=?,stage=?,result=?,execution=?,heartbeat=?,updated_at=?,pid=NULL,pid_created=NULL,error=NULL WHERE job_id=?",
                           (state, "complete" if state == "completed" else state,
                            _json(result),_json(result.get("execution",{})),_now(),_now(),job_id))
            _update_preparation_state(manager.root, options["preparation_id"], state, job_id)
            return
        test_adapter=stored.get("test_worker_adapter")
        if test_adapter:
            module, _, attr=test_adapter.partition(":")
            result=getattr(importlib.import_module(module),attr)(manager.root,row["recording_id"],options,progress,cancel_check)
        else:
            from .pipeline import prepare_recording
            result=prepare_recording(manager.root,row["recording_id"],options,progress,cancel_check)
        state=result.get("status","awaiting_summary")
        if state not in {"awaiting_summary","awaiting_terminology","completed"}: state="awaiting_summary"
        if archive:
            manifest=archive.get(row["recording_id"]); stages=dict(manifest.get("stages",{})); stages["job"]={"status":state,"job_id":job_id}
            manifest=archive.update(row["recording_id"],stages=stages)
            result["manifest"]=manifest
        with manager._db() as db:
            db.execute("UPDATE jobs SET state=?,stage=?,result=?,execution=?,heartbeat=?,updated_at=?,pid=NULL,pid_created=NULL,error=NULL WHERE job_id=?",
                       (state, "resolve_terminology" if state == "awaiting_terminology" else "complete",
                        _json(result),_json(result.get("execution",{})),_now(),_now(),job_id))
    except Exception as exc:
        from .pipeline import CPUApprovalRequired, PipelineFailure
        if isinstance(exc,CPUApprovalRequired):
            state="awaiting_cpu_approval"; stage=exc.stage; err={**exc.error,"stage":exc.stage}
            err.setdefault("recording_id", options.get("recording_id", row["recording_id"]))
            err.setdefault("retryable", True)
            action = _failure_next_action(err)
            if action: err["next_action"] = action
        elif isinstance(exc,PipelineFailure):
            state="cancelled" if exc.error.get("code")=="cancelled" else "failed"; stage=exc.stage; err=dict(exc.error)
            err.setdefault("recording_id", options.get("recording_id", row["recording_id"]))
            err.setdefault("stage", stage)
            err.setdefault("retryable", state != "cancelled")
            action = _failure_next_action(err)
            if action: err["next_action"] = action
        else:
            state="cancelled" if cancel_check() else "failed"; stage="worker"; err={"code":"worker_exception","details":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()[-3000:], "recording_id":row["recording_id"],"stage":"worker", "retryable":not cancel_check()}
        if state == "cancelled":
            err = {**err, "code": "cancelled", "recording_id": row["recording_id"], "stage": stage, "retryable": False}
        with manager._db() as db:
            db.execute("UPDATE jobs SET state=?,stage=?,error=?,heartbeat=?,updated_at=?,pid=NULL,pid_created=NULL WHERE job_id=?",
                       (state,stage,_json(err),_now(),_now(),job_id))
        if options.get("kind") == "media_preparation":
            _update_preparation_state(manager.root, options.get("preparation_id"), state, job_id, err)
        if archive and state == "awaiting_cpu_approval":
            _update_manifest_job(manager.root,row["recording_id"],job_id,state,err)
        elif archive:
            manifest=archive.get(row["recording_id"]); stages=dict(manifest.get("stages",{}))
            for name,value in list(stages.items()):
                if isinstance(value,dict) and value.get("status")=="active":
                    stages[name]={"status":"cancelled" if state=="cancelled" else "failed","error":err}
            stages["job"]={"status":state,"job_id":job_id,"error":err}
            archive.update(row["recording_id"],stages=stages)


def _update_preparation_state(root, preparation_id, state, job_id, error=None):
    if not preparation_id:
        return
    from .archive import _atomic, _read
    path = Path(root) / ".preparations" / str(preparation_id) / "preparation.json"
    value = _read(path, {})
    if value.get("preparation_id") != preparation_id:
        return
    value.update(status=state, job_id=job_id)
    if error:
        value["error"] = error
    _atomic(path, value)


def _record_prepared_cache(root, options, result):
    """Index completed per-source packages for cross-request checkpoint reuse."""
    from .archive import RecordingArchive
    from .preparation import register_prepared_part
    staging_root = Path(options["staging_root"])
    staged = RecordingArchive(staging_root)
    root_path = Path(root)
    private = root_path / ".preparations" / options["preparation_id"]
    state_path = private / "preparation.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    pipeline_options = options.get("pipeline_options") or {}
    part_archive = staged.part_archive(state["recording_id"]) if len(state.get("recording_ids", [])) > 1 else staged
    for rid in state.get("recording_ids", []):
        try:
            part_archive.get(rid)
        except (KeyError, TypeError, ValueError):
            continue
        register_prepared_part(root_path, part_archive.root, rid, pipeline_options)


def main(argv=None):
    parser=argparse.ArgumentParser(prog="python -m video_transcribe.jobs")
    parser.add_argument("--worker",action="store_true"); parser.add_argument("--root",required=True)
    args=parser.parse_args(argv)
    if args.worker:
        log_path=Path(os.environ.get("VT_WORKER_LOG") or (Path(args.root)/"logs"/"worker.log"))
        log_path.parent.mkdir(parents=True,exist_ok=True)
        try:
            sys.stderr=open(log_path,"a",encoding="utf-8",buffering=1)
            sys.stdout=open(os.devnull,"w",encoding="utf-8")
        except OSError:
            pass
        _worker_loop(args.root); return 0
    parser.print_help(); return 2


if __name__ == "__main__": raise SystemExit(main())
