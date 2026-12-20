import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from video_transcribe.jobs import JobManager


def trusted_worker(root, recording_id, options, progress, cancelled):
    """Subprocess-only test adapter; production defaults to prepare_recording."""
    duration=float(options.get("sleep",0))
    end=time.monotonic()+duration
    while time.monotonic()<end:
        if cancelled(): raise RuntimeError("cancel requested")
        progress({"phase":"trusted_fixture","status":"running"})
        time.sleep(.04)
    return {"recording_id":recording_id,"status":"awaiting_summary","execution":{"worker_pid":os.getpid()}}


def test_jobs_persist_dedupe_and_cancel_queued(tmp_path):
    manager=JobManager(tmp_path)
    first=manager.submit("recording-a",{"x":1},start_worker=False)
    repeated=manager.submit("recording-a",{"x":1},start_worker=False)
    assert first["job_id"]==repeated["job_id"]
    assert manager.get(first["job_id"])["state"]=="queued"
    cancelled=manager.cancel(first["job_id"])
    assert cancelled["state"]=="cancelled"
    reopened=JobManager(tmp_path)
    assert reopened.get(first["job_id"])["options"]=={"x":1}
    next_job=reopened.submit("recording-a",{"x":2},start_worker=False)
    assert next_job["job_id"]!=first["job_id"]


def test_cpu_approval_is_stage_specific_and_persisted(tmp_path,monkeypatch):
    manager=JobManager(tmp_path); job=manager.submit("r",start_worker=False)
    with manager._db() as db:
        db.execute("UPDATE jobs SET state='awaiting_cpu_approval',stage='diarization',error=? WHERE job_id=?",(json.dumps({"code":"device_unavailable"}),job["job_id"]))
    with pytest.raises(ValueError): manager.approve_cpu(job["job_id"],"asr",True)
    monkeypatch.setattr(manager,"_ensure_worker",lambda:None)
    approved=manager.approve_cpu(job["job_id"],"diarization",True)
    assert approved["state"]=="queued" and approved["cpu_approved"]==["diarization"]
    with manager._db() as db: db.execute("UPDATE jobs SET state='awaiting_cpu_approval',stage='asr',error=? WHERE job_id=?",(json.dumps({"code":"gpu_unavailable","details":"GPU failed"}),job["job_id"]))
    denied=manager.approve_cpu(job["job_id"],"asr",False)
    assert denied["state"]=="failed" and denied["error"]["code"]=="cpu_fallback_denied"
    assert denied["error"]["cause"]["code"]=="gpu_unavailable"
    assert "not approved" in denied["error"]["details"]


def test_detached_worker_continues_after_submitter_process_exits(tmp_path):
    root=tmp_path/"archive"; source_root=os.path.abspath(os.getcwd())
    adapter="test_agent_jobs:trusted_worker"
    child_script=("from video_transcribe.jobs import JobManager; import sys; "
                  "JobManager(sys.argv[1], {'test_worker_adapter':sys.argv[2]}).submit('recording-x', {'sleep':1.0}, start_worker=True)")
    env=os.environ.copy(); env["PYTHONPATH"]=os.pathsep.join([source_root,os.path.join(source_root,"tests")])
    completed=subprocess.run([sys.executable,"-c",child_script,str(root),adapter],cwd=tmp_path,env=env,timeout=10)
    assert completed.returncode==0
    manager=JobManager(root)
    deadline=time.monotonic()+15
    jobs=[]
    while time.monotonic()<deadline:
        jobs=manager.list_jobs()
        if jobs and jobs[0]["state"]=="awaiting_summary": break
        time.sleep(.1)
    assert jobs and jobs[0]["state"]=="awaiting_summary"
    assert jobs[0]["execution"]["worker_pid"]!=os.getpid()
    if os.name!="nt": assert jobs[0]["launch_mode"]=="posix_new_session"
    else: assert jobs[0]["launch_mode"]=="windows_shell_parent"
    assert not jobs[0].get("survival_verified",False)


def test_running_cancel_is_observed_by_worker(tmp_path):
    root=tmp_path/"archive"; manager=JobManager(root,{"test_worker_adapter":"test_agent_jobs:trusted_worker"})
    job=manager.submit("recording-y",{"sleep":10},start_worker=True)
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        state=manager.get(job["job_id"])
        if state["state"]=="running": break
        time.sleep(.05)
    manager.cancel(job["job_id"])
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        state=manager.get(job["job_id"])
        if state["state"]=="cancelled": break
        time.sleep(.05)
    assert state["state"]=="cancelled"


def test_job_freezes_configuration_and_dedupes_effective_runtime(tmp_path):
    root=tmp_path/"archive"
    config_a={"values":{"roles":{"asr":{"profile":"gigaam","model":"model-a"}},"model_dir":str(tmp_path/"models-a")}}
    config_b={"values":{"roles":{"asr":{"profile":"gigaam","model":"model-b"}},"model_dir":str(tmp_path/"models-b")}}
    manager_a=JobManager(root,config_a)
    first=manager_a.submit("recording-config",{},start_worker=False)
    manager_b=JobManager(root,config_b)
    second=manager_b.submit("recording-config",{},start_worker=False)
    assert first["job_id"]!=second["job_id"]
    with JobManager(root)._db() as db:
        frozen=json.loads(db.execute("SELECT options FROM jobs WHERE job_id=?",(first["job_id"],)).fetchone()[0])["_runtime_config"]
    assert frozen["values"]["roles"]["asr"]["model"]=="model-a"
    again=JobManager(root,config_a).submit("recording-config",{},start_worker=False)
    assert again["job_id"]==first["job_id"]


def test_summary_publication_completes_waiting_technical_job(tmp_path):
    manager=JobManager(tmp_path)
    job=manager.submit("r",start_worker=False)
    with manager._db() as db:
        db.execute("UPDATE jobs SET state='awaiting_summary',result=? WHERE job_id=?",(json.dumps({"transcript_revision":4}),job["job_id"]))
    manager.summary_published("r",4)
    assert manager.get(job["job_id"])["state"]=="completed"


def test_windows_liveness_probe_never_sends_console_signal(tmp_path,monkeypatch):
    import video_transcribe.jobs as jobs_module
    process=subprocess.Popen([sys.executable,"-c","import time; time.sleep(2)"])
    try:
        created=jobs_module._process_created(process.pid)
        if os.name=="nt":
            def forbidden(*args,**kwargs): raise AssertionError("os.kill must not be used for Windows liveness")
            monkeypatch.setattr(jobs_module.os,"kill",forbidden)
        for _ in range(5):
            assert jobs_module._process_alive(process.pid,created)
            assert process.poll() is None
            time.sleep(.05)
    finally:
        process.terminate(); process.wait(timeout=5)


def test_coordinator_uses_runtime_entry_and_scrubs_host_python_paths(tmp_path,monkeypatch):
    import video_transcribe.processes as process_module
    fake_host=tmp_path/"host-shadow"; fake_host.mkdir()
    (fake_host/"numpy.py").write_text("HOST_SHADOW = True\n",encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH",str(fake_host))
    manager=JobManager(tmp_path/"archive",{"test_worker_adapter":"test_agent_jobs:trusted_worker"})
    manager.submit("runtime-isolation",{},start_worker=False)
    observed={}
    def fake_spawn(args,*,cwd,env):
        observed.update(args=args,cwd=cwd,env=env)
        return process_module.WorkerProcess(os.getpid(),"test_runtime_entry")
    monkeypatch.setattr(process_module,"spawn_worker",fake_spawn)
    manager._ensure_worker()
    assert observed["args"][1].endswith(os.path.join("utils","runtime_entry.py"))
    assert observed["args"][2:]==["video_transcribe.jobs","--worker","--root",str(manager.root)]
    assert observed["env"]["PYTHONPATH"]==str(Path(__file__).resolve().parents[1]/"tests")
    assert "host-shadow" not in observed["env"]["PYTHONPATH"]
    assert "PYTHONHOME" not in observed["env"]


@pytest.mark.parametrize("child_state", ["running", "idle"])
def test_parent_launch_update_preserves_fast_child_coordinator_state(tmp_path,monkeypatch,child_state):
    import video_transcribe.processes as process_module
    manager=JobManager(tmp_path/"archive",{"test_worker_adapter":"test_agent_jobs:trusted_worker"})
    manager.submit("fast-child",{},start_worker=False)
    child_pid=os.getpid()+1
    child_pid_created=123.0
    child_mode="windows_shell_parent" if os.name=="nt" else "posix_new_session"

    def fast_spawn(args,*,cwd,env):
        with manager._db() as db:
            coordinator=db.execute("SELECT * FROM coordinator WHERE id=1").fetchone()
            assert coordinator["state"]=="launching"
            assert coordinator["launch_mode"]==child_mode
            db.execute("UPDATE coordinator SET state=?,pid=?,pid_created=?,heartbeat=?,launch_mode=? WHERE id=1",
                       (child_state,child_pid if child_state=="running" else None,
                        child_pid_created if child_state=="running" else None,
                        "child-heartbeat",child_mode))
        return process_module.WorkerProcess(child_pid,child_mode)

    monkeypatch.setattr(process_module,"spawn_worker",fast_spawn)
    manager._ensure_worker()

    with manager._db() as db:
        coordinator=db.execute("SELECT * FROM coordinator WHERE id=1").fetchone()
    assert coordinator["state"]==child_state
    assert coordinator["launch_mode"]==child_mode
    assert coordinator["heartbeat"]=="child-heartbeat"
    if child_state=="running":
        assert coordinator["pid"]==child_pid
        assert coordinator["pid_created"]==child_pid_created
    else:
        assert coordinator["pid"] is None
        assert coordinator["pid_created"] is None


def test_cancel_waiting_cpu_clears_active_manifest_markers_for_media_delete(tmp_path):
    from video_transcribe.archive import RecordingArchive
    root=tmp_path/"archive"; source=tmp_path/"call.wav"; source.write_bytes(b"audio")
    archive=RecordingArchive(root); manifest=archive.import_file(source); rid=manifest["recording_id"]
    manager=JobManager(root); job=manager.submit(rid,start_worker=False)
    archive.update(rid,stages={"asr":{"status":"awaiting_cpu_approval"},"job":{"status":"active","job_id":job["job_id"]}})
    with manager._db() as db:
        db.execute("UPDATE jobs SET state='awaiting_cpu_approval',stage='asr' WHERE job_id=?",(job["job_id"],))
    assert manager.cancel(job["job_id"])["state"]=="cancelled"
    assert archive.get(rid)["stages"]["job"]["status"]=="cancelled"
    archive.delete_media(rid)
    assert archive.get(rid)["media"]["present"] is False


def test_model_setup_job_persists_merged_config_without_recording_package(tmp_path,monkeypatch):
    root=tmp_path/"archive"; root.mkdir()
    settings=root/"settings.json"
    settings.write_text(json.dumps({"unrelated":{"keep":True},"roles":{"asr":{"profile":"gigaam","user_field":17},"custom":{"flag":True}}}),encoding="utf-8")
    config=__import__("video_transcribe.config",fromlist=["resolve_config"]).resolve_config(root)
    manager=JobManager(root,config)
    job=manager.submit("__models__",{"kind":"model_setup","profiles":["nemotron"]},start_worker=False)
    import video_transcribe.models.setup as setup_module
    def fake_prepare(config,profiles,backend,progress=None):
        return {"status":"ready","profiles":profiles,"roles":[{"profile":"nemotron","status":"ready"}],
                "config_patch":{"model_dir":str(tmp_path/"models"),"runtime_root":str(tmp_path/"runtimes"),
                                "roles":{"diarization":{"profile":"nemotron","weights":"pinned.gguf","executable":"nemo-speech"}}}}
    monkeypatch.setattr(setup_module,"prepare_setup",fake_prepare)
    import video_transcribe.jobs as jobs_module
    jobs_module._run_job(manager,job["job_id"])
    result=manager.get(job["job_id"])
    assert result["state"]=="completed" and result["result"]["config_file"]==str(settings)
    assert not (root/"meetings"/"__models__").exists()
    saved=json.loads(settings.read_text(encoding="utf-8"))
    assert saved["unrelated"]=={"keep":True}
    assert saved["roles"]["asr"]=={"profile":"gigaam","user_field":17}
    assert saved["roles"]["custom"]=={"flag":True}
    assert saved["roles"]["diarization"]["weights"]=="pinned.gguf"
    next_config=__import__("video_transcribe.config",fromlist=["resolve_config"]).resolve_config(root)
    next_job=JobManager(root,next_config).submit("next-recording",{},start_worker=False)
    with JobManager(root)._db() as db:
        snapshot=json.loads(db.execute("SELECT options FROM jobs WHERE job_id=?",(next_job["job_id"],)).fetchone()[0])["_runtime_config"]
    assert snapshot["values"]["roles"]["diarization"]["executable"]=="nemo-speech"


def test_gigaam_setup_patch_drops_obsolete_asr_runtime_configuration(tmp_path):
    from video_transcribe.jobs import _persist_setup_patch
    root = tmp_path / "archive"
    settings = root / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({
        "roles": {"asr": {"profile": "retired", "weights": "old.gguf"},
                  "diarization": {"profile": "nemotron"}},
        "runtime_pythons": {"transcribe": "old/python.exe", "auxiliary": "old/aux.exe"},
        "keep": True,
    }), encoding="utf-8")
    _persist_setup_patch(root, {"config_file": str(settings)}, {
        "roles": {"asr": {"profile": "gigaam", "weights": "gigaam-v4-ctc"}},
    })
    saved = json.loads(settings.read_text(encoding="utf-8"))
    assert saved["roles"]["asr"] == {"profile": "gigaam", "weights": "gigaam-v4-ctc"}
    assert "runtime_pythons" not in saved
    assert saved["keep"] is True


def test_cancelled_model_setup_does_not_persist_config_or_complete(tmp_path,monkeypatch):
    root=tmp_path/"archive"; manager=JobManager(root,{"values":{"model_dir":str(tmp_path/"models")}})
    job=manager.submit("__models__",{"kind":"model_setup","profiles":["e5"]},start_worker=False)
    with manager._db() as db:
        db.execute("UPDATE jobs SET state='running',cancel_requested=1 WHERE job_id=?",(job["job_id"],))
    import video_transcribe.models.setup as setup_module
    def fake_prepare(config,profiles,backend,progress=None):
        progress({"phase":"assets"})
        return {"status":"ready","config_patch":{"roles":{"semantic_search":{"ready":True}}}}
    monkeypatch.setattr(setup_module,"prepare_setup",fake_prepare)
    import video_transcribe.jobs as jobs_module
    jobs_module._run_job(manager,job["job_id"])
    assert manager.get(job["job_id"])["state"]=="cancelled"
    assert not (root/"settings.json").exists()
    assert not (root/"meetings"/"__models__").exists()


def test_detached_worker_uses_frozen_job_config_if_env_file_is_deleted(tmp_path,monkeypatch):
    root=tmp_path/"archive"; config_file=tmp_path/"trusted.json"
    config_file.write_text(json.dumps({"roles":{"asr":{"profile":"gigaam"}}}),encoding="utf-8")
    manager=JobManager(root,{"config_file":str(config_file),"values":{"roles":{"asr":{"profile":"gigaam"}}},
                            "test_worker_adapter":"test_agent_jobs:trusted_worker"})
    job=manager.submit("recording-frozen-config",{"sleep":.2},start_worker=False)
    config_file.unlink()
    monkeypatch.setenv("VT_CONFIG_FILE",str(config_file))
    manager._ensure_worker()
    deadline=time.monotonic()+15
    state=None
    while time.monotonic()<deadline:
        state=manager.get(job["job_id"])
        if state["state"]=="awaiting_summary": break
        time.sleep(.1)
    assert state and state["state"]=="awaiting_summary"
