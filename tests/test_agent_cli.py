import json
import os
import subprocess
import sys

from video_transcribe.archive import RecordingArchive


def _cli(cwd, root, *args):
    env=os.environ.copy()
    package_root=os.path.abspath(os.getcwd())
    env["PYTHONPATH"]=package_root+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    result=subprocess.run([sys.executable,"-m","video_transcribe","--root",str(root),*args],cwd=cwd,env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode==0, result.stderr+result.stdout
    return json.loads(result.stdout)


def test_cli_json_works_outside_repo_and_date_summary_refresh_search(tmp_path):
    root=tmp_path/"archive"; elsewhere=tmp_path/"elsewhere"; elsewhere.mkdir()
    source=tmp_path/"call.wav"; source.write_bytes(b"cli audio")
    job=_cli(elsewhere,root,"prepare",str(source),"--no-worker")
    rid=job["recording_id"]
    archive=RecordingArchive(root)
    archive.write_transcript(rid,[{"id":"s1","start":4,"end":6,"text":"rare CLI phrase"}])
    summary=_cli(elsewhere,root,"summary",rid,"--text","Navigation summary","--transcript-revision","1","--coverage-complete")
    assert summary["stages"]["summary"]["status"]=="ready"
    date=_cli(elsewhere,root,"date",rid,"2026-11-12","--confirmed")
    assert date["date"]["confirmed"]=="2026-11-12"
    search=_cli(elsewhere,root,"search","rare","--mode","text")
    assert search["results"][0]["recording_id"]==rid
    bounded=_cli(elsewhere,root,"search","rare","--mode","text","--date-from","2026-01-01","--undated")
    assert bounded["results"]==[]
    listing=_cli(elsewhere,root,"list")
    assert listing["recordings"][0]["date"]=="2026-11-12"
    cleared=_cli(elsewhere,root,"date",rid,"--clear")
    assert cleared["date"]["status"]=="unknown"
    transcript=_cli(elsewhere,root,"read-transcript",rid,"--start","4","--end","6")
    assert transcript["complete"] is True and transcript["transcript_revision"]==1
    doctor=_cli(elsewhere,root,"doctor")
    assert doctor["root_writable"] is True


def test_cli_media_deletion_requires_explicit_confirmation(tmp_path):
    root=tmp_path/"archive"; source=tmp_path/"a.wav"; source.write_bytes(b"audio")
    ready=_cli(tmp_path,root,"prepare",str(source),"--no-worker")
    rid=ready["recording_id"]
    result=_cli(tmp_path,root,"delete-media",rid,"--confirm")
    assert result["media"]["present"] is False


def test_cli_model_setup_check_is_read_only_plan(tmp_path,monkeypatch):
    monkeypatch.delenv("VT_MODEL_ROOT",raising=False)
    monkeypatch.delenv("VT_CONFIG_FILE",raising=False)
    root=tmp_path/"archive"
    plan=_cli(tmp_path,root,"setup-models","--check","--profiles","e5")
    assert plan["profiles"]==["e5"]
    assert plan["state_paths"]["model_dir"]==str(root/"models")
    assert not (root/"models"/"multilingual-e5-small").exists()


def test_cli_prepare_reuses_existing_transcript_for_summary_handoff(tmp_path):
    root=tmp_path/"archive"; source=tmp_path/"legacy.wav"; source.write_bytes(b"existing transcript")
    archive=RecordingArchive(root); manifest=archive.import_file(source)
    archive.write_transcript(manifest["recording_id"],[{"id":"s","start":2,"end":4,"text":"retained text"}])
    result=_cli(tmp_path,root,"prepare",str(source))
    assert result["recording_id"]==manifest["recording_id"]
    assert result["job"] is None and result["next_actions"]==["read_transcript","publish_summary"]
    with __import__("sqlite3").connect(root/"jobs.sqlite3") as db:
        assert db.execute("select count(*) from jobs").fetchone()[0]==0
    rerun=_cli(tmp_path,root,"prepare",str(source),"--reprocess","--no-worker")
    assert rerun["state"]=="queued"


def test_cli_stdout_and_summary_stdin_are_strict_utf8(tmp_path):
    root=tmp_path/"archive"; source=tmp_path/"встреча 😀.wav"; source.write_bytes(b"audio")
    env=os.environ.copy()
    project_root=os.path.abspath(os.getcwd())
    env["PYTHONPATH"]=project_root+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    def run(*args,input_bytes=None):
        return subprocess.run([sys.executable,"-m","video_transcribe","--root",str(root),*args],
                              cwd=tmp_path,env=env,input=input_bytes,capture_output=True,timeout=20)
    prepared=run("prepare",str(source),"--no-worker")
    assert prepared.returncode==0,prepared.stderr.decode("utf-8","strict")
    preparation=json.loads(prepared.stdout.decode("utf-8","strict"))
    rid=preparation["recording_id"]
    archive=RecordingArchive(root)
    archive.write_transcript(rid,[{"id":"s","start":1,"end":2,"text":"Обсуждали церемонию 😀"}])
    found=run("search","церемонию","--mode","text")
    assert found.returncode==0
    result=json.loads(found.stdout.decode("utf-8","strict"))
    assert result["results"][0]["text"]=="Обсуждали церемонию 😀"
    summary_text="Итог встречи 😀"
    published=run("summary",rid,"--transcript-revision","1","--coverage-complete",
                  input_bytes=summary_text.encode("utf-8"))
    assert published.returncode==0,published.stderr.decode("utf-8","strict")
    summary=json.loads(published.stdout.decode("utf-8","strict"))
    assert summary["stages"]["summary"]["status"]=="ready"
    assert (archive.directory(rid)/"summary.md").read_text(encoding="utf-8").strip()==summary_text
