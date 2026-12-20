import hashlib
import json

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.catalog import Catalog
from video_transcribe.pipeline import CPUApprovalRequired, prepare_recording


def _environment(tmp_path, kind="audio", runners=None, media_overrides=None):
    source=tmp_path/"original.mp4"; source.write_bytes(b"caller-original")
    archive=RecordingArchive(tmp_path/"archive"); manifest=archive.import_file(source,title="Pipeline")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    calls=[]; media_calls=[]
    def probe(path):
        media_calls.append(("probe",str(path)))
        return {"kind":kind,"duration_seconds":12,"width":320 if kind=="video" else None,"height":180 if kind=="video" else None,
                "date_candidates":[{"value":"2024-01-03T00:00:00Z","provenance":"mock embedded"}],"streams":[]}
    def prepare_audio(path,workdir,**kwargs):
        media_calls.append(("audio",str(path))); workdir=__import__('pathlib').Path(workdir); workdir.mkdir(parents=True,exist_ok=True)
        wav=workdir/"normalized.wav"; wav.write_bytes(b"normalized")
        return {"path":str(wav),"duration_seconds":12,"timeline_origin_seconds":0,"audio_offset_seconds":2}
    def extract_frames(path,outdir,**kwargs):
        media_calls.append(("frames",str(path))); from pathlib import Path
        folder=Path(outdir); (folder/"frames").mkdir(exist_ok=True); (folder/"frames"/"native.jpg").write_bytes(b"native-jpeg")
        value={"schema_version":1,"frames":[{"id":1,"start":2,"end":3,"path":"frames/native.jpg","width":320,"height":180,"reason":"change"}],"coverage":{"status":"available"}}
        (folder/"frames.json").write_text(json.dumps(value),encoding="utf-8")
        return {"frames":value["frames"],"coverage":value["coverage"],"status":"available"}
    def compress(path,outdir,**kwargs):
        media_calls.append(("compress",str(path))); from pathlib import Path
        target=Path(outdir)/"media"/"compact.mkv"; target.parent.mkdir(exist_ok=True); target.write_bytes(b"compact")
        return {"path":"media/compact.mkv","kind":kind,"duration_seconds":12,"size_bytes":7,"profile":{"container":"test"}}
    def runner(stage,source,workdir,options,*,input_data=None,progress=None,cancelled=None):
        calls.append((stage,dict(options),input_data))
        if runners: return runners(stage,source,workdir,options,input_data=input_data,progress=progress,cancelled=cancelled)
        if stage=="asr": return {"segments":[{"id":"s1","start":2,"end":3,"text":"words","speaker":None}],"language":"ru","duration_seconds":12,"execution":{"device":options["device"]}}
        segments=[dict(s) for s in input_data["segments"]]
        if stage=="diarization": segments[0]["speaker"]="speaker_1"
        elif options.get("profile") != "gigaam_e2e": segments[0]["text"]+="!"
        return {"segments":segments,"execution":{"device":options["device"]}}
    media={"probe_media":probe,"prepare_audio":prepare_audio,"extract_frames":extract_frames,"compress_media":compress}
    media.update(media_overrides or {})
    return archive,manifest,source,calls,media_calls,runner,media


def test_pipeline_stage_order_shared_timeline_pending_summary_and_catalog_visibility(tmp_path):
    archive,m,external,calls,mc,runner,media=_environment(tmp_path)
    original=external.read_bytes()
    result=prepare_recording(archive.root,m["recording_id"],{"language":"ru","threads":2},stage_runner=runner,media_ops=media)
    assert [c[0] for c in calls]==["asr","diarization","punctuation"]
    assert calls[0][1]["device"]=="gpu" and calls[0][1]["profile"]=="gigaam"
    assert calls[2][1]["profile"]=="gigaam_e2e"
    assert calls[0][1]["word_timestamps"] is True and calls[0][1]["language"]=="ru"
    assert calls[1][2]["segments"][0]["start"]==2
    assert calls[2][2]["segments"][0]["speaker"]=="speaker_1"
    assert [x[0] for x in mc]==["probe","audio","compress"]
    assert result["status"]=="awaiting_summary"
    current=archive.get(m["recording_id"]); folder=archive.directory(m["recording_id"])
    segment=json.loads((folder/"transcript.json").read_text())["segments"][0]
    assert (segment["start"],segment["end"],segment["speaker"],segment["text"])==(2,3,"speaker_1","words")
    assert current["stages"]["summary"]["status"]=="pending"
    assert (folder/"work"/"audio"/"normalized.wav").exists() is False
    assert external.read_bytes()==original
    assert Catalog(archive.root).search("words",mode="text")["results"][0]["recording_id"]==m["recording_id"]


def test_gigaam_builtin_punctuation_preserves_text_and_explicit_kontur_is_kept(tmp_path):
    from video_transcribe.models.adapters import create_adapter
    adapter=create_adapter("gigaam_e2e",{"model_id":"gigaam-v4-ctc","backend":"builtin"})
    text="Already punctuated!"
    result=adapter.run_stage("punctuation",None,None,{},input_data={"segments":[{"id":"u","text":text,"speaker":None}]})
    assert result["segments"][0]["text"]==text
    assert result["execution"]["effective"]["role"]=="asr_embedded_punctuation"

    archive,m,*rest=_environment(tmp_path)
    source,calls,mc,runner,media=rest
    prepare_recording(archive.root,m["recording_id"],{"roles":{"punctuation":{"profile":"kontur_punctuation"}}},stage_runner=runner,media_ops=media)
    assert calls[0][1]["profile"]=="gigaam"
    assert calls[2][1]["profile"]=="kontur_punctuation"
    assert calls[2][2]["segments"][0]["text"]=="words"


def test_pipeline_reuses_completed_pipeline_without_revision_or_compression(tmp_path):
    archive,m,external,calls,mc,runner,media=_environment(tmp_path)
    first=prepare_recording(archive.root,m["recording_id"],{},stage_runner=runner,media_ops=media)
    revision=archive.get(m["recording_id"])["transcript_revision"]
    second=prepare_recording(archive.root,m["recording_id"],{},stage_runner=runner,media_ops=media)
    assert second["reused_completed_pipeline"] is True
    assert archive.get(m["recording_id"])["transcript_revision"]==revision
    assert len(calls)==3 and [x[0] for x in mc].count("compress")==1
    assert archive.get(m["recording_id"])["stages"]["compression"]["status"]=="ready"
    archive.delete_media(m["recording_id"])


def test_upstream_config_change_invalidates_downstream_and_word_timing(tmp_path):
    archive,m,source,calls,mc,runner,media=_environment(tmp_path)
    prepare_recording(archive.root,m["recording_id"],{"language":"ru"},stage_runner=runner,media_ops=media)
    prepare_recording(archive.root,m["recording_id"],{"language":"en"},stage_runner=runner,media_ops=media)
    assert [c[0] for c in calls]==["asr","diarization","punctuation"]*2
    # prepare_audio puts the first audio sample at its timeline position already.
    assert json.loads((archive.directory(m["recording_id"])/"transcript.json").read_text())["segments"][0]["start"]==2


def test_gpu_failure_waits_for_explicit_stage_consent(tmp_path):
    from video_transcribe.models import StageUnavailable
    archive,m,*rest=_environment(tmp_path)
    source,calls,mc,base_runner,media=rest
    observed=[]
    def runner(stage,source,workdir,options,**kwargs):
        observed.append((stage,options["device"]))
        if stage=="asr" and options["device"]=="gpu":
            raise StageUnavailable(stage,"device_unavailable","GPU missing",cpu_approval_required=True)
        return base_runner(stage,source,workdir,options,**kwargs)
    with pytest.raises(CPUApprovalRequired) as caught:
        prepare_recording(archive.root,m["recording_id"],{},stage_runner=runner,media_ops=media)
    assert caught.value.stage=="asr" and observed==[("asr","gpu")]
    result=prepare_recording(archive.root,m["recording_id"],{"cpu_approved_stages":["asr"]},stage_runner=runner,media_ops=media)
    assert observed[:2]==[("asr","gpu"),("asr","cpu")]
    assert all(device=="gpu" for stage,device in observed if stage!="asr")
    assert result["status"]=="awaiting_summary"


def test_job_runtime_configuration_reaches_model_adapter(tmp_path,monkeypatch):
    archive,m,source,calls,mc,base_runner,media=_environment(tmp_path)
    observed=[]
    def runner(stage,source,workdir,options,**kwargs):
        observed.append((stage,options["profile"],options["model_root"],options.get("profile_overrides")))
        return base_runner(stage,source,workdir,options,**kwargs)
    snapshot={"config_file":None,"model_dir":str(tmp_path/"frozen-models"),"cache_dir":str(tmp_path/"frozen-cache"),
              "values":{"model_dir":str(tmp_path/"frozen-models"),"cache_dir":str(tmp_path/"frozen-cache"),
                        "runtime_root":str(tmp_path/"frozen-runtimes"),
                        "roles":{"asr":{"profile":"gigaam","model":"test-asr"},
                                 "diarization":{"profile":"nemotron","weights":"pinned-nemo.gguf","executable":"nemo-speech","wespeaker_enabled":False}}}}
    prepare_recording(archive.root,m["recording_id"],{"_runtime_config":snapshot},stage_runner=runner,media_ops=media)
    assert observed[0][:3]==("asr","gigaam",str(tmp_path/"frozen-models"))
    assert observed[1][3]=={"weights":"pinned-nemo.gguf","executable":"nemo-speech"}
    import video_transcribe.models.registry as registry
    resolved=[]
    def fake_call(profile,stage,source,workdir,options,input_data,progress,cancelled):
        resolved.append(profile)
        return {"segments":input_data["segments"],"execution":{}}
    monkeypatch.setattr(registry,"_call_adapter",fake_call)
    stage_options={"profile":"nemotron","device":"gpu","backend":"vulkan","profile_overrides":observed[1][3],
                   "model_config":snapshot["values"],"model_root":snapshot["model_dir"],"runtime_root":snapshot["values"]["runtime_root"]}
    registry.run_stage("diarization","source","work",stage_options,input_data={"segments":[{"id":"s","start":1,"end":2,"text":"x"}]})
    assert resolved[0]["weights"]=="pinned-nemo.gguf" and resolved[0]["executable"]=="nemo-speech"


def test_queued_file_configuration_is_frozen_after_source_file_changes(tmp_path,monkeypatch):
    from video_transcribe.config import resolve_config
    from video_transcribe.jobs import JobManager
    config_file=tmp_path/"trusted.json"
    model_root=tmp_path/"models-original"
    config_file.write_text(json.dumps({"model_dir":str(model_root),"roles":{"asr":{"profile":"gigaam","weights":"weights-original.gguf"},"diarization":{"wespeaker_enabled":False}}}),encoding="utf-8")
    archive,m,source,calls,mc,base_runner,media=_environment(tmp_path)
    job=JobManager(archive.root,resolve_config(archive.root,config_file)).submit(m["recording_id"],{},start_worker=False)
    with JobManager(archive.root)._db() as db:
        captured=json.loads(db.execute("SELECT options FROM jobs WHERE job_id=?",(job["job_id"],)).fetchone()[0])
    config_file.write_text(json.dumps({"model_dir":str(tmp_path/"models-new"),"roles":{"asr":{"profile":"gigaam","weights":"weights-new"},"diarization":{"wespeaker_enabled":False}}}),encoding="utf-8")
    config_file.unlink()
    monkeypatch.setenv("VT_CONFIG_FILE",str(config_file))
    observed=[]
    def runner(stage,source,workdir,options,**kwargs):
        observed.append((stage,options["profile"],options.get("weights"),options["model_root"]))
        return base_runner(stage,source,workdir,options,**kwargs)
    prepare_recording(archive.root,m["recording_id"],captured,stage_runner=runner,media_ops=media)
    assert observed[0]==("asr","gigaam","weights-original.gguf",str(model_root))


def test_video_frames_checkpoint_survives_failure_after_compact_publish(tmp_path,monkeypatch):
    archive,m,source,calls,mc,runner,media=_environment(tmp_path,kind="video")
    original_rebuild=Catalog.rebuild
    def fail_once(self,**kwargs):
        raise RuntimeError("crash after media publish")
    monkeypatch.setattr(Catalog,"rebuild",fail_once)
    with pytest.raises(RuntimeError,match="crash after"):
        prepare_recording(archive.root,m["recording_id"],{},stage_runner=runner,media_ops=media)
    folder=archive.directory(m["recording_id"]); frame_hash=hashlib.sha256((folder/"frames"/"native.jpg").read_bytes()).hexdigest()
    revision=archive.get(m["recording_id"])["transcript_revision"]
    monkeypatch.setattr(Catalog,"rebuild",original_rebuild)
    result=prepare_recording(archive.root,m["recording_id"],{},stage_runner=runner,media_ops=media)
    assert result["reused_completed_pipeline"] is True
    assert hashlib.sha256((folder/"frames"/"native.jpg").read_bytes()).hexdigest()==frame_hash
    assert archive.get(m["recording_id"])["transcript_revision"]==revision
    assert [x[0] for x in mc].count("frames")==1 and [x[0] for x in mc].count("compress")==1
