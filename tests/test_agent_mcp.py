import asyncio
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from video_transcribe.archive import RecordingArchive


def test_real_stdio_mcp_reads_jpeg_and_mutations_refresh_catalog(tmp_path):
    pytest.importorskip("mcp")
    from PIL import Image
    from io import BytesIO
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    root=tmp_path/"archive"; source=tmp_path/"video.mp4"; source.write_bytes(b"video bytes")
    archive=RecordingArchive(root); manifest=archive.import_file(source,title="Meeting")
    rid=manifest["recording_id"]
    archive.write_transcript(rid,[{"id":"s1","start":4,"end":6,"text":"evidence phrase"}])
    folder=archive.directory(rid); (folder/"frames").mkdir()
    stream=BytesIO(); Image.new("RGB",(24,18),(20,120,210)).save(stream,format="JPEG")
    (folder/"frames"/"frame.jpg").write_bytes(stream.getvalue())
    (folder/"frames.json").write_text(json.dumps({"frames":[{"id":1,"start":4,"end":6,"path":"frames/frame.jpg","width":24,"height":18,"reason":"change"}]}),encoding="utf-8")
    project_root=Path(__file__).resolve().parents[1]
    env=os.environ.copy(); env["PYTHONPATH"]=str(project_root)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    params=StdioServerParameters(command=sys.executable,args=["-m","video_transcribe.mcp","--root",str(root)],env=env,cwd=str(tmp_path))

    async def exercise():
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                tools=await session.list_tools()
                names={tool.name for tool in tools.tools}
                assert {"prepare_recording","search_recordings","get_frames","publish_summary","confirm_recording_date","delete_recording_media","model_setup_status","prepare_models"}.issubset(names)
                frames=await session.call_tool("get_frames",{"recording_id":rid,"limit":1})
                image=next(item for item in frames.content if item.type=="image")
                decoded=base64.b64decode(image.data)
                assert decoded.startswith(b"\xff\xd8") and len(decoded)>100
                transcript=await session.call_tool("read_transcript",{"recording_id":rid,"start":4,"end":6,"limit":10})
                assert "evidence phrase" in transcript.content[0].text
                summary=await session.call_tool("publish_summary",{"recording_id":rid,"text":"Budget decisions","transcript_revision":1,"coverage_complete":True})
                assert '"ready"' in summary.content[0].text
                dated=await session.call_tool("confirm_recording_date",{"recording_id":rid,"date":"2026-11-12","confirmed":True})
                assert "2026-11-12" in dated.content[0].text
                search=await session.call_tool("search_recordings",{"query":"Budget","mode":"text"})
                assert rid in search.content[0].text
                status=await session.call_tool("archive_status",{})
                assert "recordings" in status.content[0].text
                first_counts=json.loads(status.content[0].text)["catalog"]
                repeated=await session.call_tool("archive_status",{})
                second_counts=json.loads(repeated.content[0].text)["catalog"]
                assert first_counts["segments"]==second_counts["segments"]==1
                assert second_counts["updated_segments"]==0
                rejected=await session.call_tool("delete_recording_media",{"recording_id":rid,"confirmed":False})
                assert rejected.isError is True
                deleted=await session.call_tool("delete_recording_media",{"recording_id":rid,"confirmed":True})
                assert '"present": false' in deleted.content[0].text
                assert not archive.get(rid)["media"]["present"]
                with __import__("sqlite3").connect(root/"jobs.sqlite3") as db:
                    assert db.execute("select count(*) from jobs").fetchone()[0]==0
    asyncio.run(exercise())


def test_mcp_creation_is_actionable_without_sdk(tmp_path,monkeypatch):
    import builtins
    from video_transcribe import mcp as archive_mcp
    original_import=builtins.__import__
    def without_mcp_server(name,*args,**kwargs):
        if name=="mcp.server.fastmcp": raise ImportError("MCP server unavailable")
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,"__import__",without_mcp_server)
    with pytest.raises(RuntimeError,match="requires the 'mcp'"):
        archive_mcp.create_server(tmp_path)


def test_detached_mcp_worker_survives_client_exit(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    from video_transcribe.jobs import JobManager
    root=tmp_path/"archive"; source=tmp_path/"survive.wav"; source.write_bytes(b"worker survival payload")
    archive=RecordingArchive(root); manifest=archive.import_file(source)
    rid=manifest["recording_id"]
    archive.write_transcript(rid,[{"id":"s","start":1,"end":2,"text":"retained transcript"}])
    archive.write_summary(rid,"Already ready",1,True)
    config=tmp_path/"trusted.json"
    config.write_text(json.dumps({"test_worker_adapter":"test_agent_jobs:trusted_worker"}),encoding="utf-8")
    project_root=Path(__file__).resolve().parents[1]
    env=os.environ.copy(); env["PYTHONPATH"]=str(project_root)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    params=StdioServerParameters(command=sys.executable,args=["-m","video_transcribe.mcp","--root",str(root),"--config",str(config)],env=env,cwd=str(tmp_path))

    async def submit_then_close():
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                response=await session.call_tool("prepare_recording",{"recording_id":rid,"options":{"reprocess":True,"sleep":1.0}})
                return json.loads(response.content[0].text)["job"]["job_id"]
    job_id=asyncio.run(submit_then_close())
    manager=JobManager(root,{"config_file":str(config)})
    deadline=time.monotonic()+15
    state=None
    while time.monotonic()<deadline:
        state=manager.get(job_id)
        if state["state"]=="awaiting_summary": break
        time.sleep(.1)
    assert state and state["state"]=="awaiting_summary",state
    assert state["execution"]["worker_pid"]!=os.getpid()
    assert archive.get(rid)["stages"]["summary"]["status"]=="ready"
    if os.name=="nt": assert state["launch_mode"]=="windows_shell_parent"
    else: assert state["launch_mode"]=="posix_new_session"


def test_real_stdio_mcp_imports_path_deduplicates_and_accepts_date_filters(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    root=tmp_path/"archive"; source=tmp_path/"new.wav"; source.write_bytes(b"new audio payload")
    ready_source=tmp_path/"ready.wav"; ready_source.write_bytes(b"already prepared")
    speech_source=tmp_path/"speech-only.wav"; speech_source.write_bytes(b"transcript already retained")
    prepared=RecordingArchive(root).import_file(ready_source,title="Already ready")
    ready_archive=RecordingArchive(root)
    ready_archive.write_transcript(prepared["recording_id"],[{"id":"s","start":1,"end":2,"text":"ready evidence"}])
    ready_archive.write_summary(prepared["recording_id"],"Navigation summary",1,True)
    speech_only=ready_archive.import_file(speech_source,title="Retained transcript")
    ready_archive.write_transcript(speech_only["recording_id"],[{"id":"legacy","start":7,"end":9,"text":"edited legacy evidence"}])
    project_root=Path(__file__).resolve().parents[1]
    env=os.environ.copy(); env["PYTHONPATH"]=str(project_root)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    params=StdioServerParameters(command=sys.executable,args=["-m","video_transcribe.mcp","--root",str(root)],env=env,cwd=str(tmp_path))

    async def exercise():
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                first=await session.call_tool("prepare_recording",{"path":str(source)})
                first_data=json.loads(first.content[0].text)
                second=await session.call_tool("prepare_recording",{"path":str(source)})
                second_data=json.loads(second.content[0].text)
                assert first_data["recording_id"]==second_data["recording_id"]
                assert first_data["job"]["job_id"]==second_data["job"]["job_id"]
                assert first_data["manifest"]["source"]["sha256"]
                names={tool.name:tool for tool in (await session.list_tools()).tools}
                assert "date_from" in names["search_recordings"].inputSchema["properties"]
                assert "undated" in names["search_recordings"].inputSchema["properties"]
                assert names["search_recordings"].inputSchema["properties"]["mode"]["enum"]==["hybrid","text","semantic"]
                assert names["search_recordings"].inputSchema["properties"]["sort"]["enum"]==["asc","desc"]
                assert names["search_recordings"].inputSchema["properties"]["kind"]["anyOf"][0]["enum"]==["audio","video"]
                assert names["delete_recording_media"].annotations.destructiveHint is True
                assert names["model_setup_status"].annotations.readOnlyHint is True
                plan=await session.call_tool("model_setup_status",{"profiles":["e5"]})
                assert '"profiles": ["e5"]' in plan.content[0].text
                cleared=await session.call_tool("confirm_recording_date",{"recording_id":first_data["recording_id"],"date":None,"confirmed":True})
                assert '"status": "unknown"' in cleared.content[0].text
                with __import__("sqlite3").connect(root/"jobs.sqlite3") as db:
                    before=db.execute("select count(*) from jobs").fetchone()[0]
                reused=await session.call_tool("prepare_recording",{"path":str(speech_source)})
                reused_data=json.loads(reused.content[0].text)
                assert reused_data["recording_id"]==speech_only["recording_id"] and reused_data["job"] is None
                assert reused_data["next_actions"]==["read_transcript","publish_summary"]
                transcript=await session.call_tool("read_transcript",{"recording_id":speech_only["recording_id"]})
                assert "edited legacy evidence" in transcript.content[0].text
                with __import__("sqlite3").connect(root/"jobs.sqlite3") as db:
                    assert db.execute("select count(*) from jobs").fetchone()[0]==before
                ready_result=await session.call_tool("prepare_recording",{"recording_id":prepared["recording_id"]})
                ready_data=json.loads(ready_result.content[0].text)
                assert ready_data["job"] is None
                assert ready_data["manifest"]["stages"]["summary"]["status"]=="ready"
                with __import__("sqlite3").connect(root/"jobs.sqlite3") as db:
                    assert db.execute("select count(*) from jobs").fetchone()[0]==before
    asyncio.run(exercise())
