"""MCP coverage for contextual archive setup and per-call isolation."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from video_transcribe.archive import RecordingArchive


def _mcp_params(tmp_path, state_root, legacy_root=None, config_file=None):
    pytest.importorskip("mcp")
    from mcp import StdioServerParameters

    project_root=Path(__file__).resolve().parents[1]
    env=os.environ.copy()
    env["VT_PLUGIN_DATA_ROOT"]=str(state_root)
    if legacy_root is not None:
        env["VT_ARCHIVE_ROOT"]=str(legacy_root)
    env["PYTHONPATH"]=str(project_root)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    args=["-m","video_transcribe.mcp","--contextual"]
    if config_file is not None: args.extend(["--config",str(config_file)])
    return StdioServerParameters(command=sys.executable,args=args,env=env,cwd=str(tmp_path))


def test_contextual_startup_and_unknown_status_are_filesystem_pure(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    state=tmp_path/"plugin-state"
    legacy=tmp_path/"legacy-global"
    project=tmp_path/"project"; project.mkdir()
    context={"kind":"project","project_roots":[str(project)]}

    async def exercise():
        async with stdio_client(_mcp_params(tmp_path,state,legacy)) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                status=await session.call_tool("archive_setup_status",{"context":context})
                result=json.loads(status.content[0].text)
                assert result["status"] in {"needs_setup","needs_selection"}
                assert {"archive_setup_status","configure_archive","relocate_archive"}.issubset(
                    {tool.name for tool in (await session.list_tools()).tools}
                )
    asyncio.run(exercise())
    assert not state.exists()
    assert not legacy.exists()


def test_contextual_tools_require_root_and_interleave_isolated_archives(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    state=tmp_path/"plugin-state"
    legacy=tmp_path/"legacy-global"
    project_a=tmp_path/"project-a"; project_a.mkdir()
    project_b=tmp_path/"project-b"; project_b.mkdir()
    context_a={"kind":"project","project_roots":[str(project_a)]}
    context_b={"kind":"project","project_roots":[str(project_b)]}
    source_a=tmp_path/"a.wav"; source_a.write_bytes(b"archive A")
    source_b=tmp_path/"b.wav"; source_b.write_bytes(b"archive B")

    async def exercise():
        async with stdio_client(_mcp_params(tmp_path,state,legacy)) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                async def configure(context):
                    response=await session.call_tool("configure_archive",{"context":context,"action":"create","confirmed":True})
                    assert response.isError is False, response.content
                    return json.loads(response.content[0].text)["archive_root"]
                root_a=await configure(context_a)
                root_b=await configure(context_b)
                rid_a=RecordingArchive(root_a).import_file(source_a,title="Only A")["recording_id"]
                rid_b=RecordingArchive(root_b).import_file(source_b,title="Only B")["recording_id"]

                # The root is scoped for every tool, including stored-frame and job reads.
                from io import BytesIO
                from PIL import Image
                folder=RecordingArchive(root_a).directory(rid_a)
                (folder/"frames").mkdir()
                stream=BytesIO(); Image.new("RGB",(24,18),(20,120,210)).save(stream,format="JPEG")
                (folder/"frames"/"frame.jpg").write_bytes(stream.getvalue())
                (folder/"frames.json").write_text(json.dumps({"frames":[{"id":1,"start":0,"end":1,"path":"frames/frame.jpg","width":24,"height":18,"reason":"change"}]}),encoding="utf-8")
                from video_transcribe.jobs import JobManager
                scoped_job=JobManager(root_a).submit(rid_a,{},start_worker=False)

                missing=await session.call_tool("search_recordings",{"query":"Only A","mode":"text"})
                assert missing.isError is True
                a=await session.call_tool("search_recordings",{"query":"Only A","mode":"text","archive_root":root_a})
                b=await session.call_tool("search_recordings",{"query":"Only B","mode":"text","archive_root":root_b})
                again=await session.call_tool("search_recordings",{"query":"Only A","mode":"text","archive_root":root_a})
                assert rid_a in a.content[0].text and rid_a in again.content[0].text
                assert rid_a not in b.content[0].text and rid_b in b.content[0].text
                wrong_recording=await session.call_tool("read_transcript",{"recording_id":rid_a,"archive_root":root_b})
                wrong_job=await session.call_tool("job_status",{"job_id":scoped_job["job_id"],"archive_root":root_b})
                assert wrong_recording.isError is True and wrong_job.isError is True
                frames=await session.call_tool("get_frames",{"recording_id":rid_a,"archive_root":root_a,"limit":1})
                jpeg=next(item for item in frames.content if item.type=="image")
                assert __import__("base64").b64decode(jpeg.data).startswith(b"\xff\xd8")
                absent=await session.call_tool("search_recordings",{"query":"Only A","mode":"text","archive_root":str(legacy)})
                assert absent.isError is True or rid_a not in absent.content[0].text

        # A new server process must recover the persisted project binding.
        async with stdio_client(_mcp_params(tmp_path,state,legacy)) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                persisted=await session.call_tool("archive_setup_status",{"context":context_a})
                result=json.loads(persisted.content[0].text)
                assert result["status"]=="ready" and result["archive_root"]==root_a
    asyncio.run(exercise())
    assert not legacy.exists()


def test_contextual_and_root_flags_are_mutually_exclusive():
    from video_transcribe import mcp as archive_mcp

    with pytest.raises(ValueError,match="cannot be used together"):
        archive_mcp.create_server("/tmp/archive",contextual=True)


def test_contextual_config_is_only_a_legacy_candidate_and_multi_root_binding_survives_restart(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    state=tmp_path/"plugin-state"
    legacy=tmp_path/"legacy-root"
    old_config=tmp_path/"old-config.json"
    old_config.write_text(json.dumps({"root":str(legacy),"model_dir":str(tmp_path/"models")}),encoding="utf-8")
    root_a=tmp_path/"project-a"; root_a.mkdir()
    root_b=tmp_path/"project-b"; root_b.mkdir()
    roots={"kind":"project","project_roots":[str(root_a),str(root_b)]}
    selected=str(root_a/"meeting-archive")

    async def exercise():
        async with stdio_client(_mcp_params(tmp_path,state,config_file=old_config)) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                status=await session.call_tool("archive_setup_status",{"context":roots})
                initial=json.loads(status.content[0].text)
                assert initial["status"]=="needs_selection"
                assert initial["legacy_archive_root"]==str(legacy.resolve())
                configured=await session.call_tool("configure_archive",{"context":roots,"archive_root":selected,"action":"create","confirmed":True})
                assert json.loads(configured.content[0].text)["status"]=="ready"
        async with stdio_client(_mcp_params(tmp_path,state,config_file=old_config)) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                status=await session.call_tool("archive_setup_status",{"context":roots})
                persisted=json.loads(status.content[0].text)
                assert persisted["status"]=="ready" and persisted["archive_root"]==selected

    asyncio.run(exercise())
    assert not legacy.exists()
