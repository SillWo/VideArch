from video_transcribe import Catalog, RecordingArchive


class FakeEmbedder:
    def __init__(self):
        self.vectors = {"budget contingency": [1.0, 0.0], "funding reserve": [1.0, 0.0]}
        self.passage_calls = []
    def encode_queries(self, texts): return [self.vectors.get(x, [0.0, 1.0]) for x in texts]
    def encode_passages(self, texts):
        self.passage_calls.append(list(texts))
        return [self.vectors.get(x, [0.0, 1.0]) for x in texts]


def test_rebuild_lexical_filters_paging_date_sort_and_refresh(tmp_path):
    a=RecordingArchive(tmp_path)
    entries=[]
    for name in ("one","two","three"):
        p=tmp_path/f"{name}.mp4"; p.write_bytes(name.encode())
        entries.append(a.import_file(p,title=name))
    a.confirm_date(entries[0]["recording_id"],"2024-01-02",True)
    a.confirm_date(entries[1]["recording_id"],"2025-04-03",True)
    a.write_transcript(entries[0]["recording_id"],[{"id":"e1","start":14,"end":17,"text":"contingency allocation detail"}])
    cat=Catalog(tmp_path)
    assert cat.rebuild()["recordings"]==3
    rebuilt=cat.rebuild()
    assert rebuilt["segments"]==1 and rebuilt["updated_segments"]==0
    rows=cat.list_recordings(sort="desc")["recordings"]
    assert [r["date"] for r in rows]==["2025-04-03","2024-01-02",None]
    page=cat.list_recordings(limit=1,offset=1,undated=True)
    assert page["total"]==1
    result=cat.search("contingency",kind="video",mode="text")["results"][0]
    assert result["evidence_id"]=="e1" and result["start"]==14
    a.update(entries[0]["recording_id"],title="Changed title")
    assert cat.search("changed",mode="text")["results"][0]["title"]=="Changed title"


def test_semantic_fake_paraphrase_and_explicit_missing_model(tmp_path, monkeypatch):
    a=RecordingArchive(tmp_path)
    p=tmp_path/"a.wav"; p.write_bytes(b"a")
    m=a.import_file(p,title="Weekly meeting")
    a.write_transcript(m["recording_id"],[{"id":"t1","start":3,"end":6,"text":"funding reserve"}])
    result=Catalog(tmp_path,embedder=FakeEmbedder()).search("budget contingency",mode="semantic")
    assert result["results"][0]["evidence_id"]=="t1"
    assert result["semantic"]["status"]=="ready"
    monkeypatch.setattr("video_transcribe.catalog.Catalog._get_embedder",lambda self:None)
    unavailable=Catalog(tmp_path).search("budget contingency",mode="semantic")
    assert unavailable["results"]==[]
    assert unavailable["semantic"]["status"]=="unavailable_model"
    assert unavailable["coverage"]["truncated"] is False


def test_embedding_cache_reuses_unchanged_passages_and_updates_one_document(tmp_path):
    a=RecordingArchive(tmp_path)
    manifests=[]
    for i, body in enumerate(("funding reserve", "ordinary agenda")):
        p=tmp_path/f"{i}.wav"; p.write_bytes(str(i).encode())
        m=a.import_file(p,title=f"Meeting {i}"); manifests.append(m)
        a.write_transcript(m["recording_id"],[{"id":"seg","start":i,"end":i+1,"text":body}])
    embedder=FakeEmbedder(); cat=Catalog(tmp_path,embedder=embedder)
    cat.search("budget contingency",mode="semantic")
    initial=sum(len(x) for x in embedder.passage_calls)
    status=cat.rebuild(semantic=False)
    assert status["semantic"]=="not_checked"
    assert sum(len(x) for x in embedder.passage_calls)==initial
    cat.search("budget contingency",mode="semantic")
    assert sum(len(x) for x in embedder.passage_calls)==initial
    a.write_transcript(manifests[0]["recording_id"],[{"id":"seg","start":0,"end":1,"text":"changed passage"}])
    cat.search("budget contingency",mode="semantic")
    assert sum(len(x) for x in embedder.passage_calls)==initial+1


def test_fts_matches_rare_identifier_without_full_package_reads(tmp_path, monkeypatch):
    import json, uuid
    from pathlib import Path
    root=tmp_path/"archive"; meetings=root/"meetings"; meetings.mkdir(parents=True)
    for i in range(1000):
        rid=str(uuid.uuid5(uuid.NAMESPACE_URL,str(i))); folder=meetings/rid; folder.mkdir()
        m={"schema_version":1,"recording_id":rid,"title":f"Meeting {i}","source":{"sha256":str(i)},
           "media":{"path":None,"present":False,"kind":"audio"},"stages":{"transcript":{"status":"ready"},"summary":{"status":"pending"}},
           "date":{"status":"unknown","confirmed":None},"revision":1,"transcript_revision":1}
        (folder/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
        text="rare ZXQ99173 identifier" if i==731 else f"routine words {i}"
        (folder/"transcript.json").write_text(json.dumps({"segments":[{"id":"s","start":9,"end":10,"text":text}]}),encoding="utf-8")
    cat=Catalog(root)
    assert cat.rebuild()["recordings"]==1000
    original=Path.read_text; transcript_reads=[]
    def counted(path,*args,**kwargs):
        if path.name=="transcript.json": transcript_reads.append(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"read_text",counted)
    results=cat.search("ZXQ99173",mode="text")["results"]
    assert len(results)==1 and results[0]["text"]=="rare ZXQ99173 identifier"
    cat.search("routine",mode="text")
    assert transcript_reads==[]


def test_hybrid_rare_identifier_stays_above_common_term_matches(tmp_path):
    a=RecordingArchive(tmp_path)
    for i,text in enumerate(("agenda identifier recurring",)*12+("ZXQ99173 agenda identifier recurring",)):
        p=tmp_path/f"{i}.wav"; p.write_bytes(str(i).encode())
        m=a.import_file(p,title=f"Meeting {i}")
        a.write_transcript(m["recording_id"],[{"id":"s","start":1,"end":2,"text":text}])
    cat=Catalog(tmp_path,embedder=FakeEmbedder())
    results=cat.search("ZXQ99173 agenda",mode="hybrid")["results"]
    assert results[0]["text"].startswith("ZXQ99173")


def test_stale_summary_is_hidden_from_catalog_and_search(tmp_path):
    archive=RecordingArchive(tmp_path)
    source=tmp_path/"stale.wav"; source.write_bytes(b"audio")
    manifest=archive.import_file(source,title="Stale summary test")
    rid=manifest["recording_id"]
    archive.write_transcript(rid,[{"id":"s1","start":1,"end":2,"text":"original speech"}])
    archive.write_summary(rid,"obsolete summary phrase",1,True)
    archive.write_transcript(rid,[{"id":"s1","start":1,"end":2,"text":"updated speech"}])
    catalog=Catalog(tmp_path)
    assert catalog.list_recordings()["recordings"][0]["summary"]==""
    assert catalog.search("obsolete",mode="text")["results"]==[]
    assert catalog.search("updated",mode="text")["results"][0]["recording_id"]==rid


def test_empty_summary_never_becomes_semantic_evidence_and_scores_are_json_scalars(tmp_path):
    import json
    import numpy as np
    archive=RecordingArchive(tmp_path)
    source=tmp_path/"semantic.wav"; source.write_bytes(b"audio")
    manifest=archive.import_file(source,title="Semantic evidence")
    rid=manifest["recording_id"]
    archive.write_transcript(rid,[{"id":"speech","start":3,"end":5,"text":"the agenda includes staffing"}])
    folder=archive.directory(rid)
    (folder/"summary.md").write_text("",encoding="utf-8")
    current=archive.get(rid); current["stages"]["summary"]={"status":"ready","transcript_revision":1}
    (folder/"manifest.json").write_text(json.dumps(current),encoding="utf-8")
    class NumpyEmbedder:
        model_name="numpy-f32"
        def encode_queries(self,texts): return [np.asarray([1.0,0.0],dtype=np.float32) for _ in texts]
        def encode_passages(self,texts): return [np.asarray([1.0,0.0],dtype=np.float32) if text.strip() else np.asarray([0.0,1.0],dtype=np.float32) for text in texts]
    result=Catalog(tmp_path,embedder=NumpyEmbedder()).search("staffing",mode="semantic")
    assert result["results"]
    assert all(item["kind"]!="summary" and item["text"].strip() for item in result["results"])
    assert any(item["kind"]=="transcript" for item in result["results"])
    json.dumps(result,allow_nan=False)
