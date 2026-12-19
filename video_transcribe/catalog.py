"""Incremental SQLite/FTS archive catalog with optional cached local vectors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
from datetime import date
from pathlib import Path
from typing import Any

from .archive import RecordingArchive, _read, technical_pipeline_is_ready


class Catalog:
    def __init__(self, root: str | Path, embedder: Any = None, embedding_model_path: str | Path | None = None):
        self.archive = RecordingArchive(root)
        self.root = self.archive.root
        self.db_path = self.root / "catalog.sqlite3"
        self.embedder = embedder
        self.embedding_model_path = Path(embedding_model_path).expanduser().resolve() if embedding_model_path else None
        self._embedder_loaded = embedder is not None
        self._fts = True

    def _connect(self):
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS recordings (recording_id TEXT PRIMARY KEY, title TEXT, summary TEXT, date TEXT, date_status TEXT, kind TEXT, ready INTEGER, media INTEGER, manifest TEXT, signature TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS evidence (recording_id TEXT, evidence_id TEXT, kind TEXT, start REAL, end REAL, text TEXT, content_hash TEXT, provenance TEXT, PRIMARY KEY(recording_id,evidence_id,kind))")
        db.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT, recording_id TEXT, evidence_id TEXT, kind TEXT, content_hash TEXT, vector BLOB, PRIMARY KEY(model,recording_id,evidence_id,kind))")
        # Older draft catalogs are disposable, but keep them upgradeable in place.
        if "signature" not in {row[1] for row in db.execute("PRAGMA table_info(recordings)")}:
            db.execute("ALTER TABLE recordings ADD COLUMN signature TEXT")
        if "content_hash" not in {row[1] for row in db.execute("PRAGMA table_info(evidence)")}:
            db.execute("ALTER TABLE evidence ADD COLUMN content_hash TEXT")
        if "provenance" not in {row[1] for row in db.execute("PRAGMA table_info(evidence)")}:
            db.execute("ALTER TABLE evidence ADD COLUMN provenance TEXT")
        try:
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(recording_id UNINDEXED,evidence_id UNINDEXED,kind UNINDEXED,text)")
        except sqlite3.OperationalError:
            self._fts = False
        return db

    @staticmethod
    def _fingerprint(embedder):
        value = getattr(embedder, "model_hash", None)
        if callable(value): value = value()
        return str(value or getattr(embedder, "model_name", None) or f"{type(embedder).__module__}.{type(embedder).__qualname__}")

    @staticmethod
    def _pack(vector):
        values = [float(x) for x in vector]
        return struct.pack("<I", len(values)) + struct.pack(f"<{len(values)}f", *values)

    @staticmethod
    def _unpack(blob):
        count = struct.unpack("<I", blob[:4])[0]
        return struct.unpack(f"<{count}f", blob[4:])

    @staticmethod
    def _signature(path: Path, manifest: dict) -> str:
        items = ["catalog-format:3", json.dumps(manifest, sort_keys=True, ensure_ascii=False)]
        for name in ("transcript.json", "summary.md"):
            file = path.parent / name
            try:
                stat = file.stat()
                items.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
            except OSError:
                items.append(f"{name}:missing")
        return hashlib.sha256("\0".join(items).encode()).hexdigest()

    def _get_embedder(self):
        if self._embedder_loaded: return self.embedder
        try:
            candidate=self.embedding_model_path
            explicit=os.environ.get("MEETING_EMBEDDING_MODEL") or os.environ.get("VT_MODEL_ROOT")
            if candidate is None and explicit:
                configured=Path(explicit).expanduser()
                candidate=configured if (configured/"model.onnx").exists() else configured/"multilingual-e5-small"/"onnx"
            if candidate is None:
                local=self.root/"models"/"multilingual-e5-small"/"onnx"
                from .config import resolve_config
                configured=resolve_config(self.root).model_dir/"multilingual-e5-small"/"onnx"
                candidate=local if (local/"model.onnx").is_file() else configured
            if not (candidate/"model.onnx").is_file():
                return None
            from services.meeting_embeddings import MultilingualE5
            model = MultilingualE5(candidate)
            self.embedder = model if model.available else None
            self._embedder_loaded = self.embedder is not None
        except Exception:
            self.embedder = None
        return self.embedder

    def rebuild(self, *, semantic=True) -> dict:
        embedder = self._get_embedder() if semantic else None
        model_id = self._fingerprint(embedder) if embedder is not None else None
        counters = {"updated": 0, "removed": 0, "updated_segments": 0}
        with self._connect() as db:
            existing = {r["recording_id"]: r["signature"] for r in db.execute("SELECT recording_id,signature FROM recordings")}
            paths = list((self.root / "meetings").glob("*/manifest.json"))
            seen = set()
            missing_vectors = []
            for path in paths:
                manifest = _read(path)
                if not isinstance(manifest, dict): continue
                rid = str(manifest.get("recording_id") or path.parent.name)
                if (self.root / ".deletions" / f"{rid}.json").exists():
                    continue
                stages = manifest.get("stages", {})
                terminology = stages.get("terminology")
                # Terminology runs are private until their current transcript
                # revision is summarized. Omitting them from `seen` also
                # removes any older lexical rows and cached vectors below.
                if isinstance(terminology, dict):
                    summary_stage = stages.get("summary", {})
                    if (
                        terminology.get("status") != "ready"
                        or terminology.get("transcript_revision")
                        != manifest.get("transcript_revision")
                        or summary_stage.get("status") != "ready"
                        or summary_stage.get("transcript_revision")
                        != manifest.get("transcript_revision")
                    ):
                        continue
                if manifest.get("schema_version") == 2:
                    # A term-enabled composite inherits the visibility boundary
                    # from each part until it has its own assembled terminology
                    # stage and complete summary.
                    parts = manifest.get("parts", [])
                    child_terms = []
                    for part in parts:
                        child = _read(path.parent / part.get("directory", "") / "manifest.json", {})
                        child_term = child.get("stages", {}).get("terminology")
                        if isinstance(child_term, dict):
                            child_terms.append((child, child_term))
                    if child_terms and any(
                        term.get("status") != "ready"
                        or term.get("transcript_revision")
                        != child.get("transcript_revision")
                        for child, term in child_terms
                    ):
                        continue
                    if child_terms and not isinstance(terminology, dict):
                        continue
                seen.add(rid)
                signature = self._signature(path, manifest)
                if existing.get(rid) == signature:
                    continue
                db.execute("DELETE FROM evidence WHERE recording_id=?", (rid,))
                if self._fts: db.execute("DELETE FROM evidence_fts WHERE recording_id=?", (rid,))
                summary_path = path.parent / "summary.md"
                summary_stage = manifest.get("stages", {}).get("summary", {})
                summary_valid=(summary_stage.get("status")=="ready" and
                               summary_stage.get("transcript_revision")==manifest.get("transcript_revision"))
                if manifest.get("schema_version") == 2 and manifest.get("stages", {}).get("transcript", {}).get("status") not in {"ready", "empty"}:
                    summary_valid = False
                summary = summary_path.read_text(encoding="utf-8") if summary_valid and summary_path.is_file() else ""
                date_info = manifest.get("date", {})
                day = date_info.get("confirmed") if date_info.get("status") == "confirmed" else None
                if day:
                    try: date.fromisoformat(day)
                    except (ValueError, TypeError): day = None
                composite_complete = True
                if manifest.get("schema_version") == 2:
                    for part in manifest.get("parts", []):
                        child = _read(path.parent / part.get("directory", "") / "manifest.json", {})
                        if not technical_pipeline_is_ready(child):
                            composite_complete = False
                            break
                ready = int(summary_valid and composite_complete)
                if not composite_complete:
                    summary = ""
                media = int(bool(manifest.get("media", {}).get("present")))
                kind = str(manifest.get("media", {}).get("kind") or "unknown")
                db.execute("INSERT OR REPLACE INTO recordings VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (rid, manifest.get("title", ""), summary, day, date_info.get("status", "unknown"), kind, ready, media, json.dumps(manifest, ensure_ascii=False), signature))
                rows = [(rid, "title", "title", None, None, str(manifest.get("title") or ""), "{}"),
                        (rid, "summary", "summary", None, None, summary, "{}")]
                transcript = _read(path.parent / "transcript.json", {"segments": []})
                for i, segment in enumerate(transcript.get("segments", [])):
                    rows.append((rid, str(segment.get("id", i)), "transcript", segment.get("start"), segment.get("end"), str(segment.get("text") or ""), json.dumps(segment, ensure_ascii=False)))
                rows = [row for row in rows if row[5].strip()]
                for row in rows:
                    content_hash = hashlib.sha256(row[5].encode("utf-8")).hexdigest()
                    db.execute("INSERT OR REPLACE INTO evidence VALUES(?,?,?,?,?,?,?,?)", (*row[:6], content_hash, row[6]))
                    if self._fts:
                        db.execute("INSERT INTO evidence_fts VALUES(?,?,?,?)", (row[0], row[1], row[2], row[5]))
                # Changed IDs and content hashes invalidate only that package's stale vectors.
                if model_id:
                    db.execute("DELETE FROM vectors WHERE recording_id=? AND model=? AND (evidence_id,kind) NOT IN (SELECT evidence_id,kind FROM evidence WHERE recording_id=?)",
                               (rid, model_id, rid))
                counters["updated"] += 1
                counters["updated_segments"] += sum(1 for row in rows if row[2]=="transcript")
            stale = set(existing) - seen
            for rid in stale:
                db.execute("DELETE FROM recordings WHERE recording_id=?", (rid,))
                db.execute("DELETE FROM evidence WHERE recording_id=?", (rid,))
                db.execute("DELETE FROM vectors WHERE recording_id=?", (rid,))
                if self._fts: db.execute("DELETE FROM evidence_fts WHERE recording_id=?", (rid,))
            counters["removed"] = len(stale)
            if model_id:
                # Run after stale-record removal so hidden terminology work
                # cannot be re-embedded from an older catalog generation.
                for row in db.execute("SELECT e.* FROM evidence e LEFT JOIN vectors v ON v.model=? AND v.recording_id=e.recording_id AND v.evidence_id=e.evidence_id AND v.kind=e.kind AND v.content_hash=e.content_hash WHERE v.vector IS NULL", (model_id,)):
                    missing_vectors.append(((row["recording_id"],row["evidence_id"],row["kind"],row["start"],row["end"],row["text"]),row["content_hash"]))
            semantic_error = None
            if embedder is not None and missing_vectors:
                try:
                    passages = [x[0][5] for x in missing_vectors]
                    vectors = embedder.encode_passages(passages)
                    for (row, content_hash), vector in zip(missing_vectors, vectors):
                        db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?,?,?,?)",
                                   (model_id,row[0],row[1],row[2],content_hash,self._pack(vector)))
                except Exception as exc:
                    semantic_error = str(exc)
            db.commit()
            counts = {"recordings": db.execute("SELECT count(*) FROM recordings").fetchone()[0],
                      "ready": db.execute("SELECT count(*) FROM recordings WHERE ready=1").fetchone()[0],
                      "media": db.execute("SELECT count(*) FROM recordings WHERE media=1").fetchone()[0],
                      "segments": db.execute("SELECT count(*) FROM evidence WHERE kind='transcript'").fetchone()[0]}
            semantic_status=("ready" if embedder is not None and semantic_error is None else
                             "unavailable_error" if semantic_error else "not_checked" if not semantic else "unavailable")
            return {**counters, **counts, "status": "ready", "fts": self._fts,
                    "semantic": semantic_status,
                    "semantic_error": semantic_error}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return list(dict.fromkeys(x.casefold() for x in re.findall(r"[\w-]+", text, flags=re.UNICODE) if len(x) > 1))

    def _filtered(self, db, filters, *, exclude_incomplete_composite=False):
        rows = [dict(x) for x in db.execute("SELECT * FROM recordings")]
        start, end = filters.get("date_from"), filters.get("date_to")
        undated = filters.get("undated", filters.get("date_group") == "undated")
        kind, ready = filters.get("kind"), filters.get("ready")
        has_media = filters.get("has_media", filters.get("media"))
        out = []
        for r in rows:
            if exclude_incomplete_composite and json.loads(r["manifest"] or "{}").get("schema_version") == 2 and not r["ready"]:
                continue
            if undated and r["date"] is not None: continue
            if start and (r["date"] is None or r["date"] < start): continue
            if end and (r["date"] is None or r["date"] > end): continue
            if kind and r["kind"] != kind: continue
            if ready is not None and bool(r["ready"]) != bool(ready): continue
            if has_media is not None and bool(r["media"]) != bool(has_media): continue
            out.append(r)
        descending = str(filters.get("sort", "desc")).lower() in {"desc", "newest", "descending"}
        dated = sorted((r for r in out if r["date"] is not None), key=lambda r: (r["date"], r["recording_id"]), reverse=descending)
        return dated + sorted((r for r in out if r["date"] is None), key=lambda r: r["recording_id"])

    def list_recordings(self, limit: int = 20, offset: int = 0, **filters) -> dict:
        counts = self.rebuild(semantic=False)
        with self._connect() as db: rows = self._filtered(db, filters)
        page = rows[max(0, offset):max(0, offset)+max(0, limit)]
        return {"recordings": [self._public(r) for r in page], "total": len(rows),
                "next_offset": offset + len(page) if offset + len(page) < len(rows) else None, "counts": counts}

    @staticmethod
    def _public(r):
        return {"recording_id": r["recording_id"], "title": r["title"], "summary": r["summary"],
                "date": r["date"], "date_status": r["date_status"], "kind": r["kind"],
                "ready": bool(r["ready"]), "media": bool(r["media"])}

    @staticmethod
    def _cosine(left, right):
        dot = sum(a*b for a,b in zip(left,right))
        denom = math.sqrt(sum(x*x for x in left) * sum(y*y for y in right))
        return float(dot / denom) if denom else 0.0

    def search(self, query: str, limit: int = 20, offset: int = 0, **filters) -> dict:
        mode = filters.pop("mode", "hybrid")
        if mode not in {"hybrid", "text", "semantic"}: raise ValueError("mode must be hybrid, text, or semantic")
        self.rebuild(semantic=mode != "text")
        queries = [query or ""]
        if query:
            try:
                from .terminology import expand_query

                queries.extend(expand_query(self.root, query) or [])
            except (ImportError, AttributeError):
                pass
        queries = list(
            dict.fromkeys(str(item) for item in queries if str(item).strip())
        )
        tokens = list(
            dict.fromkeys(token for item in queries for token in self._tokens(item))
        )
        with self._connect() as db:
            recordings = self._filtered(db, filters, exclude_incomplete_composite=True)
            allowed = {r["recording_id"] for r in recordings}
            record_by_id = {r["recording_id"]: r for r in recordings}
            total_evidence = db.execute("SELECT count(*) FROM evidence").fetchone()[0]
            lexical = {}
            if tokens and self._fts:
                expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
                try:
                    matches = db.execute("SELECT recording_id,evidence_id,kind,bm25(evidence_fts) rank FROM evidence_fts WHERE evidence_fts MATCH ? ORDER BY rank", (expression,))
                    fts_rows = list(matches)
                    lexical_rank = {}
                    for rank, row in enumerate(fts_rows, 1):
                        if row["recording_id"] in allowed:
                            key=(row["recording_id"],row["evidence_id"],row["kind"])
                            lexical_rank[key]=rank
                            lexical[key]=1.0/(60+rank)
                    if lexical_rank:
                        docs = db.execute("SELECT e.* FROM evidence e JOIN evidence_fts f ON f.recording_id=e.recording_id AND f.evidence_id=e.evidence_id AND f.kind=e.kind WHERE evidence_fts MATCH ?", (expression,))
                        docs_by_key={(r["recording_id"],r["evidence_id"],r["kind"]):dict(r) for r in docs if r["recording_id"] in allowed}
                except sqlite3.OperationalError:
                    pass
            if tokens and not self._fts:
                fallback_rows=list(db.execute("SELECT * FROM evidence"))
                docs_by_key={(r["recording_id"],r["evidence_id"],r["kind"]):dict(r) for r in fallback_rows if r["recording_id"] in allowed}
                for row in fallback_rows:
                    if row["recording_id"] in allowed and set(tokens) & set(self._tokens(row["text"])):
                        lexical[(row["recording_id"],row["evidence_id"],row["kind"])] = 1.0
            docs_by_key = locals().get("docs_by_key", {})
            lexical_coverage={key:len(set(tokens)&set(self._tokens(doc.get("text", ""))))/max(1,len(tokens)) for key,doc in docs_by_key.items() if key in lexical}
            lexical_order=sorted(lexical,key=lambda k:(-lexical_coverage.get(k,0),lexical_rank.get(k,10**9),k))
            lexical={key:1/(60+rank) for rank,key in enumerate(lexical_order,1)}
            embedder = self._get_embedder() if mode in {"hybrid", "semantic"} else None
            semantic = {"status": "unavailable_model", "available": False}
            semantic_scores = {}
            if mode in {"hybrid", "semantic"} and embedder is not None and query:
                try:
                    model_id = self._fingerprint(embedder)
                    query_vectors = embedder.encode_queries(queries)
                    for row in db.execute(
                        "SELECT e.*,v.vector FROM evidence e JOIN vectors v USING(recording_id,evidence_id,kind) WHERE v.model=?",
                        (model_id,),
                    ):
                        if row["recording_id"] in allowed:
                            key = (row["recording_id"], row["evidence_id"], row["kind"])
                            semantic_scores[key] = max(
                                float(self._cosine(self._unpack(row["vector"]), q))
                                for q in query_vectors
                            )
                            docs_by_key.setdefault(
                                key,
                                {
                                    k: row[k]
                                    for k in (
                                        "recording_id",
                                        "evidence_id",
                                        "kind",
                                        "start",
                                        "end",
                                        "text",
                                        "content_hash",
                                        "provenance",
                                    )
                                },
                            )
                    semantic = {"status":"ready", "available":True, "coverage":len(semantic_scores)/max(1,total_evidence)}
                except Exception as exc:
                    semantic = {"status":"unavailable_error", "available":False, "reason":str(exc)}
        lexical_order = sorted(lexical, key=lambda k: (-lexical[k], k))
        semantic_order = sorted(semantic_scores, key=lambda k: (-semantic_scores[k], k))
        lexical_ranks = {key: i for i, key in enumerate(lexical_order, 1)}
        semantic_ranks = {key: i for i, key in enumerate(semantic_order, 1)}
        keys=set(lexical_ranks) if mode=="text" else set(semantic_ranks) if mode=="semantic" else set(lexical_ranks)|set(semantic_ranks)
        found = {}
        for key in keys:
            if mode=="text": score=1/(60+lexical_ranks[key]); source="lexical"
            elif mode=="semantic": score=semantic_scores[key]; source="semantic"
            elif semantic_scores:
                score=(1/(60+lexical_ranks[key]) if key in lexical_ranks else 0)+(1/(60+semantic_ranks[key]) if key in semantic_ranks else 0)
                score+=0.01*lexical_coverage.get(key,0)
                source="hybrid" if key in lexical_ranks and key in semantic_ranks else "lexical" if key in lexical_ranks else "semantic"
            else: score=1/(60+lexical_ranks[key]); source="lexical"
            if key in docs_by_key: found[key]=(score,docs_by_key[key],source)
        ranked=sorted(found.values(), key=lambda x:(-x[0],x[1]["recording_id"],x[1]["kind"],x[1]["evidence_id"]))
        page = ranked[max(0, offset) : max(0, offset) + max(0, limit)]
        results = []
        for score, d, match_source in page:
            r = record_by_id.get(d["recording_id"], {})
            key = (d["recording_id"], d["evidence_id"], d["kind"])
            manifest = json.loads(r.get("manifest") or "{}")
            try: segment_provenance = json.loads(d.get("provenance") or "{}")
            except (TypeError, ValueError): segment_provenance = {}
            provenance = self._evidence_provenance(manifest, d["recording_id"], d["evidence_id"], d["kind"], segment_provenance)
            results.append(
                {
                    "recording_id": d["recording_id"],
                    "title": r.get("title"),
                    "date": r.get("date"),
                    "evidence_id": d["evidence_id"],
                    "kind": d["kind"],
                    "start": d["start"],
                    "end": d["end"],
                    "transcript_revision": manifest.get("transcript_revision"),
                    **(
                        {
                            "speaker_scope": segment_provenance.get(
                                "speaker_scope", "part"
                            )
                        }
                        if d["kind"] == "transcript"
                        else {}
                    ),
                    "text": d["text"],
                    "score": score,
                    "match_kind": match_source,
                    "match_sources": ["lexical", "semantic"]
                    if mode == "hybrid"
                    and key in semantic_ranks
                    and key in lexical_ranks
                    else ["semantic"]
                    if key in semantic_ranks
                    else ["lexical"],
                    **provenance,
                }
            )
        if mode=="semantic" and not semantic["available"]:
            results=[]; ranked=[]
        return {"results":results,"total":len(ranked),"next_offset":offset+len(page) if offset+len(page)<len(ranked) else None,
                "semantic":semantic,"mode":mode,"status":"ready" if semantic["available"] else "lexical_only_semantic_unavailable",
                "coverage":{"indexed_recordings":len(recordings),"indexed_evidence":total_evidence,"truncated":False}}

    def _evidence_provenance(self, manifest: dict, recording_id: str, evidence_id: str, kind: str, segment: dict | None = None) -> dict:
        segment = segment or {}
        parts = []
        if manifest.get("schema_version") == 2:
            package = self.root / "meetings" / recording_id
            for ref in manifest.get("parts", []):
                part_rel = Path(ref.get("directory", ""))
                part_dir = package.joinpath(*part_rel.parts)
                media = ref.get("media", {})
                media_rel = media.get("path")
                media_file = part_dir / media_rel if isinstance(media_rel, str) and not Path(media_rel).is_absolute() and ".." not in Path(media_rel).parts else None
                media_root = part_dir / "media"
                safe_part = (not part_rel.is_absolute() and ".." not in part_rel.parts and not part_dir.is_symlink() and
                             part_dir.resolve().is_relative_to(package.resolve()))
                safe_media = (media.get("present") and media_file is not None and safe_part and not media_root.is_symlink() and
                              not media_file.is_symlink() and media_file.is_file() and
                              media_file.resolve().is_relative_to(media_root.resolve()))
                parts.append({"part_id": ref.get("part_id"), "offset_seconds": ref.get("offset_seconds"),
                              "duration_seconds": ref.get("duration_seconds"),
                              "media_path": f"{ref.get('directory')}/{media_rel}" if safe_media else None,
                              "media_uri": media_file.resolve().as_uri() if safe_media else None})
            if kind == "transcript":
                allowed = {k: segment[k] for k in ("part_id", "local_start", "local_end", "global_start", "global_end", "media_path", "media_uri", "local_speaker", "speaker") if k in segment}
                return {"scope": "part", "parts": parts, **allowed}
            return {"scope": "recording", "parts": parts}
        if kind == "transcript":
            media = manifest.get("media", {})
            media_path = media.get("path")
            package = self.root / "meetings" / recording_id
            media_rel = Path(media_path) if isinstance(media_path, str) else None
            media_file = package.joinpath(*media_rel.parts) if media_rel and not media_rel.is_absolute() and ".." not in media_rel.parts else None
            media_root = package / "media"
            safe_media = (media.get("present") and media_file is not None and not media_root.is_symlink() and
                          not media_file.is_symlink() and media_file.is_file() and media_file.resolve().is_relative_to(media_root.resolve()))
            speaker = segment.get("speaker")
            return {"scope": "part", "part_id": recording_id, "local_start": segment.get("start"),
                    "local_end": segment.get("end"), "global_start": segment.get("start"),
                    "global_end": segment.get("end"), "local_speaker": speaker, "speaker": speaker,
                    "media_path": media_path if safe_media else None, "media_uri": media_file.resolve().as_uri() if safe_media else None,
                    "parts": [{"part_id": recording_id, "offset_seconds": 0,
                               "duration_seconds": media.get("duration_seconds"), "media_path": media_path if safe_media else None,
                               "media_uri": media_file.resolve().as_uri() if safe_media else None}]}
        media = manifest.get("media", {})
        media_path = media.get("path")
        package = self.root / "meetings" / recording_id
        media_rel = Path(media_path) if isinstance(media_path, str) else None
        media_file = package.joinpath(*media_rel.parts) if media_rel and not media_rel.is_absolute() and ".." not in media_rel.parts else None
        media_root = package / "media"
        safe_media = (media.get("present") and media_file is not None and not media_root.is_symlink() and
                      not media_file.is_symlink() and media_file.is_file() and media_file.resolve().is_relative_to(media_root.resolve()))
        return {"scope": "recording", "parts": [{"part_id": recording_id, "offset_seconds": 0,
                "duration_seconds": media.get("duration_seconds"), "media_path": media_path if safe_media else None,
                "media_uri": media_file.resolve().as_uri() if safe_media else None}]}
