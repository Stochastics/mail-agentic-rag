"""Unified local document & email-attachment (PDF/Markdown/text) extraction, indexing, and hybrid RAG search."""

import hashlib
import heapq
import json
import re
from itertools import groupby
from pathlib import Path

try:
    import pymupdf
except ImportError:
    pymupdf = None

try:
    import numpy as np
except ImportError:
    np = None

from .index import (
    DOT,
    HYBRID_CANDIDATES,
    RESULT_LIMIT,
    RRF_K,
    VECTOR_FORMAT,
    reciprocal_rank_fusion,
)
from .models import EMBED_DIMENSIONS
from .storage import ArchiveError, now, set_setting, setting


DOCUMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_ref TEXT,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    mime_type TEXT,
    local_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER,
    char_count INTEGER NOT NULL DEFAULT 0,
    ocr_needed INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
USING fts5(doc_id UNINDEXED, title, filename, source_type, body);
CREATE TABLE IF NOT EXISTS document_embeddings (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    chunk INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY(doc_id, chunk)
);
CREATE TABLE IF NOT EXISTS document_embedded (
    doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),
    sha256 TEXT NOT NULL
);
"""

SUPPORTED_LOCAL_EXTS = {".md", ".txt", ".pdf"}
MAX_PDF_CHARS = 250_000
_DOC_VECTOR_CACHE = {}


def setup_documents(db):
    with db:
        db.executescript(DOCUMENTS_SCHEMA)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _clean_extracted(text):
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(path):
    """Extract selectable text from a PDF using PyMuPDF. Returns (text, page_count, ocr_needed)."""
    if pymupdf is None:
        raise ArchiveError("Install PyMuPDF (pip install pymupdf) to extract PDF text.")
    try:
        doc = pymupdf.open(path)
    except Exception:
        return "", 0, 1
    try:
        pages = len(doc)
        parts = []
        total = 0
        for page in doc:
            page_text = page.get_text("text") or ""
            if page_text:
                remaining = MAX_PDF_CHARS - total
                if remaining <= 0:
                    break
                snippet = page_text[:remaining]
                parts.append(snippet)
                total += len(snippet)
        cleaned = _clean_extracted("\n\n".join(parts))
        ocr_needed = 1 if (pages > 0 and len(cleaned) < 40) else 0
        return cleaned, pages, ocr_needed
    except Exception:
        return "", 0, 1
    finally:
        doc.close()


def extract_text_file(path):
    raw = Path(path).read_bytes()
    text = _clean_extracted(raw.decode("utf-8", errors="replace"))
    return text[:MAX_PDF_CHARS], None, 0


def _upsert_document(db, doc_id, source_type, source_ref, title, filename, mime_type, local_path, sha256,
                     page_count, ocr_needed, body):
    previous = db.execute("SELECT rowid FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    if previous:
        db.execute("DELETE FROM documents_fts WHERE rowid = ?", (previous[0],))
        db.execute(
            """UPDATE documents SET source_type=?, source_ref=?, title=?, filename=?, mime_type=?,
               local_path=?, sha256=?, page_count=?, char_count=?, ocr_needed=?, updated_at=?, body=?
               WHERE doc_id=?""",
            (source_type, source_ref, title, filename, mime_type, local_path, sha256,
             page_count, len(body), ocr_needed, now(), body, doc_id),
        )
        rowid = previous[0]
    else:
        cursor = db.execute(
            """INSERT INTO documents
               (doc_id, source_type, source_ref, title, filename, mime_type, local_path, sha256,
                page_count, char_count, ocr_needed, updated_at, body)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (doc_id, source_type, source_ref, title, filename, mime_type, local_path, sha256,
             page_count, len(body), ocr_needed, now(), body),
        )
        rowid = cursor.lastrowid
    db.execute(
        "INSERT INTO documents_fts(rowid, doc_id, title, filename, source_type, body) VALUES (?, ?, ?, ?, ?, ?)",
        (rowid, doc_id, title, filename, source_type, body),
    )


def _delete_document(db, doc_id):
    row = db.execute("SELECT rowid FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    if row:
        db.execute("DELETE FROM documents_fts WHERE rowid = ?", (row[0],))
        db.execute("DELETE FROM document_embeddings WHERE doc_id = ?", (doc_id,))
        db.execute("DELETE FROM document_embedded WHERE doc_id = ?", (doc_id,))
        db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))


def sync_documents(root, db, progress=print):
    """Extract and FTS-index email PDF/text attachments and standalone files in root/documents/."""
    setup_documents(db)
    root = Path(root).expanduser().resolve()
    existing = {
        row[0]: row[1]
        for row in db.execute("SELECT doc_id, sha256 FROM documents")
    }

    added_or_updated = 0
    ocr_flagged = 0
    skipped = 0

    # 1. Email attachments (PDF, Markdown, plain text)
    rows = db.execute(
        """
        SELECT m.id, m.attachments, COALESCE(t.subject, '') AS subject, COALESCE(m.date_utc, '') AS date_utc
        FROM messages m LEFT JOIN text_index t ON t.id = m.id
        WHERE m.attachments != '[]'
        ORDER BY m.id
        """
    ).fetchall()

    batch = []
    for row in rows:
        mid = row["id"]
        subject = row["subject"] or "(No subject)"
        try:
            attachments = json.loads(row["attachments"] or "[]")
        except (ValueError, TypeError):
            continue
        for idx_num, att in enumerate(attachments):
            filename = (att.get("filename") or "").strip()
            mime = (att.get("mime_type") or "").strip().lower()
            rel_path = att.get("path")
            if not rel_path:
                continue
            ext = Path(filename).suffix.lower()
            is_pdf = ext == ".pdf" or "pdf" in mime
            is_text = ext in {".md", ".txt"} or mime in {"text/plain", "text/markdown"}
            if not (is_pdf or is_text):
                continue
            full_path = root / rel_path
            if not full_path.is_file():
                continue
            doc_id = f"att:{mid}:{rel_path}"
            sha = att.get("sha256") or _sha256_file(full_path)
            if existing.get(doc_id) == sha:
                skipped += 1
                continue
            if is_pdf:
                body, pages, ocr_needed = extract_pdf_text(full_path)
                mime_out = mime or "application/pdf"
            else:
                body, pages, ocr_needed = extract_text_file(full_path)
                mime_out = mime or "text/plain"
            title = f"{filename} — {subject}" if filename else subject
            batch.append((doc_id, "email_attachment", mid, title, filename or full_path.name,
                          mime_out, rel_path, sha, pages, ocr_needed, body))
            if ocr_needed:
                ocr_flagged += 1
            if len(batch) >= 50:
                with db:
                    for item in batch:
                        _upsert_document(db, *item)
                added_or_updated += len(batch)
                batch.clear()
                if progress:
                    progress(f"Documents index · {added_or_updated:,} added/updated ({skipped:,} unchanged)")

    if batch:
        with db:
            for item in batch:
                _upsert_document(db, *item)
        added_or_updated += len(batch)
        batch.clear()

    # 2. Standalone files in root/documents/
    docs_dir = root / "documents"
    seen_local = set()
    if docs_dir.is_dir():
        for file_path in sorted(docs_dir.rglob("*")):
            if not file_path.is_file() or any(part.startswith(".") for part in file_path.relative_to(docs_dir).parts):
                continue
            ext = file_path.suffix.lower()
            if ext not in SUPPORTED_LOCAL_EXTS:
                continue
            rel_path = str(file_path.relative_to(root))
            doc_id = f"doc:{rel_path}"
            seen_local.add(doc_id)
            sha = _sha256_file(file_path)
            if existing.get(doc_id) == sha:
                skipped += 1
                continue
            if ext == ".pdf":
                body, pages, ocr_needed = extract_pdf_text(file_path)
                mime_out = "application/pdf"
            else:
                body, pages, ocr_needed = extract_text_file(file_path)
                mime_out = "text/markdown" if ext == ".md" else "text/plain"
            title = file_path.stem.replace("-", " ").replace("_", " ").strip() or file_path.name
            if ext == ".md":
                for line in body.splitlines()[:10]:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break
            with db:
                _upsert_document(db, doc_id, "local_document", rel_path, title, file_path.name,
                                 mime_out, rel_path, sha, pages, ocr_needed, body)
            added_or_updated += 1
            if ocr_needed:
                ocr_flagged += 1

    # Remove deleted local documents
    stale_local = [
        row[0] for row in db.execute("SELECT doc_id FROM documents WHERE source_type = 'local_document'")
        if row[0] not in seen_local
    ]
    if stale_local:
        with db:
            for doc_id in stale_local:
                _delete_document(db, doc_id)

    if progress:
        progress(f"Documents index ready · {added_or_updated:,} added/updated · {skipped:,} unchanged · {ocr_flagged:,} image-only PDFs")
    return added_or_updated


def chunk_document(row):
    """Chunk Markdown by headings where possible, otherwise overlapping 3,500-char windows."""
    header = f"{row['title'][:250]}\n{row['filename'][:200]}"
    body = row["body"] or ""
    if not body:
        return [header]
    if (row["filename"] or "").lower().endswith(".md") and len(body) > 800:
        sections = re.split(r"(?m)(?=^#{2,3}\s+)", body)
        chunks = []
        buf = ""
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            if len(sec) > 3500:
                if buf:
                    chunks.append(f"{header}\n{buf}")
                    buf = ""
                for start in range(0, max(1, len(sec) - 200), 3300):
                    chunks.append(f"{header}\n{sec[start:start + 3500]}")
            elif len(buf) + len(sec) + 2 <= 3200:
                buf = f"{buf}\n\n{sec}".strip()
            else:
                if buf:
                    chunks.append(f"{header}\n{buf}")
                buf = sec
        if buf:
            chunks.append(f"{header}\n{buf}")
        if chunks:
            return chunks
    if len(body) <= 3500:
        return [f"{header}\n{body}"]
    return [f"{header}\n{body[start:start + 3500]}" for start in range(0, len(body) - 200, 3300)]


def sync_document_embeddings(root, db, ollama, model, progress=print):
    sync_documents(root, db, progress)
    config = {"model": model, "digest": ollama.model_digest(model), "version": 1}
    if setting(db, "document_embedding") != config:
        with db:
            db.execute("DELETE FROM document_embeddings")
            db.execute("DELETE FROM document_embedded")
            set_setting(db, "document_embedding", config)
    count = 0
    while True:
        rows = db.execute("""
            SELECT d.* FROM documents d LEFT JOIN document_embedded e ON e.doc_id = d.doc_id
            WHERE d.sha256 IS NOT e.sha256 ORDER BY d.doc_id LIMIT 12
        """).fetchall()
        if not rows:
            break
        jobs = [(row["doc_id"], number, chunk) for row in rows
                for number, chunk in enumerate(chunk_document(row))]
        vectors = []
        for offset in range(0, len(jobs), 16):
            vectors.extend(ollama.embed(model, [job[2] for job in jobs[offset:offset + 16]]))
        with db:
            db.executemany("DELETE FROM document_embeddings WHERE doc_id = ?", ((row["doc_id"],) for row in rows))
            db.executemany("INSERT INTO document_embeddings VALUES (?, ?, ?)", (
                (job[0], job[1], VECTOR_FORMAT.pack(*vector)) for job, vector in zip(jobs, vectors)
            ))
            db.executemany("INSERT OR REPLACE INTO document_embedded VALUES (?, ?)",
                           ((row["doc_id"], row["sha256"]) for row in rows))
        count += len(rows)
        if progress:
            progress(f"Document semantic index · {count:,} documents added or updated")
    return count


def _doc_cache_key(db, config):
    db_file = db.execute("PRAGMA database_list").fetchone()[2] or f":memory:{id(db)}"
    count, max_id = db.execute("SELECT COUNT(*), MAX(doc_id) FROM document_embedded").fetchone()
    return db_file, (config.get("digest"), config.get("model"), count, max_id)


def _load_doc_matrix(db, config):
    db_file, version = _doc_cache_key(db, config)
    cached = _DOC_VECTOR_CACHE.get(db_file)
    if cached and cached[0] == version:
        return cached[1], cached[2]
    rows = db.execute("""
        SELECT e.doc_id, e.vector FROM document_embeddings e
        JOIN document_embedded v ON v.doc_id = e.doc_id
        JOIN documents d ON d.doc_id = e.doc_id AND d.sha256 = v.sha256
        ORDER BY e.doc_id, e.chunk
    """).fetchall()
    if not rows:
        ids, matrix = [], np.empty((0, EMBED_DIMENSIONS), dtype=np.float32)
    else:
        ids = [row[0] for row in rows]
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype="<f4").reshape(len(rows), EMBED_DIMENSIONS)
    _DOC_VECTOR_CACHE[db_file] = (version, ids, matrix)
    return ids, matrix


def _doc_semantic_rank(db, text, where, args, ollama, limit=RESULT_LIMIT):
    config = setting(db, "document_embedding")
    if not config:
        raise ArchiveError("Run index-docs --semantic to build the document semantic index.")
    if ollama.model_digest(config["model"]) != config["digest"]:
        raise ArchiveError("The document embedding model changed. Run index-docs --semantic to rebuild.")
    query = "Instruct: Retrieve document passages relevant to the query\nQuery: " + text
    vector = ollama.embed(config["model"], [query])[0]

    if np is not None:
        allowed = (
            {row[0] for row in db.execute(f"SELECT d.doc_id FROM documents d {where}", args)}
            if where else None
        )
        if allowed is not None and not allowed:
            return []
        ids, matrix = _load_doc_matrix(db, config)
        if not len(ids):
            return []
        qvec = np.asarray(vector, dtype=np.float32)
        chunk_scores = (matrix @ qvec).tolist()
        best = {}
        for did, score in zip(ids, chunk_scores):
            if allowed is None or did in allowed:
                prev = best.get(did)
                if prev is None or score > prev:
                    best[did] = score
        return heapq.nlargest(limit, ((score, did) for did, score in best.items()))

    candidates = db.execute(f"""
        SELECT e.doc_id, e.vector FROM documents d
        JOIN document_embeddings e ON e.doc_id = d.doc_id
        JOIN document_embedded v ON v.doc_id = d.doc_id AND v.sha256 = d.sha256
        {where} ORDER BY e.doc_id, e.chunk
    """, args)
    scores = ((max(DOT(vector, VECTOR_FORMAT.unpack(row["vector"])) for row in chunks), did)
              for did, chunks in groupby(candidates, key=lambda row: row["doc_id"]))
    return heapq.nlargest(limit, scores)


def _doc_keyword_rank(db, text, where, args, limit=HYBRID_CANDIDATES, relax_or=False):
    terms = re.findall(r"[^\W_]+", text, flags=re.UNICODE)[:30]
    if not terms:
        return []
    extra = "AND" if where else "WHERE"
    sql = f"""SELECT d.doc_id FROM documents_fts
        JOIN documents d ON d.doc_id = documents_fts.doc_id
        {where} {extra} documents_fts MATCH ? ORDER BY bm25(documents_fts), d.doc_id LIMIT ?"""
    match_and = " AND ".join(f'"{term}"' for term in terms)
    ids = [row[0] for row in db.execute(sql, (*args, match_and, limit))]
    if relax_or and len(terms) > 1 and len(ids) < 5:
        match_or = " OR ".join(f'"{term}"' for term in terms)
        seen = set(ids)
        for row in db.execute(sql, (*args, match_or, limit)):
            if row[0] not in seen:
                seen.add(row[0])
                ids.append(row[0])
                if len(ids) >= limit:
                    break
    return ids


def search_documents(db, filters, ollama=None):
    """Search extracted email attachments and local documents via keyword, semantic, or hybrid RRF."""
    has_table = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
    ).fetchone()
    if not has_table:
        return []

    text = (filters.get("q") or "").strip()
    mode = (filters.get("mode") or "keyword").strip().lower()
    limit = max(1, min(int(filters.get("limit") or 20), RESULT_LIMIT))

    clauses, args = [], []
    if filters.get("source_type"):
        clauses.append("d.source_type = ?")
        args.append(filters["source_type"])
    where = "WHERE " + " AND ".join(clauses) if clauses else ""

    fields = "d.doc_id, d.source_type, d.source_ref, d.title, d.filename, d.mime_type, d.local_path, d.page_count, d.char_count, d.ocr_needed, d.updated_at, substr(d.body, 1, 320) AS preview"

    if text and mode == "semantic":
        ranked = _doc_semantic_rank(db, text, where, args, ollama, limit=limit)
        return [
            dict(db.execute(f"SELECT {fields} FROM documents d WHERE d.doc_id = ?", (did,)).fetchone(),
                 similarity=score)
            for score, did in ranked
        ]

    if text and mode == "hybrid":
        bm25_ids = _doc_keyword_rank(db, text, where, args, limit=HYBRID_CANDIDATES, relax_or=True)
        sem_ranked = _doc_semantic_rank(db, text, where, args, ollama, limit=HYBRID_CANDIDATES)
        fused = reciprocal_rank_fusion(bm25_ids, sem_ranked, k=RRF_K, limit=limit)
        results = []
        for entry in fused:
            row = db.execute(f"SELECT {fields} FROM documents d WHERE d.doc_id = ?", (entry["id"],)).fetchone()
            if row:
                item = dict(row)
                item["rrf_score"] = entry["rrf_score"]
                if entry["similarity"] is not None:
                    item["similarity"] = entry["similarity"]
                if entry["bm25_rank"] is not None:
                    item["bm25_rank"] = entry["bm25_rank"]
                if entry["semantic_rank"] is not None:
                    item["semantic_rank"] = entry["semantic_rank"]
                results.append(item)
        return results

    if text:
        ids = _doc_keyword_rank(db, text, where, args, limit=limit, relax_or=False)
        return [
            dict(db.execute(f"SELECT {fields} FROM documents d WHERE d.doc_id = ?", (did,)).fetchone())
            for did in ids
        ]

    rows = db.execute(f"SELECT {fields} FROM documents d {where} ORDER BY d.updated_at DESC, d.doc_id LIMIT ?", (*args, limit)).fetchall()
    return [dict(r) for r in rows]
