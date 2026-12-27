"""SQLite full-text search and local semantic index."""

import hashlib
import heapq
import json
import math
import re
import struct
from itertools import groupby

try:
    import numpy as np
except ImportError:
    np = None

from .content import read_content
from .models import EMBED_DIMENSIONS
from .storage import ArchiveError, json_text, setting, set_setting


ANALYSIS_SCHEMA = """
CREATE TABLE IF NOT EXISTS text_index (
    id TEXT PRIMARY KEY REFERENCES messages(id), sha256 TEXT NOT NULL,
    subject TEXT NOT NULL, sender TEXT NOT NULL, recipients TEXT NOT NULL, body TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS email_fts
USING fts5(id UNINDEXED, subject, sender, recipients, body, filenames);
CREATE TABLE IF NOT EXISTS classification (
    id TEXT PRIMARY KEY REFERENCES messages(id), input_hash TEXT NOT NULL, result TEXT NOT NULL,
    category TEXT NOT NULL, disposition TEXT NOT NULL, confidence REAL NOT NULL,
    model TEXT NOT NULL, prompt_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS human_review (
    id TEXT PRIMARY KEY REFERENCES messages(id), disposition TEXT NOT NULL, reviewed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id TEXT NOT NULL REFERENCES messages(id), chunk INTEGER NOT NULL, vector BLOB NOT NULL,
    PRIMARY KEY(id, chunk)
);
CREATE TABLE IF NOT EXISTS embedded (
    id TEXT PRIMARY KEY REFERENCES messages(id), sha256 TEXT NOT NULL
);
"""
VECTOR_FORMAT = struct.Struct(f"<{EMBED_DIMENSIONS}f")
DOT = getattr(math, "sumprod", lambda a, b: sum(x * y for x, y in zip(a, b)))
RESULT_LIMIT = 50
HYBRID_CANDIDATES = 150
RRF_K = 60
_VECTOR_CACHE = {}


def setup(db):
    with db:
        db.executescript(ANALYSIS_SCHEMA)


def sync_text(root, db, progress=print):
    setup(db)
    scanned = 0
    last_id = ""
    while True:
        rows = db.execute("""
            SELECT m.id, m.path, m.attachments, m.sha256 FROM messages m
            LEFT JOIN text_index t ON t.id = m.id
            WHERE (t.sha256 IS NULL OR t.sha256 != m.sha256) AND m.id > ?
            ORDER BY m.id LIMIT 200
        """, (last_id,)).fetchall()
        if not rows:
            break
        with db:
            for row in rows:
                last_id = row["id"]
                msg = read_content(root, row)
                fields = (msg["subject"], msg["sender"], msg["recipients"], msg["body"])
                names = " ".join(part["filename"] for part in json.loads(row["attachments"]))
                previous = db.execute("SELECT rowid FROM text_index WHERE id = ?", (last_id,)).fetchone()
                if previous:
                    db.execute("DELETE FROM email_fts WHERE rowid = ?", (previous[0],))
                    db.execute("UPDATE text_index SET sha256=?, subject=?, sender=?, recipients=?, body=? WHERE id=?",
                               (row["sha256"], *fields, last_id))
                    index_id = previous[0]
                else:
                    cursor = db.execute("INSERT INTO text_index VALUES (?, ?, ?, ?, ?, ?)",
                                        (last_id, row["sha256"], *fields))
                    index_id = cursor.lastrowid
                db.execute("INSERT INTO email_fts(rowid,id,subject,sender,recipients,body,filenames) "
                           "VALUES (?, ?, ?, ?, ?, ?, ?)", (index_id, last_id, *fields, names))
                scanned += 1
        progress(f"Keyword index · {scanned:,} messages added or updated")
    return scanned


def chunk_text(row):
    title = f"{row['subject'][:250]}\n{row['sender'][:200]}\n{row['recipients'][:200]}"
    body = row["body"]
    if len(body) <= 3500:
        return [f"{title}\n{body}"]
    return [f"{title}\n{body[start:start + 3500]}" for start in range(0, len(body) - 200, 3300)]


def sync_embeddings(root, db, ollama, model, progress=print):
    sync_text(root, db, progress)
    config = {"model": model, "digest": ollama.model_digest(model), "version": 1}
    if setting(db, "embedding") != config:
        with db:
            db.execute("DELETE FROM embeddings")
            db.execute("DELETE FROM embedded")
            set_setting(db, "embedding", config)
    count = 0
    while True:
        rows = db.execute("""
            SELECT t.* FROM text_index t LEFT JOIN embedded e ON e.id = t.id
            WHERE t.sha256 IS NOT e.sha256 ORDER BY t.id LIMIT 12
        """).fetchall()
        if not rows:
            break
        jobs = [(row["id"], number, chunk) for row in rows
                for number, chunk in enumerate(chunk_text(row))]
        vectors = []
        for offset in range(0, len(jobs), 16):
            vectors.extend(ollama.embed(model, [job[2] for job in jobs[offset:offset + 16]]))
        with db:
            db.executemany("DELETE FROM embeddings WHERE id = ?", ((row["id"],) for row in rows))
            db.executemany("INSERT INTO embeddings VALUES (?, ?, ?)", (
                (job[0], job[1], VECTOR_FORMAT.pack(*vector)) for job, vector in zip(jobs, vectors)
            ))
            db.executemany("INSERT OR REPLACE INTO embedded VALUES (?, ?)",
                           ((row["id"], row["sha256"]) for row in rows))
        count += len(rows)
        if progress:
            progress(f"Semantic index · {count:,} messages added or updated")
    return count


BASE_QUERY = """
FROM messages m LEFT JOIN text_index t ON t.id = m.id
LEFT JOIN classification c ON c.id = m.id LEFT JOIN human_review r ON r.id = m.id
"""
RESULT_FIELDS = """
m.id, m.thread_id, m.date_utc, t.subject, t.sender, c.category,
COALESCE(r.disposition, c.disposition) AS disposition, c.confidence
"""


def _db_cache_key(db, config):
    db_file = db.execute("PRAGMA database_list").fetchone()[2] or f":memory:{id(db)}"
    count, max_id = db.execute("SELECT COUNT(*), MAX(id) FROM embedded").fetchone()
    return db_file, (config.get("digest"), config.get("model"), count, max_id)


def _load_vector_matrix(db, config):
    db_file, version = _db_cache_key(db, config)
    cached = _VECTOR_CACHE.get(db_file)
    if cached and cached[0] == version:
        return cached[1], cached[2]
    rows = db.execute("""
        SELECT e.id, e.vector FROM embeddings e
        JOIN embedded v ON v.id = e.id
        JOIN messages m ON m.id = e.id AND m.sha256 = v.sha256
        ORDER BY e.id, e.chunk
    """).fetchall()
    if not rows:
        ids, matrix = [], np.empty((0, EMBED_DIMENSIONS), dtype=np.float32)
    else:
        ids = [row[0] for row in rows]
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype="<f4").reshape(len(rows), EMBED_DIMENSIONS)
    _VECTOR_CACHE[db_file] = (version, ids, matrix)
    return ids, matrix


def _semantic_rank(db, text, where, args, ollama, limit=RESULT_LIMIT):
    config = setting(db, "embedding")
    if not config:
        raise ArchiveError("Run index --semantic to build the semantic index.")
    if ollama.model_digest(config["model"]) != config["digest"]:
        raise ArchiveError("The embedding model changed. Run index --semantic to rebuild.")
    query = "Instruct: Retrieve email passages relevant to the query\nQuery: " + text
    vector = ollama.embed(config["model"], [query])[0]

    if np is not None:
        if where:
            allowed = {
                row[0] for row in db.execute(f"SELECT m.id {BASE_QUERY} {where}", args)
            }
            if not allowed:
                return []
        else:
            allowed = None
        ids, matrix = _load_vector_matrix(db, config)
        if not len(ids):
            return []
        qvec = np.asarray(vector, dtype=np.float32)
        chunk_scores = (matrix @ qvec).tolist()
        best = {}
        if allowed is None:
            for mid, score in zip(ids, chunk_scores):
                prev = best.get(mid)
                if prev is None or score > prev:
                    best[mid] = score
        else:
            for mid, score in zip(ids, chunk_scores):
                if mid in allowed:
                    prev = best.get(mid)
                    if prev is None or score > prev:
                        best[mid] = score
        return heapq.nlargest(limit, ((score, mid) for mid, score in best.items()))

    candidates = db.execute(f"""
        SELECT e.id, e.vector {BASE_QUERY} JOIN embeddings e ON e.id = m.id
        JOIN embedded v ON v.id = m.id AND v.sha256 = m.sha256
        {where} ORDER BY e.id, e.chunk
    """, args)
    scores = ((max(DOT(vector, VECTOR_FORMAT.unpack(row["vector"])) for row in chunks), mid)
              for mid, chunks in groupby(candidates, key=lambda row: row["id"]))
    return heapq.nlargest(limit, scores)


def _keyword_rank(db, text, where, args, limit=HYBRID_CANDIDATES, relax_or=False):
    terms = re.findall(r"[^\W_]+", text, flags=re.UNICODE)[:30]
    if not terms:
        return []
    extra = "AND" if where else "WHERE"
    sql = f"""SELECT m.id FROM email_fts
        JOIN messages m ON m.id = email_fts.id LEFT JOIN text_index t ON t.id = m.id
        LEFT JOIN classification c ON c.id = m.id LEFT JOIN human_review r ON r.id = m.id
        {where} {extra} email_fts MATCH ? ORDER BY bm25(email_fts), m.id LIMIT ?"""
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


def reciprocal_rank_fusion(bm25_ids, semantic_ranked, k=RRF_K, limit=RESULT_LIMIT):
    """Combine BM25 and dense vector rankings using Reciprocal Rank Fusion."""
    scores = {}
    bm25_ranks = {}
    sem_ranks = {}
    sem_sims = {}

    for rank, mid in enumerate(bm25_ids, start=1):
        bm25_ranks[mid] = rank
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank)

    for rank, (sim, mid) in enumerate(semantic_ranked, start=1):
        sem_ranks[mid] = rank
        sem_sims[mid] = float(sim)
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [
        {
            "id": mid,
            "rrf_score": score,
            "bm25_rank": bm25_ranks.get(mid),
            "semantic_rank": sem_ranks.get(mid),
            "similarity": sem_sims.get(mid),
        }
        for mid, score in ranked
    ]


def search(db, filters, ollama=None):
    text = filters.get("q", "").strip()
    clauses, args = [], []
    for key, clause in (
        ("category", "c.category = ?"),
        ("disposition", "COALESCE(r.disposition, c.disposition) = ?"),
        ("from_date", "substr(m.date_utc, 1, 10) >= ?"),
        ("to_date", "substr(m.date_utc, 1, 10) <= ?"),
        ("label", "EXISTS(SELECT 1 FROM json_each(m.metadata, '$.labelIds') WHERE value = ?)"),
        ("tag", "EXISTS(SELECT 1 FROM json_each(c.result, '$.tags') WHERE value = ? COLLATE NOCASE)"),
    ):
        if filters.get(key):
            clauses.append(clause)
            args.append(filters[key])
    if filters.get("attachment") == "1":
        clauses.append("json_array_length(m.attachments) > 0")
    if filters.get("unreviewed") == "1":
        clauses.append("r.id IS NULL")
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    mode = filters.get("mode", "")
    if text and mode == "semantic":
        ranked = _semantic_rank(db, text, where, args, ollama, limit=RESULT_LIMIT)
        return [dict(db.execute(f"SELECT {RESULT_FIELDS} {BASE_QUERY} WHERE m.id = ?", (mid,)).fetchone(),
                     similarity=score) for score, mid in ranked], False
    if text and mode == "hybrid":
        bm25_ids = _keyword_rank(db, text, where, args, limit=HYBRID_CANDIDATES, relax_or=True)
        sem_ranked = _semantic_rank(db, text, where, args, ollama, limit=HYBRID_CANDIDATES)
        fused = reciprocal_rank_fusion(bm25_ids, sem_ranked, k=RRF_K, limit=RESULT_LIMIT)
        results = []
        for entry in fused:
            row = db.execute(f"SELECT {RESULT_FIELDS} {BASE_QUERY} WHERE m.id = ?", (entry["id"],)).fetchone()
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
        return results, False
    page = int(filters.get("page", "1") or 1)
    offset = (page - 1) * RESULT_LIMIT
    if text:
        terms = re.findall(r"[^\W_]+", text, flags=re.UNICODE)[:30]
        if not terms:
            return [], False
        match = " AND ".join(f'"{term}"' for term in terms)
        extra = "AND" if where else "WHERE"
        sql = f"""SELECT {RESULT_FIELDS} FROM email_fts
            JOIN messages m ON m.id = email_fts.id LEFT JOIN text_index t ON t.id = m.id
            LEFT JOIN classification c ON c.id = m.id LEFT JOIN human_review r ON r.id = m.id
            {where} {extra} email_fts MATCH ? ORDER BY bm25(email_fts), m.id LIMIT ? OFFSET ?"""
        args.append(match)
    else:
        sql = f"SELECT {RESULT_FIELDS} {BASE_QUERY} {where} ORDER BY m.date_utc DESC, m.id LIMIT ? OFFSET ?"
    rows = db.execute(sql, (*args, RESULT_LIMIT + 1, offset)).fetchall()
    return rows[:RESULT_LIMIT], len(rows) > RESULT_LIMIT


def archive_fingerprint(db):
    checksum = hashlib.sha256()
    for row in db.execute("SELECT * FROM messages ORDER BY id"):
        checksum.update(json_text(tuple(row)).encode())
        checksum.update(b"\n")
    return checksum.hexdigest()
