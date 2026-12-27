"""Read-only local MCP (Model Context Protocol) stdio server for the email archive."""

import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .documents import search_documents as archive_search_documents
from .index import search as archive_search
from .models import Ollama
from .storage import ArchiveError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "email-archive", "version": "1.0.0"}


def _clean_text(text):
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _open_ro(root):
    db_path = Path(root).expanduser().resolve() / "database" / "archive.sqlite3"
    if not db_path.is_file():
        raise ArchiveError(f"Archive database not found at {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _tool_archive_stats(db, _args, _root):
    total_messages = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    total_text = db.execute("SELECT COUNT(*) FROM text_index").fetchone()[0]
    total_embedded = db.execute("SELECT COUNT(*) FROM embedded").fetchone()[0]
    total_classified = db.execute("SELECT COUNT(*) FROM classification").fetchone()[0]
    date_row = db.execute(
        "SELECT MIN(date_utc) AS oldest, MAX(date_utc) AS newest FROM messages WHERE date_utc IS NOT NULL"
    ).fetchone()
    categories = [
        {"category": row["category"], "count": row["n"]}
        for row in db.execute(
            "SELECT category, COUNT(*) AS n FROM classification GROUP BY category ORDER BY n DESC"
        )
    ]
    doc_stats = {"total_documents": 0, "documents_embedded": 0, "image_only_pdfs": 0}
    has_docs = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'").fetchone()
    if has_docs:
        doc_stats["total_documents"] = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        doc_stats["documents_embedded"] = db.execute("SELECT COUNT(*) FROM document_embedded").fetchone()[0]
        doc_stats["image_only_pdfs"] = db.execute("SELECT COUNT(*) FROM documents WHERE ocr_needed = 1").fetchone()[0]
    return {
        "total_messages": total_messages,
        "keyword_indexed": total_text,
        "semantically_embedded": total_embedded,
        "classified": total_classified,
        "oldest_date_utc": date_row["oldest"],
        "newest_date_utc": date_row["newest"],
        "categories": categories,
        **doc_stats,
    }


def _tool_search_emails(db, args, _root):
    query = (args.get("query") or "").strip()
    mode = (args.get("mode") or "keyword").strip().lower()
    if mode not in {"keyword", "semantic", "hybrid"}:
        raise ArchiveError("mode must be 'keyword', 'semantic', or 'hybrid'")
    limit = max(1, min(int(args.get("limit") or 20), 50))
    sender_filter = (args.get("sender") or "").strip()

    filters = {"q": query, "mode": mode}
    for key in ("category", "disposition", "from_date", "to_date", "tag"):
        if args.get(key):
            filters[key] = str(args[key]).strip()
    if args.get("has_attachment"):
        filters["attachment"] = "1"

    ollama = Ollama() if (mode in {"semantic", "hybrid"} and query) else None
    rows, has_more = archive_search(db, filters, ollama=ollama)

    results = []
    for row in rows:
        item = dict(row)
        if sender_filter and sender_filter.casefold() not in (item.get("sender") or "").casefold():
            continue
        body_row = db.execute(
            "SELECT substr(body, 1, 400) AS preview FROM text_index WHERE id = ?",
            (item["id"],),
        ).fetchone()
        preview = _clean_text(body_row["preview"]) if body_row else ""
        entry = {
            "id": item["id"],
            "thread_id": item["thread_id"],
            "date_utc": item["date_utc"],
            "sender": item["sender"],
            "subject": item["subject"],
            "category": item["category"],
            "disposition": item["disposition"],
            "preview": preview[:240],
        }
        if "rrf_score" in item:
            entry["rrf_score"] = round(float(item["rrf_score"]), 6)
        if "similarity" in item:
            entry["similarity"] = round(float(item["similarity"]), 4)
        if "bm25_rank" in item:
            entry["bm25_rank"] = int(item["bm25_rank"])
        if "semantic_rank" in item:
            entry["semantic_rank"] = int(item["semantic_rank"])
        results.append(entry)
        if len(results) >= limit:
            break

    return {
        "query": query,
        "mode": mode,
        "returned": len(results),
        "has_more": has_more or len(rows) > len(results),
        "results": results,
    }


def _format_message(root, row, max_chars):
    attachments = []
    try:
        for att in json.loads(row["attachments"] or "[]"):
            rel_path = att.get("path")
            local_path = str((root / rel_path).resolve()) if rel_path else None
            attachments.append({
                "filename": att.get("filename"),
                "mime_type": att.get("mime_type"),
                "size": att.get("size"),
                "local_path": local_path,
            })
    except (ValueError, TypeError):
        pass

    tags = []
    reason = None
    if row["class_result"]:
        try:
            parsed = json.loads(row["class_result"])
            tags = parsed.get("tags") or []
            reason = parsed.get("reason")
        except (ValueError, TypeError):
            pass

    body = _clean_text(row["body"] or "")
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars] + "\n...[truncated]..."

    return {
        "id": row["id"],
        "thread_id": row["thread_id"],
        "date_utc": row["date_utc"],
        "sender": row["sender"],
        "recipients": row["recipients"],
        "subject": row["subject"],
        "category": row["category"],
        "disposition": row["disposition"],
        "tags": tags,
        "classification_reason": reason,
        "attachments": attachments,
        "body": body,
        "body_truncated": truncated,
    }


def _tool_read_email(db, args, root):
    msg_id = (args.get("id") or "").strip()
    if not msg_id:
        raise ArchiveError("id is required")
    max_chars = max(500, min(int(args.get("max_chars") or 12000), 60000))
    row = db.execute(
        """
        SELECT m.id, m.thread_id, m.date_utc, m.attachments,
               t.subject, t.sender, t.recipients, t.body,
               c.category, COALESCE(r.disposition, c.disposition) AS disposition,
               c.result AS class_result
        FROM messages m
        LEFT JOIN text_index t ON t.id = m.id
        LEFT JOIN classification c ON c.id = m.id
        LEFT JOIN human_review r ON r.id = m.id
        WHERE m.id = ?
        """,
        (msg_id,),
    ).fetchone()
    if not row:
        raise ArchiveError(f"Message {msg_id!r} not found in archive.")
    return _format_message(root, row, max_chars)


def _tool_read_thread(db, args, root):
    thread_id = (args.get("thread_id") or "").strip()
    if not thread_id:
        raise ArchiveError("thread_id is required")
    max_chars = max(500, min(int(args.get("max_chars_per_message") or 4000), 20000))
    rows = db.execute(
        """
        SELECT m.id, m.thread_id, m.date_utc, m.attachments,
               t.subject, t.sender, t.recipients, t.body,
               c.category, COALESCE(r.disposition, c.disposition) AS disposition,
               c.result AS class_result
        FROM messages m
        LEFT JOIN text_index t ON t.id = m.id
        LEFT JOIN classification c ON c.id = m.id
        LEFT JOIN human_review r ON r.id = m.id
        WHERE m.thread_id = ?
        ORDER BY m.internal_date_ms ASC, m.id ASC
        LIMIT 30
        """,
        (thread_id,),
    ).fetchall()
    if not rows:
        raise ArchiveError(f"Thread {thread_id!r} not found in archive.")
    return {
        "thread_id": thread_id,
        "message_count": len(rows),
        "messages": [_format_message(root, row, max_chars) for row in rows],
    }


def _tool_search_documents(db, args, root):
    query = (args.get("query") or "").strip()
    mode = (args.get("mode") or "keyword").strip().lower()
    if mode not in {"keyword", "semantic", "hybrid"}:
        raise ArchiveError("mode must be 'keyword', 'semantic', or 'hybrid'")
    limit = max(1, min(int(args.get("limit") or 20), 50))
    filters = {"q": query, "mode": mode, "limit": limit}
    if args.get("source_type"):
        filters["source_type"] = str(args["source_type"]).strip()
    ollama = Ollama() if (mode in {"semantic", "hybrid"} and query) else None
    rows = archive_search_documents(db, filters, ollama=ollama)
    results = []
    for item in rows:
        rel_path = item.get("local_path")
        entry = {
            "doc_id": item["doc_id"],
            "source_type": item["source_type"],
            "source_ref": item["source_ref"],
            "title": item["title"],
            "filename": item["filename"],
            "mime_type": item["mime_type"],
            "local_path": str((root / rel_path).resolve()) if rel_path else None,
            "page_count": item["page_count"],
            "char_count": item["char_count"],
            "ocr_needed": bool(item["ocr_needed"]),
            "preview": _clean_text(item.get("preview") or "")[:240],
        }
        if "rrf_score" in item:
            entry["rrf_score"] = round(float(item["rrf_score"]), 6)
        if "similarity" in item:
            entry["similarity"] = round(float(item["similarity"]), 4)
        if "bm25_rank" in item:
            entry["bm25_rank"] = int(item["bm25_rank"])
        if "semantic_rank" in item:
            entry["semantic_rank"] = int(item["semantic_rank"])
        results.append(entry)
    return {"query": query, "mode": mode, "returned": len(results), "results": results}


def _tool_read_document(db, args, root):
    doc_id = (args.get("doc_id") or "").strip()
    if not doc_id:
        raise ArchiveError("doc_id is required")
    max_chars = max(500, min(int(args.get("max_chars") or 16000), 80000))
    row = db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    if not row:
        raise ArchiveError(f"Document {doc_id!r} not found in archive.")
    body = _clean_text(row["body"] or "")
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars] + "\n...[truncated]..."
    return {
        "doc_id": row["doc_id"],
        "source_type": row["source_type"],
        "source_ref": row["source_ref"],
        "title": row["title"],
        "filename": row["filename"],
        "mime_type": row["mime_type"],
        "local_path": str((root / row["local_path"]).resolve()),
        "page_count": row["page_count"],
        "char_count": row["char_count"],
        "ocr_needed": bool(row["ocr_needed"]),
        "updated_at": row["updated_at"],
        "body": body,
        "body_truncated": truncated,
    }


TOOLS = [
    {
        "name": "search_emails",
        "description": (
            "Search the owner's local Gmail archive (read-only). "
            "Use mode='keyword' (default, fast SQLite FTS5) for exact names, companies, order numbers, "
            "or subjects; mode='semantic' for conceptual queries via local Ollama embeddings; or "
            "mode='hybrid' for Reciprocal Rank Fusion (BM25 + dense semantic vectors)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text (optional if filtering by date/category/sender)."},
                "mode": {"type": "string", "enum": ["keyword", "semantic", "hybrid"], "default": "keyword"},
                "sender": {"type": "string", "description": "Optional case-insensitive substring filter on sender name/email."},
                "category": {"type": "string", "description": "Optional category slug (see archive_stats)."},
                "tag": {"type": "string", "description": "Optional classification tag."},
                "from_date": {"type": "string", "description": "Optional inclusive start date YYYY-MM-DD."},
                "to_date": {"type": "string", "description": "Optional inclusive end date YYYY-MM-DD."},
                "has_attachment": {"type": "boolean", "description": "If true, only return emails with attachments."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            },
        },
    },
    {
        "name": "read_email",
        "description": "Read the full headers, cleaned text body, tags, and attachment list of one archived email by its message id.",
        "inputSchema": {
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": {"type": "string", "description": "Gmail message id returned by search_emails."},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 60000, "default": 12000},
            },
        },
    },
    {
        "name": "read_thread",
        "description": "Read all archived messages in an email thread in chronological order by thread_id.",
        "inputSchema": {
            "type": "object",
            "required": ["thread_id"],
            "properties": {
                "thread_id": {"type": "string", "description": "Gmail thread_id returned by search_emails or read_email."},
                "max_chars_per_message": {"type": "integer", "minimum": 500, "maximum": 20000, "default": 4000},
            },
        },
    },
    {
        "name": "search_documents",
        "description": (
            "Search extracted text from archived email PDFs/attachments AND standalone personal documents "
            "(Markdown, text, PDFs in documents/). Supports keyword, semantic, and hybrid RRF modes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "mode": {"type": "string", "enum": ["keyword", "semantic", "hybrid"], "default": "keyword"},
                "source_type": {"type": "string", "enum": ["email_attachment", "local_document"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            },
        },
    },
    {
        "name": "read_document",
        "description": "Read extracted text and metadata (including exact local_path) for one indexed email PDF or standalone document by doc_id.",
        "inputSchema": {
            "type": "object",
            "required": ["doc_id"],
            "properties": {
                "doc_id": {"type": "string", "description": "Document doc_id returned by search_documents."},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 80000, "default": 16000},
            },
        },
    },
    {
        "name": "archive_stats",
        "description": "Return summary counts, date range, embedding progress, document counts, and available categories in the local email archive.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

HANDLERS = {
    "search_emails": _tool_search_emails,
    "read_email": _tool_read_email,
    "read_thread": _tool_read_thread,
    "search_documents": _tool_search_documents,
    "read_document": _tool_read_document,
    "archive_stats": _tool_archive_stats,
}


def _send(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle_request(root, msg):
    method = msg.get("method")
    req_id = msg.get("id")

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        client_version = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_version,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = HANDLERS.get(name)
        if not handler:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown tool: {name}"},
            }
        try:
            with closing(_open_ro(root)) as db:
                result = handler(db, arguments, root)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv=None):
    root = Path(argv[0]).expanduser().resolve() if argv else PROJECT_ROOT
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        response = _handle_request(root, msg)
        if response is not None:
            _send(response)


if __name__ == "__main__":
    main(sys.argv[1:])
