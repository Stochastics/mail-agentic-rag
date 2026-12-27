"""Private browser interface for searching and reviewing archived email."""

import hmac
import json
import re
import secrets
import sqlite3
from contextlib import closing
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

from .classify import DISPOSITIONS, sample_report, update_review_links
from .index import search
from .models import Ollama
from .storage import ArchiveError, archive_lock, database, now, setting
from .taxonomy import proposal_report


LABELS = {"keep": "Keep", "review": "Review", "junk_candidate": "Junk candidate"}
PREVIEW_TYPES = {"text/plain", "image/png", "image/jpeg", "image/gif", "image/webp"}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f6f7fb;color:#202538;font:15px system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:30px 22px}a{color:#344ac4}nav{display:flex;gap:18px;flex-wrap:wrap}
h1{font-size:28px;margin:25px 0 16px}h2{font-size:19px;margin:12px 0}
form,.card{background:white;border:1px solid #dbe0ec;border-radius:12px;padding:16px;margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
label{display:block;font-size:13px;color:#404862}input,select,button{width:100%;padding:8px;border:1px solid #bfc7da;
border-radius:6px;background:white;color:inherit;font:inherit;margin-top:4px}input[type=checkbox]{width:auto}
button{width:auto;background:#344ac4;color:white;border-color:#344ac4;cursor:pointer}
.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center}.muted{color:#495675}.card p{margin:8px 0}
table{width:100%;border-collapse:collapse;background:white}th,td{text-align:left;padding:10px;border-bottom:1px solid #dbe0ec}
th{background:#edf0f8}.table-wrap{overflow-x:auto}.msg{white-space:pre-wrap;overflow-wrap:anywhere;color:#262b3d}
.pagination{display:flex;gap:20px;margin:20px 0}code{overflow-wrap:anywhere}
a:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #344ac4;outline-offset:2px}
"""


def h(value):
    return escape(str(value if value is not None else ""), quote=True)


def category_name(key):
    return key.replace("-", " ").capitalize()


def page(title, body):
    return (f'<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{h(title)} · Email archive</title><style>{CSS}</style>'
            '<main><nav><a href="/">Search</a><a href="/?disposition=junk_candidate&amp;unreviewed=1">'
            'Junk candidates</a><a href="/?disposition=review&amp;unreviewed=1">Needs review</a>'
            f'<a href="/taxonomy">Taxonomy</a><a href="/sample">Classification sample</a></nav>'
            f'<h1>{h(title)}</h1>{body}</main></html>').encode()


def option(value, title, selected):
    return f'<option value="{h(value)}"{" selected" if value == selected else ""}>{h(title)}</option>'


def select(filters, key, title, choices):
    options = "".join(option(value, name, filters.get(key, "")) for value, name in choices)
    return f'<label>{title}<select name="{key}">{options}</select></label>'


def search_page(db, categories, filters):
    use_ollama = bool(filters.get("q")) and filters.get("mode") in {"semantic", "hybrid"}
    rows, more = search(db, filters, Ollama() if use_ollama else None)
    labels = [(row["id"], row["name"]) for row in (setting(db, "labels") or [])]
    labels = sorted({**{key: key.title() for key in ("DRAFT", "INBOX", "SENT", "SPAM", "TRASH")},
                     **dict(labels)}.items(), key=lambda label: label[1].casefold())
    category_choices = [(key, category_name(key)) for key in categories]
    form = (f'<form method="get" action="/"><div class="grid"><label>Search email'
            f'<input name="q" maxlength="500" value="{h(filters.get("q"))}"></label>'
            + select(filters, "mode", "Search mode", [("", "Keyword"), ("hybrid", "Hybrid (BM25 + Semantic)"), ("semantic", "Semantic")])
            + select(filters, "category", "Category", [("", "Any category"), *category_choices])
            + select(filters, "disposition", "Decision", [("", "Any decision"), *LABELS.items()])
            + select(filters, "label", "Gmail label", [("", "Any label"), *labels])
            + f'<label>Tag<input name="tag" maxlength="48" value="{h(filters.get("tag"))}"></label>'
            + f'<label>From date<input type="date" name="from_date" value="{h(filters.get("from_date"))}"></label>'
            + f'<label>To date<input type="date" name="to_date" value="{h(filters.get("to_date"))}"></label>'
            + '</div><div class="row"><label><input type="checkbox" name="attachment" value="1"'
            + (' checked' if filters.get("attachment") else '') + '> Has attachments</label>'
            + '<label><input type="checkbox" name="unreviewed" value="1"'
            + (' checked' if filters.get("unreviewed") else '') + '> Awaiting review</label>'
            + '<button>Search</button><a href="/">Clear filters</a></div></form>')
    if not rows:
        return form + "<p>No matching messages.</p>"
    body = [form, '<div class="table-wrap"><table><thead><tr>'
            '<th>Date (UTC)</th><th>Message</th><th>Category</th><th>Decision</th></tr></thead><tbody>']
    for row in rows:
        body.append(f'<tr><td>{h((row["date_utc"] or "")[:10])}</td><td>'
                    f'<a href="/message/{quote(row["id"], safe="")}">{h(row["subject"] or "(No subject)")}</a>'
                    f'<br><small class="muted">{h(row["sender"])}</small></td>'
                    f'<td>{h(category_name(row["category"] or ""))}</td>'
                    f'<td>{h(LABELS.get(row["disposition"], ""))}</td></tr>')
    body.append('</tbody></table></div><div class="pagination">')
    current = int(filters.get("page", "1"))
    for number, label, show in ((current - 1, "Previous page", current > 1), (current + 1, "Next page", more)):
        if show:
            query = urlencode({**filters, "page": number})
            body.append(f'<a href="/?{h(query)}">{label}</a>')
    body.append("</div>")
    return "".join(body)


def annotation(row, result):
    if not result:
        decision = "Awaiting classification"
    else:
        decision = (f'{LABELS[row["model_decision"]]} · {result["confidence"]:.0%} confidence · '
                    f'{category_name(result["primary_category"])}')
    body = f'<p><strong>{h(decision)}</strong></p>'
    if result:
        body += f'<p>{h(result["reason"])}</p>'
        body += f'<p class="muted">{h(", ".join(result["tags"]))}</p>' if result["tags"] else ""
        if result.get("model"):
            body += f'<p class="muted">Model {h(result["model"])}</p>'
    if row["human_decision"]:
        body += f'<p>Reviewed · {h(LABELS[row["human_decision"]])}</p>'
    return body


def conversation(db, mid, csrf):
    target = db.execute("SELECT thread_id FROM messages WHERE id = ?", (mid,)).fetchone()
    if not target:
        return None
    rows = db.execute("""
        SELECT m.*, t.subject, t.sender, t.recipients, t.body, c.result,
        c.disposition AS model_decision, r.disposition AS human_decision
        FROM messages m LEFT JOIN text_index t ON t.id = m.id
        LEFT JOIN classification c ON c.id = m.id LEFT JOIN human_review r ON r.id = m.id
        WHERE m.thread_id = ? ORDER BY m.internal_date_ms, m.id
    """, (target["thread_id"],))
    body = []
    for row in rows:
        mid = row["id"]
        url_id = quote(mid, safe="")
        result = json.loads(row["result"]) if row["result"] else None
        selected = row["human_decision"] or row["model_decision"] or "review"
        options = "".join(option(key, label, selected) for key, label in LABELS.items())
        parts = []
        for part in json.loads(row["attachments"]):
            url = f'/attachment/{url_id}/{h(part["part"])}'
            preview = (f' <a href="/preview/{url_id}/{h(part["part"])}">Preview</a>'
                       if part["content_type"] in PREVIEW_TYPES else "")
            parts.append(f'<li><a href="{url}">{h(part["filename"])}</a> '
                         f'<span class="muted">({part["bytes"]:,} bytes)</span>{preview}</li>')
        attachments = "<h3>Attachments</h3><ul>" + "".join(parts) + "</ul>" if parts else ""
        body.append(f'<article class="card" id="{h(mid)}"><h2>{h(row["subject"] or "(No subject)")}</h2>'
                    f'<p><strong>From</strong> {h(row["sender"])}</p><p><strong>To</strong> {h(row["recipients"])}</p>'
                    f'<p class="muted">{h(row["date_utc"])}</p>'
                    f'<p><a href="/original/{url_id}">Download original .eml</a></p>'
                    f'{annotation(row, result)}<form method="post" action="/review/{url_id}">'
                    f'<input type="hidden" name="csrf" value="{h(csrf)}"><div class="row">'
                    f'<label>Review decision<select name="decision">{options}</select></label>'
                    f'<button>Save review</button></div></form><div class="msg">{h(row["body"])}</div>'
                    f'{attachments}</article>')
    return "".join(body)


def sample_page(root):
    report = sample_report(root)
    if not report:
        return "<p>Run <code>python -m email_archive sample</code> to create a reviewable sample.</p>"
    items = [f'<p>{report["sample_size"]:,} sampled from {report["archive_size"]:,} messages.</p>'
             f'<p>Model <strong>{h(report["configuration"]["model"])}</strong> · '
             f'Estimated full run <strong>{report["estimated_total_hours"]:,.2f} hours</strong> · '
             f'Estimated model API fees <strong>${report["estimated_model_api_cost_usd"]:.2f}</strong></p>'
             f'<p>Estimated token counts · {report["estimated_total_input_tokens"]:,} input, '
             f'{report["estimated_total_output_tokens"]:,} output.</p>'
             f'<p>Approval code <code>{h(report["approval_code"])}</code></p>']
    for sample in report["results"]:
        items.append(f'<article class="card"><h2><a href="/message/{quote(sample["id"], safe="")}">'
                     f'{h(sample["subject"] or "(No subject)")}</a></h2>'
                     f'{annotation({"model_decision": sample["disposition"], "human_decision": None}, sample)}</article>')
    return "".join(items)


def taxonomy_page(root, active):
    report = proposal_report(root)
    mapping = report["categories"] if report else active
    heading = "Proposed categories" if report else "Current categories"
    info = (f'<p>{h(report["model"])} sampled {report["sample_size"]:,} archived messages.</p>'
            if report else '<p>Run <code>python -m email_archive propose-taxonomy</code> to use your own mail as examples.</p>')
    if report and mapping != active:
        info += '<p>To use these categories, run the sample command with <code>--use-proposed-taxonomy</code>.</p>'
    items = "".join(f'<dt><strong>{h(category_name(key))}</strong></dt><dd>{h(value)}</dd>'
                    for key, value in mapping.items())
    return f'{info}<h2>{heading}</h2><dl>{items}</dl>'


def handler_for(root, categories, csrf):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            # Avoid putting subjects, queries or message identifiers in terminal logs.
            pass

        def reply(self, status, content=b"", content_type="text/html; charset=utf-8", extra=()):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
            for key, value in extra:
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(content)

        def allowed_host(self):
            allowed = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") == allowed:
                return True
            self.reply(403)
            return False

        def do_GET(self):
            if not self.allowed_host():
                return
            parsed = urlsplit(self.path)
            try:
                with closing(database(root, readonly=True)) as db:
                    if parsed.path == "/":
                        query = parse_qs(parsed.query, max_num_fields=30)
                        filters = {k: v[0][:500] for k, v in query.items()}
                        requested_page = filters.get("page", "")
                        filters["page"] = requested_page if re.fullmatch(r"[1-9][0-9]{0,4}", requested_page) else "1"
                        self.reply(200, page("Email archive", search_page(db, categories(), filters)))
                        return
                    if parsed.path == "/sample":
                        self.reply(200, page("Classification sample", sample_page(root)))
                        return
                    if parsed.path == "/taxonomy":
                        self.reply(200, page("Taxonomy", taxonomy_page(root, categories())))
                        return
                    match = re.fullmatch(r"/(message|original|attachment|preview)/([^/]+)(?:/([0-9.]+))?",
                                         parsed.path)
                    if match:
                        action, url_id, pid = match.groups()
                        mid = unquote(url_id, errors="strict")
                        if action == "message" and not pid:
                            body = conversation(db, mid, csrf)
                            if body is not None:
                                self.reply(200, page("Conversation", body))
                                return
                        if action in {"original", "attachment", "preview"} and self._file(db, action, mid, pid):
                            return
                self.reply(404, page("Page unavailable", "<p>This resource could not be found.</p>"))
            except ArchiveError as exc:
                self.reply(503, page("Search unavailable", f"<p>{h(exc)}</p>"))
            except (ValueError, OSError, sqlite3.Error):
                self.reply(500, page("Archive error", "<p>The archive could not read this request.</p>"))

        def _file(self, db, action, mid, pid):
            row = db.execute("SELECT path, attachments FROM messages WHERE id = ?", (mid,)).fetchone()
            if not row:
                return False
            content_type, disposition = "application/octet-stream", "attachment"
            if action == "original" and not pid:
                path = row["path"]
                filename = path.rsplit("/", 1)[-1]
            else:
                part = next((part for part in json.loads(row["attachments"]) if part["part"] == pid), None)
                if not part:
                    return False
                filename = re.split(r"[/\\]", part["filename"])[-1] or f"attachment-{pid}"
                path = part["path"]
                if action == "preview":
                    if part["content_type"] not in PREVIEW_TYPES:
                        return False
                    content_type, disposition = part["content_type"], "inline"
            with (root / path).open("rb") as source:
                self.reply(200, source.read(), content_type, (
                    ("Content-Disposition", f"{disposition}; filename*=UTF-8''" + quote(filename, safe="")),
                ))
            return True

        def do_POST(self):
            if not self.allowed_host():
                return
            match = re.fullmatch(r"/review/([^/]+)", urlsplit(self.path).path)
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                origin = self.headers.get("Origin")
                if not match or not 0 < size < 2048 or origin not in (None, f"http://{self.headers['Host']}"):
                    self.reply(403)
                    return
                form = parse_qs(self.rfile.read(size).decode("ascii"), max_num_fields=4)
                token, decision = (form.get(key, [""])[0] for key in ("csrf", "decision"))
                if not token.isascii() or not hmac.compare_digest(token, csrf) or decision not in DISPOSITIONS:
                    self.reply(403)
                    return
                mid = unquote(match[1], errors="strict")
                with archive_lock(root), closing(database(root)) as db:
                    row = db.execute("SELECT path FROM messages WHERE id = ?", (mid,)).fetchone()
                    if not row:
                        self.reply(404)
                        return
                    with db:
                        db.execute("INSERT OR REPLACE INTO human_review VALUES (?, ?, ?)", (mid, decision, now()))
                    update_review_links(root, mid, row["path"], decision)
                url_id = quote(mid, safe="")
                self.reply(303, extra=(("Location", f"/message/{url_id}#{url_id}"),))
            except ArchiveError as exc:
                self.reply(409, page("Review unavailable", f"<p>{h(exc)}</p>"))
            except (ValueError, OSError, sqlite3.Error):
                self.reply(400, page("Review unavailable", "<p>This review could not be saved.</p>"))

    return Handler


def serve(root, categories, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), handler_for(root, categories, secrets.token_urlsafe(32)))
    with server:
        print(f"Email archive · http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
