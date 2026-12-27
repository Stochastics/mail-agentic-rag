"""Safe, archive-verified Gmail cleanup and programmatic .eml restore."""

import base64
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from .exporter import check_account
from .gmail import API, Gmail, GmailError, RATE_LIMIT_REASONS, RETRY_CODES, error_reasons
from .storage import ArchiveError, atomic_write


WRITE_SCOPE = "https://mail.google.com/"
CLEANUP_TOKEN = "cleanup_token.json"


class GmailWrite(Gmail):
    def post(self, operation, path, payload=None, params=None):
        for attempt in range(self.attempts):
            try:
                response = self.session.post(f"{API}/{path}", json=payload, params=params, timeout=(15, 120))
                if response.status_code in {200, 204}:
                    return response.json() if response.content else {}
                reasons = error_reasons(response)
                error = GmailError(response.status_code, operation, reasons)
                if response.status_code == 401:
                    raise ArchiveError("Gmail write authorization expired. Re-run to reauthorize.")
                limited = response.status_code == 403 and RATE_LIMIT_REASONS.intersection(reasons)
                if response.status_code not in RETRY_CODES and not limited:
                    raise error
            except self.refresh_errors as exc:
                if not exc.retryable:
                    raise ArchiveError("Gmail write authorization expired or was revoked.") from None
                error = ArchiveError(f"Gmail {operation} could not refresh authorization.")
            except self.transport_errors:
                error = ArchiveError(f"Gmail {operation} failed due to a connection error or timeout.")
            if attempt == self.attempts - 1:
                raise error
            self.sleep(min(60, 2 ** attempt))

    def delete(self, operation, path):
        for attempt in range(self.attempts):
            try:
                response = self.session.delete(f"{API}/{path}", timeout=(15, 120))
                if response.status_code in {200, 204}:
                    return {}
                reasons = error_reasons(response)
                error = GmailError(response.status_code, operation, reasons)
                if response.status_code == 401:
                    raise ArchiveError("Gmail write authorization expired. Re-run to reauthorize.")
                limited = response.status_code == 403 and RATE_LIMIT_REASONS.intersection(reasons)
                if response.status_code not in RETRY_CODES and not limited:
                    raise error
            except self.refresh_errors as exc:
                if not exc.retryable:
                    raise ArchiveError("Gmail write authorization expired or was revoked.") from None
                error = ArchiveError(f"Gmail {operation} could not refresh authorization.")
            except self.transport_errors:
                error = ArchiveError(f"Gmail {operation} failed due to a connection error or timeout.")
            if attempt == self.attempts - 1:
                raise error
            self.sleep(min(60, 2 ** attempt))

    def search_ids(self, query):
        ids = []
        token = None
        while True:
            params = {"includeSpamTrash": "true", "maxResults": 500, "q": query}
            if token:
                params["pageToken"] = token
            page = self.get("search messages", "messages", **params)
            ids.extend(item["id"] for item in page.get("messages", []))
            token = page.get("nextPageToken")
            if not token:
                return ids

    def list_all_ids(self):
        ids = []
        token = None
        while True:
            page = self.list_page("messages", token)
            ids.extend(item["id"] for item in page.get("messages", []))
            token = page.get("nextPageToken")
            if not token:
                return ids

    def batch_trash(self, ids):
        return self.post("batch trash", "messages/batchModify", {
            "ids": list(ids),
            "addLabelIds": ["TRASH"],
            "removeLabelIds": ["INBOX", "UNREAD"],
        })

    def batch_delete(self, ids):
        return self.post("batch delete", "messages/batchDelete", {"ids": list(ids)})

    def delete_label(self, label_id):
        return self.delete("delete label", f"labels/{quote(label_id, safe='')}")

    def create_label(self, name):
        return self.post("create label", "labels", {
            "name": name,
            "labelListVisibility": "labelShow",
            "messageListVisibility": "show",
        })

    def import_raw(self, raw_bytes, label_ids=()):
        payload = {"raw": base64.urlsafe_b64encode(raw_bytes).decode("ascii")}
        if label_ids:
            payload["labelIds"] = list(label_ids)
        return self.post(
            "import message",
            "messages/import",
            payload,
            params={"internalDateSource": "dateHeader", "neverMarkSpam": "true"},
        )


def connect_write(root, db, reauthorize=False):
    """Connect with temporary full-access OAuth stored separately from read-only token.json."""
    try:
        from google.auth.exceptions import RefreshError, TransportError
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout
    except ImportError:
        raise ArchiveError("Install Gmail dependencies with python -m pip install -r requirements.txt.") from None

    token = root / "secrets" / CLEANUP_TOKEN
    client = root / "secrets" / "credentials.json"
    if reauthorize or not token.exists():
        if not client.is_file():
            raise ArchiveError(f"Save your desktop OAuth client file to {client}.")
        try:
            flow = InstalledAppFlow.from_client_secrets_file(client, scopes=[WRITE_SCOPE])
            creds = flow.run_local_server(
                host="127.0.0.1", port=0, access_type="offline", prompt="consent"
            )
        except Exception as exc:
            raise ArchiveError(f"Desktop write authorization failed ({type(exc).__name__}).") from None
        if WRITE_SCOPE not in set(creds.granted_scopes or creds.scopes or ()):
            raise ArchiveError("Google did not grant Gmail write scope.")
        new_token = True
    else:
        try:
            info = json.loads(token.read_bytes())
            creds = Credentials.from_authorized_user_info(info, scopes=[WRITE_SCOPE])
        except (ValueError, TypeError, AttributeError):
            raise ArchiveError("Temporary cleanup OAuth token is invalid. Re-run with --reauthorize.") from None
        new_token = False

    gmail = GmailWrite(
        AuthorizedSession(creds),
        transport_errors=(ConnectionError, Timeout, ChunkedEncodingError, TransportError),
        refresh_errors=(RefreshError,),
    )
    check_account(db, gmail.profile())
    if new_token:
        atomic_write(token, creds.to_json().encode())
    return gmail


def remove_write_token(root):
    token = root / "secrets" / CLEANUP_TOKEN
    if token.exists():
        token.unlink()
        return True
    return False


def wipe_gmail(db, gmail, keep_days=14, keep_queries=(), mode="trash", delete_labels=False,
               execute=False, progress=print):
    """Safely trash or permanently delete archived Gmail messages older than keep_days."""
    if mode not in {"trash", "delete"}:
        raise ArchiveError("Choose --mode trash or --mode delete.")
    if keep_days < 0:
        raise ArchiveError("Choose a non-negative --keep-days value.")

    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=keep_days)
    cutoff_ms = int(cutoff_dt.timestamp() * 1000)

    archived = {}
    for row in db.execute("SELECT id, internal_date_ms, date_utc FROM messages"):
        archived[row["id"]] = (row["internal_date_ms"], row["date_utc"])

    progress("Scanning live Gmail message IDs...")
    live_ids = list(dict.fromkeys(gmail.list_all_ids()))

    kept_by_query = set()
    for query in keep_queries:
        query = query.strip()
        if not query:
            continue
        matched = set(gmail.search_ids(query))
        kept_by_query.update(matched)
        progress(f"Keep query {query!r} matched {len(matched):,} messages")

    # Also protect recent messages via Gmail's own newer_than filter so even messages
    # whose local internal_date_ms is missing are never touched.
    kept_recent_gmail = set(gmail.search_ids(f"newer_than:{keep_days}d")) if keep_days > 0 else set()

    to_wipe = []
    skipped_unarchived = []
    kept_recent = 0
    kept_query = 0
    newest_wiped_utc = None

    for mid in live_ids:
        if mid in kept_by_query:
            kept_query += 1
            continue
        if mid in kept_recent_gmail:
            kept_recent += 1
            continue
        if mid not in archived:
            skipped_unarchived.append(mid)
            continue
        date_ms, date_utc = archived[mid]
        if keep_days > 0 and date_ms is not None and date_ms >= cutoff_ms:
            kept_recent += 1
            continue
        to_wipe.append(mid)
        if date_utc and (newest_wiped_utc is None or date_utc > newest_wiped_utc):
            newest_wiped_utc = date_utc

    user_labels = []
    if delete_labels:
        user_labels = [
            label for label in gmail.labels()
            if label.get("type") == "user"
        ]

    summary = {
        "mode": mode,
        "execute": execute,
        "keep_days": keep_days,
        "cutoff_utc": cutoff_dt.isoformat(),
        "live_gmail_messages": len(live_ids),
        "kept_recent": kept_recent,
        "kept_by_query": kept_query,
        "skipped_unarchived": len(skipped_unarchived),
        "to_wipe": len(to_wipe),
        "newest_wiped_utc": newest_wiped_utc,
        "user_labels_to_delete": [label["name"] for label in user_labels],
    }

    if not execute:
        progress(
            f"DRY RUN ({mode}) · {len(to_wipe):,} messages would be wiped "
            f"(newest: {newest_wiped_utc or 'none'}) · "
            f"{kept_recent:,} kept (last {keep_days}d) · {kept_query:,} kept by query · "
            f"{len(skipped_unarchived):,} skipped (not in local archive)"
        )
        if delete_labels:
            progress(f"DRY RUN · {len(user_labels)} custom user labels would be deleted")
        return summary

    done = 0
    for offset in range(0, len(to_wipe), 1000):
        batch = to_wipe[offset:offset + 1000]
        if mode == "delete":
            gmail.batch_delete(batch)
        else:
            gmail.batch_trash(batch)
        done += len(batch)
        progress(f"Gmail {mode} · {done:,}/{len(to_wipe):,} messages")
        if offset + 1000 < len(to_wipe):
            time.sleep(0.2)

    deleted_labels = 0
    for label in user_labels:
        gmail.delete_label(label["id"])
        deleted_labels += 1
    if delete_labels:
        progress(f"Deleted {deleted_labels} custom user labels")

    summary["wiped"] = done
    summary["deleted_labels"] = deleted_labels
    return summary


def restore_messages(root, db, gmail, targets=(), query=None, label_name="Restored",
                     execute=False, progress=print):
    """Programmatically re-import archived .eml files into Gmail via users.messages.import."""
    items = []
    seen = set()

    for target in targets:
        path = Path(target)
        if path.is_file():
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                items.append((path.stem, path))
            continue
        row = db.execute("SELECT id, path FROM messages WHERE id = ?", (target,)).fetchone()
        if not row:
            raise ArchiveError(f"Message ID or file not found in local archive: {target}")
        if row["id"] not in seen:
            seen.add(row["id"])
            items.append((row["id"], root / row["path"]))

    if query:
        rows = db.execute(
            "SELECT m.id, m.path FROM messages m JOIN email_fts f ON f.id = m.id "
            "WHERE email_fts MATCH ? ORDER BY m.internal_date_ms ASC",
            (query,),
        ).fetchall()
        for row in rows:
            if row["id"] not in seen:
                seen.add(row["id"])
                items.append((row["id"], root / row["path"]))

    if not items:
        raise ArchiveError("No matching messages found to restore.")

    if not execute:
        progress(f"DRY RUN restore · {len(items):,} messages matched (label: {label_name or 'none'})")
        return {"matched": len(items), "restored": 0, "execute": False}

    label_ids = []
    if label_name:
        existing = {lbl["name"]: lbl["id"] for lbl in gmail.labels()}
        label_id = existing.get(label_name)
        if not label_id:
            label_id = gmail.create_label(label_name)["id"]
        label_ids.append(label_id)

    restored = 0
    for idx, (label_key, eml_path) in enumerate(items, 1):
        raw_bytes = eml_path.read_bytes()
        gmail.import_raw(raw_bytes, label_ids=label_ids)
        restored += 1
        if idx % 10 == 0 or idx == len(items):
            progress(f"Restored · {restored:,}/{len(items):,} messages")
    return {"matched": len(items), "restored": restored, "execute": True}
