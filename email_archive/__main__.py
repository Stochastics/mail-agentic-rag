"""Gmail archive command-line interface."""

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .backup import verify_backup
from .classify import classify_all, generate_sample, rebuild_views, taxonomy
from .cleanup import connect_write, remove_write_token, restore_messages, wipe_gmail
from .documents import sync_document_embeddings, sync_documents
from .exporter import check_account, export_archive, verify_archive
from .gmail import connect
from .index import setup, sync_embeddings, sync_text
from .models import CHAT_MODEL, EMBED_MODEL, Ollama, model_client
from .s3_backup import s3_backup
from .storage import ArchiveError, archive_lock, database
from .taxonomy import active_path, adopt_proposal, propose_taxonomy, proposal_path
from .web import serve


PROJECT = Path(__file__).resolve().parent.parent


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export, organize and search a private local Gmail archive.")
    parser.add_argument("--root", type=Path, default=PROJECT, help="Archive folder (default: this project)")
    commands = parser.add_subparsers(dest="command", required=True)
    auth = commands.add_parser("auth", help="Authorize Gmail read-only access")
    auth.add_argument("--reauthorize", action="store_true")
    download = commands.add_parser("download", help="Enumerate and download Gmail or resume a run")
    download.add_argument("--refresh", action="store_true", help="Restart listing and reuse saved files")
    download.add_argument("--repair", action="store_true", help="Recheck hashes and refetch missing or damaged files")
    commands.add_parser("verify", help="Compare a fresh Gmail inventory and check local file integrity")
    backup = commands.add_parser("verify-backup", help="Verify a separately copied archive")
    backup.add_argument("folder", type=Path)
    cloud_backup = commands.add_parser("backup-s3", help="Back up to a private S3 bucket and verify a restore")
    cloud_backup.add_argument("--profile", required=True, help="AWS CLI profile for the destination account")
    cloud_backup.add_argument("--region", default="us-east-2")
    for command, help_text in (("propose-taxonomy", "Propose categories from a sample of your mail"),
                               ("sample", "Classify a stratified sample and estimate full-run costs"),
                               ("classify", "Run an approved classification across the archive")):
        model_cmd = commands.add_parser(command, help=help_text)
        model_cmd.add_argument("--model", default=CHAT_MODEL,
                               help="Local Ollama model, OpenAI model ID, or OpenRouter provider/model slug")
        model_cmd.add_argument("--thinking", action="store_true", help="Use more reasoning on a compatible model")
        if command in {"propose-taxonomy", "sample"}:
            model_cmd.add_argument("--size", type=int, default=40)
        if command in {"sample", "classify"}:
            model_cmd.add_argument("--workers", type=int, default=1,
                                   help="Concurrent model requests (default: 1)")
        if command == "sample":
            model_cmd.add_argument("--use-proposed-taxonomy", action="store_true",
                                   help="Use the taxonomy you reviewed in review/taxonomy-proposal.json")
        if command == "classify":
            model_cmd.add_argument("--approve-sample", required=True, metavar="CODE")
            model_cmd.add_argument("--limit", type=int, help="Classify at most this many new messages")
    index = commands.add_parser("index", help="Build the keyword index and optional semantic index")
    index.add_argument("--semantic", action="store_true")
    index.add_argument("--model", default=EMBED_MODEL)
    index_docs = commands.add_parser("index-docs", help="Extract and index email PDFs and standalone files in documents/")
    index_docs.add_argument("--semantic", action="store_true")
    index_docs.add_argument("--model", default=EMBED_MODEL)
    commands.add_parser("views", help="Rebuild category and review folders from saved decisions")
    ui = commands.add_parser("serve", help="Open the browser interface on this computer")
    ui.add_argument("--port", type=int, default=8765)
    wipe = commands.add_parser("wipe", help="Safely trash or delete archived Gmail messages (dry-run by default)")
    wipe.add_argument("--keep-days", type=int, default=14, help="Keep messages newer than this many days (default: 14)")
    wipe.add_argument("--keep-query", action="append", default=[],
                      help="Gmail search query to exclude from wipe (repeatable, e.g. 'from:keep@example.com')")
    wipe.add_argument("--mode", choices=("trash", "delete"), default="trash",
                      help="Move to Trash (default) or permanently batchDelete")
    wipe.add_argument("--delete-labels", action="store_true", help="Also delete custom user Gmail labels")
    wipe.add_argument("--execute", action="store_true", help="Actually modify Gmail (omit for dry run)")
    wipe.add_argument("--reauthorize", action="store_true", help="Refresh temporary Gmail write authorization")
    wipe.add_argument("--remove-write-token", action="store_true",
                      help="Delete temporary cleanup_token.json after running")
    restore = commands.add_parser("restore", help="Re-import archived .eml messages back into Gmail")
    restore.add_argument("targets", nargs="*", help="Gmail message IDs or .eml file paths")
    restore.add_argument("--query", help="Local archive search query (FTS) of messages to restore")
    restore.add_argument("--label", default="Restored", help="Gmail label to apply (default: Restored; empty for none)")
    restore.add_argument("--execute", action="store_true", help="Actually import into Gmail (omit for dry run)")
    restore.add_argument("--reauthorize", action="store_true", help="Refresh temporary Gmail write authorization")
    restore.add_argument("--remove-write-token", action="store_true",
                         help="Delete temporary cleanup_token.json after running")
    args = parser.parse_args(argv)
    os.umask(0o077)
    root = args.root.expanduser().resolve()

    def progress(message):
        print(message, flush=True)

    def categories():
        active = active_path(root)
        if active.exists():
            return taxonomy(active)
        custom = root / "taxonomy.json"
        return taxonomy(custom if custom.exists() else PROJECT / "taxonomy.json")

    try:
        if args.command == "serve":
            with archive_lock(root), closing(database(root)) as db:
                sync_text(root, db, progress)
            serve(root, categories, args.port)
            return 0
        with archive_lock(root), closing(database(root)) as db:
            if args.command == "auth":
                connect(root, interactive=True, reauthorize=args.reauthorize,
                        verify_account=lambda profile: check_account(db, profile))
                progress("Gmail read-only authorization is ready.")
                return 0
            if args.command == "download":
                complete = export_archive(root, db, connect(root), args.refresh, args.repair, progress)
                progress(f"Export manifest · {root / 'manifests' / 'export.json'}")
            elif args.command == "verify":
                complete = verify_archive(root, db, connect(root), progress)
                progress(f"Verification report · {root / 'manifests' / 'verification.json'}")
            elif args.command == "verify-backup":
                complete = verify_backup(root, db, args.folder.expanduser().resolve())
                progress(f"Backup verification {'passed' if complete else 'needs attention'} · "
                         f"{root / 'manifests' / 'backup-verification.json'}")
            elif args.command == "backup-s3":
                complete = s3_backup(root, db, args.profile, args.region, progress)
            elif args.command == "index":
                if args.semantic:
                    indexed = sync_embeddings(root, db, Ollama(), args.model, progress)
                else:
                    indexed = sync_text(root, db, progress)
                progress(f"Index ready · {indexed:,} messages added or updated")
                complete = True
            elif args.command == "index-docs":
                if args.semantic:
                    indexed = sync_document_embeddings(root, db, Ollama(), args.model, progress)
                else:
                    indexed = sync_documents(root, db, progress)
                progress(f"Document index ready · {indexed:,} documents added or updated")
                complete = True
            elif args.command in {"propose-taxonomy", "sample"}:
                if args.size < 1:
                    raise ArchiveError("Choose a positive sample size.")
                client = model_client(args.model)
                if args.command == "propose-taxonomy":
                    report = propose_taxonomy(root, db, client, args.model, args.thinking, args.size, progress)
                    progress(f"Review the proposed categories in the browser or at {proposal_path(root)}")
                    progress(f"Proposed {len(report['categories'])} categories from {report['sample_size']} messages")
                    return 0
                if args.workers < 1:
                    raise ArchiveError("Choose a positive worker count.")
                mapping = adopt_proposal(root) if args.use_proposed_taxonomy else categories()
                active = active_path(root)
                excluded = json.loads(active.read_bytes()).get("sample_ids", []) if active.exists() else ()
                report = generate_sample(root, db, client, args.model, args.thinking, mapping,
                                         args.size, progress, excluded, workers=args.workers)
                rebuild_views(root, db, mapping)
                progress(f"Review the sample in the browser or at {root / 'review' / 'classification-sample.json'}")
                progress(f"Estimated full run · {report['estimated_total_hours']:.2f} hours · "
                         f"${report['estimated_model_api_cost_usd']:.2f} in model API fees")
                complete = True
            elif args.command == "classify":
                if args.limit is not None and args.limit < 1:
                    raise ArchiveError("Choose a positive batch size.")
                if args.workers < 1:
                    raise ArchiveError("Choose a positive worker count.")
                mapping = categories()
                classify_all(root, db, model_client(args.model), args.model, args.thinking, mapping,
                             args.approve_sample, progress, args.limit, workers=args.workers)
                rebuild_views(root, db, mapping)
                complete = True
            elif args.command == "wipe":
                gmail_write = connect_write(root, db, reauthorize=args.reauthorize)
                wipe_gmail(db, gmail_write, keep_days=args.keep_days, keep_queries=args.keep_query,
                           mode=args.mode, delete_labels=args.delete_labels,
                           execute=args.execute, progress=progress)
                if args.remove_write_token and remove_write_token(root):
                    progress("Removed temporary Gmail write token.")
                complete = True
            elif args.command == "restore":
                if not args.targets and not args.query:
                    raise ArchiveError("Pass message IDs, .eml paths, or --query to restore.")
                gmail_write = connect_write(root, db, reauthorize=args.reauthorize) if args.execute else None
                restore_messages(root, db, gmail_write, targets=args.targets, query=args.query,
                                 label_name=args.label or None, execute=args.execute, progress=progress)
                if args.remove_write_token and remove_write_token(root):
                    progress("Removed temporary Gmail write token.")
                complete = True
            else:
                setup(db)
                rebuild_views(root, db, categories())
                progress("Category and review folders are ready.")
                complete = True
            return 0 if complete else 1
    except KeyboardInterrupt:
        print("Interrupted. Saved progress can be resumed.", file=sys.stderr)
        return 130
    except (ArchiveError, OSError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
