import json
import math
import tempfile
import unittest
from pathlib import Path

import pymupdf

from email_archive import documents as docs_mod
from email_archive import index as idx
from email_archive import mcp_server
from email_archive.models import EMBED_DIMENSIONS
from email_archive.storage import database


class FakeOllama:
    def model_digest(self, model):
        return f"digest:{model}"

    def embed(self, model, texts):
        out = []
        for text in texts:
            vec = [0.0] * EMBED_DIMENSIONS
            low = text.lower()
            if "telescope" in low or "eyepiece" in low:
                vec[0] = 1.0
            elif "workshop" in low or "kiln" in low:
                vec[1] = 1.0
            else:
                vec[2] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            out.append([x / norm for x in vec])
        return out


class DocumentIndexTests(unittest.TestCase):
    def test_pdf_and_markdown_sync_hybrid_search_and_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create a real single-page PDF attachment
            att_dir = root / "attachments" / "m1"
            att_dir.mkdir(parents=True)
            pdf_path = att_dir / "1.2.bin"
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "Workshop Invoice\nKiln rental $111.50\nFictional Clay Company glaze $33.44")
            pdf.save(pdf_path)
            pdf.close()

            # Create a standalone Markdown document
            docs_dir = root / "documents"
            docs_dir.mkdir(parents=True)
            md_path = docs_dir / "telescope-notes.md"
            md_path.write_text(
                "# Telescope Notes\n\n"
                "## Eyepieces\n\n"
                "### Wide field eyepiece\n"
                "Bought Jan 1 2021 from Example Optics, 1-year warranty.\n",
                encoding="utf-8",
            )

            db = database(root)
            idx.setup(db)
            atts = [{"filename": "workshop_invoice.pdf", "mime_type": "application/pdf", "path": "attachments/m1/1.2.bin"}]
            with db:
                db.execute(
                    "INSERT INTO messages VALUES ('m1', 't1', NULL, 1000, '2021-01-04T00:00:00+00:00', '2021-01-04T00:00:00+00:00', 'originals/m1.eml', 100, 'sha1', '{}', ?, '[]')",
                    (json.dumps(atts),),
                )
                db.execute(
                    "INSERT INTO text_index VALUES ('m1', 'sha1', 'Workshop invoice', 'agent@example.com', 'me@example.com', 'Attached invoice.')"
                )

            # First sync indexes both PDF attachment and local Markdown
            ollama = FakeOllama()
            n_embedded = docs_mod.sync_document_embeddings(root, db, ollama, "fake-embed", progress=None)
            self.assertEqual(n_embedded, 2)

            # Second sync is idempotent (0 new work)
            n_again = docs_mod.sync_document_embeddings(root, db, ollama, "fake-embed", progress=None)
            self.assertEqual(n_again, 0)

            # Keyword search inside extracted PDF text
            pdf_hits = docs_mod.search_documents(db, {"q": "111.50", "mode": "keyword"})
            self.assertEqual(len(pdf_hits), 1)
            self.assertEqual(pdf_hits[0]["source_type"], "email_attachment")
            self.assertEqual(pdf_hits[0]["source_ref"], "m1")

            # Hybrid search finds standalone Markdown telescope notes
            note_hits = docs_mod.search_documents(db, {"q": "telescope eyepiece warranty", "mode": "hybrid"}, ollama=ollama)
            self.assertEqual(note_hits[0]["source_type"], "local_document")
            self.assertEqual(note_hits[0]["filename"], "telescope-notes.md")
            self.assertIn("rrf_score", note_hits[0])

            # MCP search_documents and read_document work end-to-end
            s_resp = mcp_server._handle_request(
                root,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_documents", "arguments": {"query": "Fictional Clay Company", "mode": "keyword"}}},
            )
            s_data = json.loads(s_resp["result"]["content"][0]["text"])
            self.assertEqual(s_data["returned"], 1)
            doc_id = s_data["results"][0]["doc_id"]

            r_resp = mcp_server._handle_request(
                root,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_document", "arguments": {"doc_id": doc_id}}},
            )
            r_data = json.loads(r_resp["result"]["content"][0]["text"])
            self.assertIn("33.44", r_data["body"])
            self.assertEqual(r_data["local_path"], str(pdf_path.resolve()))

            # Deleting local Markdown removes it cleanly on next sync
            md_path.unlink()
            docs_mod.sync_documents(root, db, progress=None)
            remaining = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            self.assertEqual(remaining, 1)
            db.close()


if __name__ == "__main__":
    unittest.main()
