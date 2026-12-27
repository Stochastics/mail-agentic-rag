import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path

from email_archive import index as idx
from email_archive import mcp_server
from email_archive.models import EMBED_DIMENSIONS
from email_archive.storage import database, set_setting


class FakeOllama:
    def __init__(self, vectors_by_substring):
        self.vectors_by_substring = vectors_by_substring

    def model_digest(self, model):
        return f"digest:{model}"

    def embed(self, model, texts):
        out = []
        for text in texts:
            vec = [0.0] * EMBED_DIMENSIONS
            vec[0] = 1.0
            for key, basis in self.vectors_by_substring.items():
                if key.lower() in text.lower():
                    vec = [0.0] * EMBED_DIMENSIONS
                    for dim, val in basis.items():
                        vec[dim] = val
                    break
            norm = math.sqrt(sum(x * x for x in vec))
            out.append([x / norm for x in vec])
        return out


class HybridAndMcpTests(unittest.TestCase):
    def test_reciprocal_rank_fusion_boosts_dual_matches(self):
        bm25 = ["a", "b", "c"]
        semantic = [(0.95, "b"), (0.90, "d"), (0.80, "a")]
        fused = idx.reciprocal_rank_fusion(bm25, semantic, k=60, limit=5)
        ids = [item["id"] for item in fused]
        # "b" is #2 in BM25 and #1 in semantic; "a" is #1 in BM25 and #3 in semantic -> "b" wins!
        self.assertEqual(ids[:2], ["b", "a"])
        self.assertEqual(fused[0]["bm25_rank"], 2)
        self.assertEqual(fused[0]["semantic_rank"], 1)
        self.assertAlmostEqual(fused[0]["similarity"], 0.95)
        self.assertIsNone(next(x for x in fused if x["id"] == "c")["semantic_rank"])
        self.assertIsNone(next(x for x in fused if x["id"] == "d")["bm25_rank"])

    def test_hybrid_search_and_mcp_attachment_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "attachments" / "m1").mkdir(parents=True)
            pdf_file = root / "attachments" / "m1" / "1.2.bin"
            pdf_file.write_bytes(b"%PDF-1.4 fake")

            db = database(root)
            idx.setup(db)
            set_setting(db, "embedding", {"model": "fake", "digest": "digest:fake", "version": 1})

            docs = [
                ("m1", "t1", "2021-01-01T12:00:00+00:00", "sha1", "Northwind lamp order confirmed", "shop@lamps.example",
                 "me@example.com", "Order #100001 Northwind brass reading lamp",
                 [{"filename": "invoice.pdf", "mime_type": "application/pdf", "size": 13, "path": "attachments/m1/1.2.bin"}],
                 {0: 0.9, 1: 0.4}),
                ("m2", "t2", "2021-01-02T12:00:00+00:00", "sha2", "Garden order received", "orders@garden.example",
                 "me@example.com", "Fifty foot hose",
                 [], {1: 1.0}),
                ("m3", "t3", "2021-01-03T12:00:00+00:00", "sha3", "Bicycle order received", "no-reply@bicycles.example",
                 "me@example.com", "Floor pump with gauge",
                 [], {2: 1.0}),
            ]
            with db:
                for mid, tid, dt, sha, subj, snd, rcp, body, atts, basis in docs:
                    db.execute(
                        "INSERT INTO messages VALUES (?, ?, NULL, 1000, ?, ?, ?, 100, ?, '{}', ?, '[]')",
                        (mid, tid, dt, dt, f"originals/{mid}.eml", sha, json.dumps(atts)),
                    )
                    cur = db.execute(
                        "INSERT INTO text_index VALUES (?, ?, ?, ?, ?, ?)",
                        (mid, sha, subj, snd, rcp, body),
                    )
                    db.execute(
                        "INSERT INTO email_fts(rowid,id,subject,sender,recipients,body,filenames) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (cur.lastrowid, mid, subj, snd, rcp, body, " ".join(a["filename"] for a in atts)),
                    )
                    vec = [0.0] * EMBED_DIMENSIONS
                    for dim, val in basis.items():
                        vec[dim] = val
                    norm = math.sqrt(sum(x * x for x in vec))
                    vec = [x / norm for x in vec]
                    db.execute("INSERT INTO embeddings VALUES (?, 0, ?)", (mid, idx.VECTOR_FORMAT.pack(*vec)))
                    db.execute("INSERT INTO embedded VALUES (?, ?)", (mid, sha))

            ollama = FakeOllama({"lamp": {0: 0.9, 1: 0.4}})

            # Hybrid search finds m1 at #1 with both BM25 and semantic provenance
            rows, has_more = idx.search(db, {"q": "modern brass lamp", "mode": "hybrid"}, ollama=ollama)
            self.assertFalse(has_more)
            self.assertEqual(rows[0]["id"], "m1")
            self.assertIn("rrf_score", rows[0])
            self.assertIn("similarity", rows[0])
            self.assertEqual(rows[0]["bm25_rank"], 1)
            self.assertEqual(rows[0]["semantic_rank"], 1)

            # Verify NumPy and pure-Python semantic search produce identical top ranking
            sem_np, _ = idx.search(db, {"q": "lamp", "mode": "semantic"}, ollama=ollama)
            saved_np = idx.np
            try:
                idx.np = None
                sem_py, _ = idx.search(db, {"q": "lamp", "mode": "semantic"}, ollama=ollama)
            finally:
                idx.np = saved_np
            self.assertEqual([r["id"] for r in sem_np], [r["id"] for r in sem_py])
            self.assertAlmostEqual(sem_np[0]["similarity"], sem_py[0]["similarity"], places=5)

            # Verify MCP read_email includes resolved local_path for attachments
            resp = mcp_server._handle_request(
                root,
                {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "read_email", "arguments": {"id": "m1"}}},
            )
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(payload["attachments"][0]["filename"], "invoice.pdf")
            self.assertEqual(payload["attachments"][0]["local_path"], str(pdf_file.resolve()))
            db.close()


if __name__ == "__main__":
    unittest.main()
