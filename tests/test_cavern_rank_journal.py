"""Unit tests for cavern_rank_journal SHA-256 hash chaining and atomic JSON export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from caving_karst_rank.cavern_rank_journal import CavernRankJournalService, JournalStorageError
from caving_karst_rank.karst_wal_db import KarstWalStore


class TestCavernRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "journal.sqlite3"
        self.store = KarstWalStore(self.db_path)
        self.journal = CavernRankJournalService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_hash_chain_links_prev_and_entry_hashes(self) -> None:
        e1 = self.journal.record_run("REQ-1", "cfg-a", {"caves": ["C1", "C2"]})
        e2 = self.journal.record_run("REQ-2", "cfg-a", {"caves": ["C3"]})
        e3 = self.journal.record_run("REQ-3", "cfg-b", {"caves": ["C4", "C5"]})

        self.assertEqual(e1.prev_hash, "0" * 64)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        self.assertEqual(e3.prev_hash, e2.entry_hash)

        report = self.journal.verify_integrity()
        self.assertTrue(report.valid)
        self.assertEqual(report.checked_count, 3)
        self.assertEqual(report.head_hash, e3.entry_hash)

    def test_tamper_detection_catches_modified_payload(self) -> None:
        self.journal.record_run("REQ-1", "cfg-a", {"caves": ["C1"]})
        e2 = self.journal.record_run("REQ-2", "cfg-a", {"caves": ["C2"]})

        # Simulate direct DB row tampering on entry 1
        self.store._conn.execute(
            "UPDATE karst_rank_journal SET payload_json = ? WHERE seq_id = 1",
            ('{"caves":["TAMPERED"]}',),
        )
        report = self.journal.verify_integrity()
        self.assertFalse(report.valid)
        self.assertIn(1, report.broken_seq_ids)
        self.assertEqual(report.head_hash, e2.entry_hash)

    def test_atomic_export_json_writes_verified_snapshot(self) -> None:
        self.journal.record_run("REQ-EXP-1", "cfg-x", {"caves": ["C1", "C3"]})
        dest = Path(self.tmpdir.name) / "exports" / "karst_journal.json"
        res = self.journal.atomic_export_json(dest, config_hash="cfg-x")

        self.assertTrue(dest.is_file())
        self.assertEqual(res.entry_count, 1)
        self.assertGreater(res.bytes_written, 0)
        parsed = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(parsed["config_hash"], "cfg-x")
        self.assertTrue(parsed["chain_verification"]["valid"])
        self.assertEqual(len(parsed["entries"]), 1)

    def test_export_under_blocker_file_raises_journal_storage_error(self) -> None:
        self.journal.record_run("REQ-1", "cfg-a", {"caves": ["C1"]})
        blocker = Path(self.tmpdir.name) / "blocker_file"
        blocker.write_text("blocker", encoding="utf-8")
        with self.assertRaises(JournalStorageError) as ctx:
            self.journal.atomic_export_json(blocker / "nested.json", config_hash="cfg-a")
        self.assertEqual(ctx.exception.code, "EXPORT_PARENT_BLOCKED")

    def test_digest_summary_cache_hit_and_invalidation(self) -> None:
        self.journal.record_run("REQ-1", "cfg-1", {"caves": ["C1"]})
        summary1, hit1 = self.journal.build_digest_summary("cfg-1")
        summary2, hit2 = self.journal.build_digest_summary("cfg-1")
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(summary1["head_hash"], summary2["head_hash"])

        self.journal.invalidate_cache("cfg-2")
        _, hit3 = self.journal.build_digest_summary("cfg-2")
        self.assertFalse(hit3)

    def test_rejects_empty_request_id(self) -> None:
        with self.assertRaises(JournalStorageError) as ctx:
            self.journal.record_run("   ", "cfg-1", {})
        self.assertEqual(ctx.exception.code, "EMPTY_REQUEST_ID")


if __name__ == "__main__":
    unittest.main()
