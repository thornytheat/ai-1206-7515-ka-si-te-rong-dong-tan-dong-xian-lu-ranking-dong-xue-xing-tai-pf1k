"""End-to-end tests covering pipeline orchestration, CLI subcommands, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from caving_karst_rank.cli import main as cli_main
from caving_karst_rank.pipeline import KarstRankPipeline
from caving_karst_rank.server import create_server


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e.sqlite3"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_pipeline_demo_excludes_flood_and_conserves_quotas(self) -> None:
        pipeline = KarstRankPipeline(db_path=self.db_path)
        try:
            res = pipeline.run_demo()
            self.assertTrue(res["ok"])
            excluded_ids = {item["cave_id"] for item in res["excluded_flood_windows"]}
            # Demo brief runs at 2026-06-15T10:00:00+08:00 == 02:00:00Z, inside CAVE-GZ-02 [01:30Z, 04:00Z)
            self.assertIn("CAVE-GZ-02", excluded_ids)
            final_ids = [item["cave_id"] for item in res["final_schedule"]]
            self.assertNotIn("CAVE-GZ-02", final_ids)
            self.assertTrue(res["morph_mix"]["conservation_verified"])
            self.assertEqual(
                sum(res["morph_mix"]["allocated_quotas"].values()),
                res["morph_mix"]["target_slots"],
            )
            self.assertTrue(pipeline.journal_service.verify_integrity().valid)
        finally:
            pipeline.close()

    def test_pipeline_degraded_handles_dirty_brief_ood_and_overlap(self) -> None:
        pipeline = KarstRankPipeline(db_path=self.db_path)
        try:
            res = pipeline.run_degraded()
            self.assertTrue(res["ok"])
            self.assertTrue(res["brief"]["is_degraded"])
            ood_ids = {item["cave_id"] for item in res["rejected_ood"]}
            self.assertIn("CAVE-DIRTY-OOD-02", ood_ids)
            overlap_caves = {item["cave_id"] for item in res["overlap_conflicts"]}
            self.assertIn("CAVE-DIRTY-CONST-01", overlap_caves)
        finally:
            pipeline.close()

    def test_cli_subcommands_return_structured_json(self) -> None:
        commands = [
            ["--db-path", str(self.db_path), "demo"],
            ["--db-path", str(self.db_path), "degraded"],
            ["--db-path", str(self.db_path), "rerank", "--brief", "L3 6人 IPX7 竖井 水洞", "--target-time", "2026-06-15T10:00:00+08:00"],
            ["--db-path", str(self.db_path), "policy", "show"],
            ["--db-path", str(self.db_path), "eval", "--bench", "sample_data/karst_eval_bench.json", "--k", "3"],
        ]
        for argv in commands:
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0, f"CLI failed for {argv}: {buf.getvalue()}")
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["ok"])

    def test_cli_policy_publish_conflict_returns_nonzero_json(self) -> None:
        bad_policy = Path(self.tmpdir.name) / "new_policy.json"
        bad_policy.write_text(
            json.dumps(
                {
                    "policy_id": "karst-cli-v2",
                    "temperature": 1.6,
                    "target_slots": 6,
                    "sliding_window_size": 3,
                    "max_same_morph_in_window": 1,
                    "morphology_weights": {"shaft": "0.35", "stream": "0.35", "dry_gallery": "0.30"},
                    "morphology_bounds": {"shaft": [1, 4], "stream": [1, 4], "dry_gallery": [1, 4]},
                }
            ),
            encoding="utf-8",
        )
        buf = StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "policy",
                    "publish",
                    "--expected-version",
                    "99",
                    "--policy-file",
                    str(bad_policy),
                ]
            )
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "STALE_POLICY_VERSION")

    def test_http_server_routes_rerank_policy_export_and_400_errors(self) -> None:
        httpd, pipeline = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def _req(method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
            req = urllib.request.Request(f"{base}{path}", data=body, method=method)
            if body is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        try:
            st_h, health = _req("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "healthy")

            st_r, routes = _req("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            st_rerank, reranked = _req(
                "POST",
                "/api/v1/rerank",
                json.dumps(
                    {
                        "brief_id": "HTTP-01",
                        "raw_text": "L3 5人 IPX7 竖井 水洞 2026-06-15T10:00:00+08:00",
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_rerank, 200)
            self.assertTrue(reranked["ok"])
            self.assertGreater(len(reranked["final_schedule"]), 0)

            export_dest = Path(self.tmpdir.name) / "http_export.json"
            st_exp, exp_res = _req(
                "POST",
                "/api/v1/journal/export",
                json.dumps({"destination": str(export_dest)}).encode("utf-8"),
            )
            self.assertEqual(st_exp, 200)
            self.assertTrue(export_dest.is_file())
            self.assertEqual(exp_res["export"]["entry_count"], 1)

            st_bad, err_bad = _req("POST", "/api/v1/rerank", b"{bad-json")
            self.assertEqual(st_bad, 400)
            self.assertFalse(err_bad["ok"])

            st_stale, err_stale = _req(
                "POST",
                "/api/v1/policy/publish",
                json.dumps({"expected_version": 88, "payload": pipeline.active_policy().payload}).encode("utf-8"),
            )
            self.assertEqual(st_stale, 409)
            self.assertEqual(err_stale["error"]["code"], "STALE_POLICY_VERSION")
        finally:
            httpd.shutdown()
            httpd.server_close()
            pipeline.close()
            thread.join(timeout=2)

    def test_unwritable_blocker_file_in_pipeline_preserves_end_to_end_run(self) -> None:
        blocker = Path(self.tmpdir.name) / "wal_blocker"
        blocker.write_text("regular-file", encoding="utf-8")
        pipeline = KarstRankPipeline(db_path=blocker / "nested.sqlite")
        try:
            res = pipeline.run_demo()
            self.assertTrue(res["ok"])
            self.assertTrue(res["wal_degraded"])
            self.assertTrue(pipeline.journal_service.verify_integrity().valid)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
