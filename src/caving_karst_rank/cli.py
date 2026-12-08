"""Structured JSON CLI for the karst cave route ranking engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from caving_karst_rank.karst_wal_db import KarstVersionConflictError
from caving_karst_rank.pipeline import KarstRankPipeline, load_json_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caving-karst-rank",
        description="Karst cave expedition route ranking, morphology mixing, and flood-window reranking CLI.",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("CAVING_KARST_DB_PATH", ":memory:"),
        help="SQLite WAL file path or :memory:",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run standard clean karst expedition ranking demo")
    sub.add_parser("degraded", help="Run dirty/degraded leader brief + OOD/overlap cave demo")

    rerank_p = sub.add_parser("rerank", help="Rank and scatter caves for a leader brief")
    rerank_p.add_argument("--brief-id", default="CLI-BRIEF-01", help="Unique brief ID")
    rerank_p.add_argument("--brief", required=True, help="Raw expedition leader brief text")
    rerank_p.add_argument("--target-time", default=None, help="ISO-8601 entry timestamp")
    rerank_p.add_argument("--caves-file", default=None, help="Optional JSON file of candidate caves")

    dispatch_p = sub.add_parser("dispatch", help="Issue or retrieve an idempotent policy-bound route sheet")
    dispatch_sub = dispatch_p.add_subparsers(dest="dispatch_action", required=True)

    issue_p = dispatch_sub.add_parser("issue", help="Issue a route sheet; optionally carry over an in-flight ranking")
    issue_p.add_argument("--brief-id", default="CLI-BRIEF-01", help="Unique application (brief) ID")
    issue_p.add_argument("--brief", required=True, help="Raw expedition leader brief text")
    issue_p.add_argument("--target-time", default=None, help="ISO-8601 entry timestamp")
    issue_p.add_argument("--caves-file", default=None, help="Optional JSON file of candidate caves")
    issue_p.add_argument(
        "--in-flight-file",
        default=None,
        help="Optional JSON file holding an in-flight ranking output to revalidate before carry-over",
    )

    fetch_p = dispatch_sub.add_parser("fetch", help="Retrieve an issued route sheet")
    fetch_p.add_argument("--sheet-id", default=None, help="Route sheet identifier")
    fetch_p.add_argument("--request-id", default=None, help="Application (brief) identifier")

    policy_p = sub.add_parser("policy", help="Inspect or update versioned karst ranking policies")
    policy_sub = policy_p.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("show", help="Show active policy version and config_hash")
    policy_sub.add_parser("history", help="List all stored policy revisions")

    pub_p = policy_sub.add_parser("publish", help="Publish a new policy JSON with optimistic version lock")
    pub_p.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    pub_p.add_argument("--policy-file", required=True, help="JSON file containing updated policy payload")
    pub_p.add_argument("--note", default="cli-publish", help="Revision note")

    rb_p = policy_sub.add_parser("rollback", help="Rollback to a prior policy version")
    rb_p.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    rb_p.add_argument("--target-version", type=int, required=True, help="Target version to restore")
    rb_p.add_argument("--note", default="cli-rollback", help="Rollback note")

    eval_p = sub.add_parser("eval", help="Run offline ranking & calibration metrics suite")
    eval_p.add_argument(
        "--bench",
        default="sample_data/karst_eval_bench.json",
        help="Evaluation benchmark JSON path",
    )
    eval_p.add_argument("--k", type=int, default=5, help="Top-k cutoff")
    return parser


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = KarstRankPipeline(db_path=args.db_path)

    try:
        if args.command == "demo":
            _emit_json(pipeline.run_demo())
            return 0

        if args.command == "degraded":
            _emit_json(pipeline.run_degraded())
            return 0

        if args.command == "rerank":
            caves = load_json_file(args.caves_file) if args.caves_file else None
            payload = {
                "brief_id": args.brief_id,
                "raw_text": args.brief,
                "target_entry_time": args.target_time,
            }
            _emit_json(pipeline.run_ranking(payload, raw_caves=caves))
            return 0

        if args.command == "dispatch":
            if args.dispatch_action == "issue":
                caves = load_json_file(args.caves_file) if args.caves_file else None
                in_flight = load_json_file(args.in_flight_file) if args.in_flight_file else None
                payload = {
                    "brief_id": args.brief_id,
                    "raw_text": args.brief,
                    "target_entry_time": args.target_time,
                }
                _emit_json(
                    pipeline.dispatch_route_sheet(
                        brief_payload=payload,
                        raw_caves=caves,
                        in_flight_ranking=in_flight,
                    )
                )
                return 0
            if args.dispatch_action == "fetch":
                result = pipeline.retrieve_route_sheet(
                    sheet_id=args.sheet_id,
                    request_id=args.request_id,
                )
                _emit_json(result)
                return 0 if result["ok"] else 1

        if args.command == "policy":
            if args.policy_action == "show":
                _emit_json({"ok": True, "service": "caving_karst_rank", "policy": pipeline.active_policy().to_dict()})
                return 0
            if args.policy_action == "history":
                items = [p.to_dict() for p in pipeline.policy_vault.list_history()]
                _emit_json({"ok": True, "service": "caving_karst_rank", "revisions": items})
                return 0
            if args.policy_action == "publish":
                raw_policy = json.loads(Path(args.policy_file).read_text(encoding="utf-8-sig"))
                result = pipeline.publish_policy(
                    expected_version=args.expected_version,
                    payload=raw_policy,
                    note=args.note,
                )
                _emit_json(result)
                return 0
            if args.policy_action == "rollback":
                result = pipeline.rollback_policy(
                    expected_version=args.expected_version,
                    target_version=args.target_version,
                    note=args.note,
                )
                _emit_json(result)
                return 0

        if args.command == "eval":
            _emit_json(pipeline.evaluate_bench(args.bench, k=args.k))
            return 0

        _emit_json({"ok": False, "error": {"code": "UNKNOWN_COMMAND", "message": f"Unsupported command: {args.command}"}})
        return 2
    except KarstVersionConflictError as exc:
        _emit_json(
            {
                "ok": False,
                "error": {
                    "code": exc.code,
                    "message": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            }
        )
        return 1
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        _emit_json({"ok": False, "error": {"code": str(code), "message": str(exc)}})
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
