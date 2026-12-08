"""Pure stdlib ThreadingHTTPServer API for caving_karst_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from caving_karst_rank.caver_pref_prep import PrepInputError
from caving_karst_rank.cavern_rank_journal import JournalStorageError
from caving_karst_rank.flood_surge_rerank import FloodRerankCandidate, FloodWindowError
from caving_karst_rank.karst_policy_vault import PolicyValidationError
from caving_karst_rank.karst_ranking_eval import EvalCase, EvalInputError
from caving_karst_rank.karst_wal_db import KarstVersionConflictError, KarstWalValidationError
from caving_karst_rank.morph_div_mix import MorphMixError, MorphQuotaPolicy, RankedMorphItem
from caving_karst_rank.passage_match_ranker import PassageCandidate, RankerConfig, RankerInputError
from caving_karst_rank.pipeline import KarstRankPipeline
from caving_karst_rank.route_sheet_dispatch import RouteDispatchError
from caving_karst_rank.siphon_welford_norm import HydroNormError, HydroVector

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API endpoint directory"},
    {"method": "POST", "path": "/api/v1/prep/parse", "summary": "Normalize leader expedition brief"},
    {"method": "POST", "path": "/api/v1/hydro/normalize", "summary": "Single-pass Welford hydrological normalization"},
    {"method": "POST", "path": "/api/v1/rank/score", "summary": "Batch-invariant passage scoring and OOD gating"},
    {"method": "POST", "path": "/api/v1/mix/allocate", "summary": "Hamilton morphology quota and sliding-window mix"},
    {"method": "POST", "path": "/api/v1/rerank", "summary": "End-to-end karst ranking, flood exclusion, and mixing"},
    {"method": "POST", "path": "/api/v1/route-sheets/issue", "summary": "Issue idempotent policy-bound route sheet with in-flight carry-over adjudication"},
    {"method": "GET", "path": "/api/v1/route-sheets", "summary": "Retrieve issued route sheets by sheet_id or brief request_id"},
    {"method": "GET", "path": "/api/v1/policy", "summary": "Read active karst policy version and revision list"},
    {"method": "POST", "path": "/api/v1/policy/publish", "summary": "Publish updated policy with optimistic version lock"},
    {"method": "POST", "path": "/api/v1/policy/rollback", "summary": "Rollback policy to prior version"},
    {"method": "GET", "path": "/api/v1/journal/entries", "summary": "List hash-chained journal entries and verify chain"},
    {"method": "POST", "path": "/api/v1/journal/export", "summary": "Atomically export journal snapshot JSON"},
    {"method": "POST", "path": "/api/v1/eval/run", "summary": "Evaluate offline ranking and calibration metrics"},
)


class _BadRequestJson(ValueError):
    """Raised when request body cannot be decoded as a JSON object."""


def _make_handler(pipeline: KarstRankPipeline) -> type[BaseHTTPRequestHandler]:
    class KarstHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise _BadRequestJson("Invalid Content-Length header") from exc
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _BadRequestJson(f"Malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise _BadRequestJson("Request body must be a JSON object")
            return parsed

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/healthz":
                snap = pipeline.active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "caving_karst_rank",
                        "status": "healthy",
                        "policy_version": snap.version,
                        "config_hash": snap.config_hash,
                        "wal_degraded": pipeline.store.degraded,
                    },
                )
                return

            if path == "/routes":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "caving_karst_rank",
                        "routes": list(ROUTE_CATALOG),
                    },
                )
                return

            if path == "/api/v1/policy":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "active": pipeline.active_policy().to_dict(),
                        "history": [p.to_dict() for p in pipeline.policy_vault.list_history()],
                    },
                )
                return

            if path == "/api/v1/journal/entries":
                limit = int((qs.get("limit") or ["100"])[0])
                entries = pipeline.journal_service.list_entries(limit=limit)
                verify = pipeline.journal_service.verify_integrity(limit=limit)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "chain_verification": verify.to_dict(),
                        "entries": [e.to_dict() for e in entries],
                    },
                )
                return

            if path == "/api/v1/route-sheets":
                sheet_id = (qs.get("sheet_id") or [""])[0].strip()
                request_id = (qs.get("request_id") or [""])[0].strip()
                result = pipeline.retrieve_route_sheet(sheet_id=sheet_id or None, request_id=request_id or None)
                status = HTTPStatus.OK if result["ok"] else HTTPStatus.NOT_FOUND
                self._send_json(status, result)
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"ok": False, "error": {"code": "ROUTE_NOT_FOUND", "message": f"Unknown path: {path}"}},
            )

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/v1/prep/parse":
                    brief = pipeline.prep_service.parse(body)
                    self._send_json(HTTPStatus.OK, {"ok": True, "brief": brief.to_dict()})
                    return

                if path == "/api/v1/hydro/normalize":
                    raw_vecs = body.get("vectors")
                    if not isinstance(raw_vecs, list) or not raw_vecs:
                        raise HydroNormError("EMPTY_VECTORS", "vectors must be a non-empty list")
                    vectors = [
                        HydroVector.from_dict(str(item.get("cave_id", f"CAVE-{i}")), item)
                        for i, item in enumerate(raw_vecs)
                    ]
                    snap = pipeline.hydro_service.fit_snapshot(vectors)
                    normalized = [pipeline.hydro_service.transform_single(v, snap).to_dict() for v in vectors]
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "snapshot": snap.to_dict(), "normalized": normalized},
                    )
                    return

                if path == "/api/v1/rank/score":
                    brief_raw = body.get("brief")
                    if not isinstance(brief_raw, dict):
                        raise RankerInputError("MISSING_BRIEF", "brief object is required")
                    brief = pipeline.prep_service.parse(brief_raw)
                    caves_raw = body.get("candidates")
                    candidates = (
                        [PassageCandidate.from_dict(c) for c in caves_raw]
                        if isinstance(caves_raw, list)
                        else pipeline.build_candidates()
                    )
                    hydro_snap = pipeline.hydro_service.fit_snapshot([c.hydro for c in candidates])
                    policy = pipeline.active_policy()
                    cfg = RankerConfig(
                        config_hash=policy.config_hash,
                        temperature=float(policy.payload.get("temperature", 1.25)),
                        ood_free_energy_threshold=float(policy.payload.get("ood_free_energy_threshold", -0.35)),
                        ood_hydro_norm_limit=float(policy.payload.get("ood_hydro_norm_limit", 7.5)),
                    )
                    batch_item = pipeline.ranker_service.score_single(brief, candidates, hydro_snap, cfg)
                    self._send_json(HTTPStatus.OK, {"ok": True, "score_result": batch_item.to_dict()})
                    return

                if path == "/api/v1/mix/allocate":
                    items_raw = body.get("items")
                    if not isinstance(items_raw, list):
                        raise MorphMixError("INVALID_ITEMS", "items must be a list")
                    items = [
                        RankedMorphItem(
                            cave_id=str(it["cave_id"]),
                            name=str(it.get("name", it["cave_id"])),
                            morphology=str(it["morphology"]),
                            score=float(it["score"]),
                            eligibility_ok=bool(it.get("eligibility_ok", True)),
                        )
                        for it in items_raw
                    ]
                    policy_dict = body.get("policy") or pipeline.active_policy().payload
                    quota_policy = MorphQuotaPolicy.from_policy_dict(policy_dict)
                    mixed = pipeline.mix_service.mix(items, quota_policy)
                    self._send_json(HTTPStatus.OK, {"ok": True, "mix_result": mixed.to_dict()})
                    return

                if path == "/api/v1/rerank":
                    brief_raw = body.get("brief") if isinstance(body.get("brief"), dict) else body
                    caves_raw = body.get("candidates") if isinstance(body.get("candidates"), list) else None
                    result = pipeline.run_ranking(brief_raw, raw_caves=caves_raw)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/v1/route-sheets/issue":
                    brief_raw = body.get("brief") if isinstance(body.get("brief"), dict) else body
                    caves_raw = body.get("candidates") if isinstance(body.get("candidates"), list) else None
                    in_flight = body.get("in_flight_ranking")
                    result = pipeline.dispatch_route_sheet(
                        brief_payload=brief_raw,
                        raw_caves=caves_raw,
                        in_flight_ranking=in_flight,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/v1/policy/publish":
                    if "expected_version" not in body or "payload" not in body:
                        raise PolicyValidationError(
                            "MISSING_PUBLISH_FIELDS",
                            "expected_version and payload are required",
                        )
                    res = pipeline.publish_policy(
                        expected_version=int(body["expected_version"]),
                        payload=body["payload"],
                        note=str(body.get("note", "http-publish")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/v1/policy/rollback":
                    if "expected_version" not in body or "target_version" not in body:
                        raise PolicyValidationError(
                            "MISSING_ROLLBACK_FIELDS",
                            "expected_version and target_version are required",
                        )
                    res = pipeline.rollback_policy(
                        expected_version=int(body["expected_version"]),
                        target_version=int(body["target_version"]),
                        note=str(body.get("note", "http-rollback")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/v1/journal/export":
                    dest = body.get("destination") or str(Path(tempfile.gettempdir()) / "karst_journal_export.json")
                    res = pipeline.export_journal(dest)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/v1/eval/run":
                    cases_raw = body.get("cases")
                    if not isinstance(cases_raw, list):
                        raise EvalInputError("MISSING_EVAL_CASES", "cases must be a list")
                    cases = [EvalCase.from_dict(c) for c in cases_raw]
                    k = int(body.get("k", 5))
                    report = pipeline.eval_service.evaluate(cases, k=k)
                    self._send_json(HTTPStatus.OK, {"ok": True, "report": report.to_dict()})
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": {"code": "ROUTE_NOT_FOUND", "message": f"Unknown path: {path}"}},
                )
            except KarstVersionConflictError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": {
                            "code": exc.code,
                            "message": str(exc),
                            "expected_version": exc.expected_version,
                            "actual_version": exc.actual_version,
                        },
                    },
                )
            except (
                _BadRequestJson,
                PrepInputError,
                HydroNormError,
                RankerInputError,
                MorphMixError,
                FloodWindowError,
                PolicyValidationError,
                EvalInputError,
                KarstWalValidationError,
                JournalStorageError,
                RouteDispatchError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                code = getattr(exc, "code", "INVALID_REQUEST")
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": {"code": str(code), "message": str(exc)}},
                )

    return KarstHttpHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, KarstRankPipeline]:
    """Instantiate ThreadingHTTPServer bound to a KarstRankPipeline instance."""
    pipeline = KarstRankPipeline(db_path=db_path)
    handler_cls = _make_handler(pipeline)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    return httpd, pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start caving_karst_rank HTTP API server")
    parser.add_argument("--host", default=os.environ.get("CAVING_KARST_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CAVING_KARST_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("CAVING_KARST_DB_PATH", "/tmp/caving_karst_rank.sqlite3"))
    args = parser.parse_args(argv)

    httpd, pipeline = create_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
