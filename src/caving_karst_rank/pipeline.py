"""End-to-end orchestration pipeline connecting all eight karst ranking subpackages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from caving_karst_rank.caver_pref_prep import CaverPrefPrepService, ExpeditionBrief
from caving_karst_rank.cavern_rank_journal import CavernRankJournalService
from caving_karst_rank.flood_surge_rerank import (
    FloodRerankCandidate,
    FloodSurgeRerankService,
)
from caving_karst_rank.karst_policy_vault import (
    InvalidationReport,
    KarstPolicyVaultService,
    PolicySnapshot,
    PublishPolicyRequest,
    RollbackPolicyRequest,
)
from caving_karst_rank.karst_ranking_eval import EvalCase, KarstRankingEvalService
from caving_karst_rank.karst_wal_db import KarstWalStore
from caving_karst_rank.morph_div_mix import (
    MorphDivMixService,
    MorphQuotaPolicy,
    RankedMorphItem,
)
from caving_karst_rank.passage_match_ranker import (
    PassageCandidate,
    PassageMatchRankerService,
    RankerConfig,
)
from caving_karst_rank.route_sheet_dispatch import (
    InFlightRanking,
    RouteDispatchOutcome,
    RouteSheet,
    RouteSheetDispatchService,
    RevalidationReport,
)
from caving_karst_rank.siphon_welford_norm import HydroVector, SiphonWelfordNormService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> Any:
    target = Path(path)
    if not target.is_absolute():
        target = _project_root() / target
    return json.loads(target.read_text(encoding="utf-8-sig"))


class KarstRankPipeline:
    """Coordinates preference prep, Welford norm, scoring, flood exclusion, diversity mixing, policy & journal."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        caves_path: str | Path | None = None,
    ) -> None:
        self.store = KarstWalStore(db_path=db_path)
        self.prep_service = CaverPrefPrepService()
        self.hydro_service = SiphonWelfordNormService()
        self.ranker_service = PassageMatchRankerService()
        self.mix_service = MorphDivMixService()
        self.flood_service = FloodSurgeRerankService()
        self.journal_service = CavernRankJournalService(self.store)
        self.eval_service = KarstRankingEvalService()
        self.dispatch_service = RouteSheetDispatchService(store=self.store)
        self.policy_vault = KarstPolicyVaultService(
            store=self.store,
            subscribers={
                "passage_match_ranker": self.ranker_service,
                "flood_surge_rerank": self.flood_service,
                "cavern_rank_journal": self.journal_service,
            },
        )

        resolved_policy = policy_path or (_project_root() / "configs" / "karst_policy.json")
        resolved_caves = caves_path or (_project_root() / "configs" / "caves_seed.json")
        default_policy = load_json_file(resolved_policy)
        self.policy_vault.ensure_seeded(default_policy, note="initial-seed")
        self._default_caves: list[dict[str, Any]] = list(load_json_file(resolved_caves))

    def close(self) -> None:
        self.store.close()

    def active_policy(self) -> PolicySnapshot:
        return self.policy_vault.get_active()

    def build_candidates(self, raw_caves: list[dict[str, Any]] | None = None) -> list[PassageCandidate]:
        source = raw_caves if raw_caves is not None else self._default_caves
        return [PassageCandidate.from_dict(item) for item in source]

    def run_ranking(
        self,
        brief_payload: dict[str, Any],
        raw_caves: list[dict[str, Any]] | None = None,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        brief: ExpeditionBrief = self.prep_service.parse(brief_payload)
        candidates = self.build_candidates(raw_caves)
        policy_snap = self.active_policy()

        ranking = self._compute_ranking(brief, candidates, policy_snap)
        hydro_snapshot = ranking["hydro_snapshot"]
        scored_batch = ranking["scored_batch"]
        flood_result = ranking["flood_result"]
        mix_result = ranking["mix_result"]
        final_schedule = ranking["final_schedule"]

        output = {
            "ok": True,
            "service": "caving_karst_rank",
            "policy_version": policy_snap.version,
            "config_hash": policy_snap.config_hash,
            "wal_degraded": self.store.degraded,
            "brief": brief.to_dict(),
            "hydro_constant_channels": list(hydro_snapshot.constant_channels),
            "ranker_cache_hit": scored_batch.cache_hit,
            "flood_cache_hit": flood_result.cache_hit,
            "final_schedule": final_schedule,
            "morph_mix": {
                "target_slots": mix_result.target_slots,
                "allocated_quotas": mix_result.allocated_quotas,
                "actual_counts": mix_result.actual_counts,
                "window_relaxations": mix_result.window_relaxations,
                "conservation_verified": mix_result.conservation_verified,
            },
            "excluded_flood_windows": [ex.to_dict() for ex in flood_result.excluded],
            "overlap_conflicts": [cf.to_dict() for cf in flood_result.overlap_conflicts],
            "rejected_ood": [ood.to_dict() for ood in scored_batch.rejected_ood],
        }

        if record_journal:
            entry = self.journal_service.record_run(
                request_id=brief.brief_id,
                config_hash=policy_snap.config_hash,
                payload={
                    "brief_id": brief.brief_id,
                    "target_entry_utc": brief.target_entry_utc,
                    "final_cave_ids": [row["cave_id"] for row in final_schedule],
                    "excluded_cave_ids": [ex.cave_id for ex in flood_result.excluded],
                    "ood_cave_ids": [ood.cave_id for ood in scored_batch.rejected_ood],
                },
            )
            output["journal_entry"] = {
                "seq_id": entry.seq_id,
                "entry_hash": entry.entry_hash,
                "prev_hash": entry.prev_hash,
            }
        return output

    def _compute_ranking(
        self,
        brief: ExpeditionBrief,
        candidates: list[PassageCandidate],
        policy_snap: PolicySnapshot,
    ) -> dict[str, Any]:
        """Run scoring -> flood exclusion -> morphology mix under an explicit policy snapshot."""
        policy_cfg = policy_snap.payload

        hydro_vectors: list[HydroVector] = [c.hydro for c in candidates]
        hydro_snapshot = self.hydro_service.fit_snapshot(hydro_vectors)

        ranker_cfg = RankerConfig(
            config_hash=policy_snap.config_hash,
            temperature=float(policy_cfg.get("temperature", 1.25)),
            ood_free_energy_threshold=float(policy_cfg.get("ood_free_energy_threshold", -0.35)),
            ood_hydro_norm_limit=float(policy_cfg.get("ood_hydro_norm_limit", 7.5)),
        )
        scored_batch = self.ranker_service.score_single(
            brief=brief,
            candidates=candidates,
            hydro_snapshot=hydro_snapshot,
            config=ranker_cfg,
        )

        by_id = {c.cave_id: c for c in candidates}
        score_by_id = {r.cave_id: r for r in scored_batch.results}

        flood_inputs = [
            FloodRerankCandidate(
                cave_id=r.cave_id,
                name=r.name,
                morphology=r.morphology,
                base_score=r.calibrated_score,
                flood_windows=by_id[r.cave_id].flood_windows,
            )
            for r in scored_batch.results
        ]
        flood_result = self.flood_service.rerank(
            candidates=flood_inputs,
            target_entry_time=brief.target_entry_utc,
            global_blackouts=policy_cfg.get("global_flood_blackouts") or (),
            pre_surge_buffer_minutes=int(policy_cfg.get("pre_surge_buffer_minutes", 45)),
            config_hash=policy_snap.config_hash,
        )

        mix_inputs = [
            RankedMorphItem(
                cave_id=entry.cave_id,
                name=entry.name,
                morphology=entry.morphology,
                score=entry.time_adjusted_score,
                eligibility_ok=score_by_id[entry.cave_id].eligibility_ok,
            )
            for entry in flood_result.surviving
        ]
        quota_policy = MorphQuotaPolicy.from_policy_dict(policy_cfg)
        mix_result = self.mix_service.mix(mix_inputs, quota_policy)

        flood_by_id = {entry.cave_id: entry for entry in flood_result.surviving}
        final_schedule = []
        for rank_pos, item in enumerate(mix_result.ordered_items, start=1):
            sc = score_by_id[item.cave_id]
            fl = flood_by_id[item.cave_id]
            final_schedule.append(
                {
                    "rank": rank_pos,
                    "cave_id": item.cave_id,
                    "name": item.name,
                    "morphology": item.morphology,
                    "calibrated_score": round(sc.calibrated_score, 6),
                    "match_probability": round(sc.match_probability, 6),
                    "free_energy": round(sc.free_energy, 6),
                    "time_adjusted_score": round(fl.time_adjusted_score, 6),
                    "pre_surge_penalty": round(fl.pre_surge_penalty, 6),
                    "minutes_to_next_surge": fl.minutes_to_next_surge,
                    "eligibility_ok": sc.eligibility_ok,
                }
            )

        return {
            "hydro_snapshot": hydro_snapshot,
            "scored_batch": scored_batch,
            "flood_result": flood_result,
            "mix_result": mix_result,
            "final_schedule": final_schedule,
        }

    def dispatch_route_sheet(
        self,
        brief_payload: dict[str, Any],
        raw_caves: list[dict[str, Any]] | None = None,
        in_flight_ranking: dict[str, Any] | InFlightRanking | None = None,
    ) -> dict[str, Any]:
        """Issue an idempotent, queryable route sheet at the ranking entry point.

        When an in-flight ranking from an older policy is supplied, the dispatch service
        adjudicates how far it may carry over under the currently effective policy:
        fully reusable orders are re-endorsed with original order and scores, while any
        newly banned passage forces a full rerun before issuance.
        """
        brief: ExpeditionBrief = self.prep_service.parse(brief_payload)
        candidates = self.build_candidates(raw_caves)
        candidates_by_id = {c.cave_id: c for c in candidates}

        in_flight: InFlightRanking | None = None
        if in_flight_ranking is not None:
            if isinstance(in_flight_ranking, InFlightRanking):
                in_flight = in_flight_ranking
            else:
                in_flight = InFlightRanking.from_ranking_output(in_flight_ranking)

        def _fresh_provider(policy_snap: PolicySnapshot) -> tuple[list[dict[str, Any]], str]:
            ranking = self._compute_ranking(brief, candidates, policy_snap)
            return ranking["final_schedule"], policy_snap.config_hash

        sheet: RouteSheet
        report: RevalidationReport | None
        sheet, report = self.dispatch_service.dispatch(
            brief=brief.to_dict(),
            candidates_by_id=candidates_by_id,
            fresh_schedule_provider=_fresh_provider,
            in_flight=in_flight,
        )
        return RouteDispatchOutcome(ok=True, route_sheet=sheet, revalidation=report).to_dict()

    def retrieve_route_sheet(
        self,
        sheet_id: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch an issued route sheet by sheet_id or application request_id (brief_id)."""
        if sheet_id:
            sheet = self.dispatch_service.get_by_sheet_id(sheet_id)
        elif request_id:
            sheet = self.dispatch_service.get_by_request(request_id)
        else:
            return {
                "ok": True,
                "service": "caving_karst_rank.route_sheet_dispatch",
                "route_sheets": [s.to_dict() for s in self.dispatch_service.list_sheets()],
            }
        if sheet is None:
            return {
                "ok": False,
                "service": "caving_karst_rank.route_sheet_dispatch",
                "error": {
                    "code": "ROUTE_SHEET_NOT_FOUND",
                    "message": f"No route sheet for sheet_id={sheet_id!r} request_id={request_id!r}",
                },
            }
        return {"ok": True, "service": "caving_karst_rank.route_sheet_dispatch", "route_sheet": sheet.to_dict()}

    def run_demo(self) -> dict[str, Any]:
        briefs = load_json_file("sample_data/dirty_leader_briefs.json")
        clean_brief = briefs[0]
        return self.run_ranking(clean_brief)

    def run_degraded(self) -> dict[str, Any]:
        briefs = load_json_file("sample_data/dirty_leader_briefs.json")
        dirty_caves = load_json_file("sample_data/dirty_karst_routes.json")
        combined_caves = list(self._default_caves) + list(dirty_caves)
        degraded_brief = briefs[2]
        return self.run_ranking(degraded_brief, raw_caves=combined_caves)

    def publish_policy(self, expected_version: int, payload: dict[str, Any], note: str = "publish") -> dict[str, Any]:
        snap, inv = self.policy_vault.publish(
            PublishPolicyRequest(expected_version=expected_version, payload=payload, note=note)
        )
        return self._format_policy_mutation(snap, inv)

    def rollback_policy(self, expected_version: int, target_version: int, note: str = "rollback") -> dict[str, Any]:
        snap, inv = self.policy_vault.rollback(
            RollbackPolicyRequest(expected_version=expected_version, target_version=target_version, note=note)
        )
        return self._format_policy_mutation(snap, inv)

    def _format_policy_mutation(self, snap: PolicySnapshot, inv: InvalidationReport) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "caving_karst_rank",
            "policy": snap.to_dict(),
            "cache_invalidation": inv.to_dict(),
        }

    def evaluate_bench(self, bench_path: str | Path, k: int = 5) -> dict[str, Any]:
        raw_cases = load_json_file(bench_path)
        cases = [EvalCase.from_dict(item) for item in raw_cases]
        report = self.eval_service.evaluate(cases, k=k)
        return {
            "ok": True,
            "service": "caving_karst_rank",
            "report": report.to_dict(),
        }

    def export_journal(self, destination: str | Path) -> dict[str, Any]:
        snap = self.active_policy()
        exported = self.journal_service.atomic_export_json(
            destination=destination,
            config_hash=snap.config_hash,
        )
        return {
            "ok": True,
            "service": "caving_karst_rank",
            "export": exported.to_dict(),
        }
