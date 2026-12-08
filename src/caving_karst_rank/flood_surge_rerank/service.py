"""Half-open UTC flood hazard filtering and pre-surge trail reranking service."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Sequence

from .contracts import (
    FloodExcludedCave,
    FloodHazardWindow,
    FloodOverlapConflict,
    FloodRerankCandidate,
    FloodRerankedEntry,
    FloodRerankResult,
    FloodWindowError,
)


def parse_utc_epoch(timestamp_str: str) -> tuple[str, int]:
    """Parse ISO-8601 string with Z or offset into canonical UTC ISO string and integer epoch."""
    raw = str(timestamp_str).strip()
    if not raw:
        raise FloodWindowError("EMPTY_TIMESTAMP", "Timestamp cannot be empty")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if " " in raw and "T" not in raw:
        raw = raw.replace(" ", "T", 1)
    if re.search(r"[+-]\d{4}$", raw):
        raw = raw[:-2] + ":" + raw[-2:]
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise FloodWindowError("MALFORMED_TIMESTAMP", f"Invalid ISO timestamp: {timestamp_str}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), int(dt_utc.timestamp())


def build_hazard_window(cave_id: str, raw_window: dict[str, Any]) -> FloodHazardWindow:
    """Validate and normalize one flood hazard window into UTC half-open [start, end)."""
    win_id = str(raw_window.get("window_id", "FW-UNKNOWN")).strip()
    start_str = str(raw_window.get("start_utc", "")).strip()
    end_str = str(raw_window.get("end_utc", "")).strip()
    start_iso, start_epoch = parse_utc_epoch(start_str)
    end_iso, end_epoch = parse_utc_epoch(end_str)
    if end_epoch <= start_epoch:
        raise FloodWindowError(
            "INVALID_HALF_OPEN_RANGE",
            f"Flood window {win_id} must satisfy start < end, got [{start_iso}, {end_iso})",
        )
    return FloodHazardWindow(
        window_id=win_id,
        cave_id=str(raw_window.get("cave_id", cave_id)),
        start_utc=start_iso,
        end_utc=end_iso,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        severity=str(raw_window.get("severity", "moderate")).lower(),
        reason=str(raw_window.get("reason", "")),
    )


class FloodSurgeRerankService:
    """Filters half-open [start, end) surge windows and reranks routes by surge proximity."""

    MORPHOLOGY_RISK_FACTOR: dict[str, float] = {
        "stream": 1.0,
        "shaft": 0.6,
        "dry_gallery": 0.15,
    }

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, int, tuple[str, ...]], FloodRerankResult] = {}
        self._invalidation_count = 0

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str = "") -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._invalidation_count += 1
        return cleared

    def rerank(
        self,
        candidates: Sequence[FloodRerankCandidate],
        target_entry_time: str,
        global_blackouts: Sequence[dict[str, Any]] = (),
        pre_surge_buffer_minutes: int = 45,
        config_hash: str = "default-flood-v1",
    ) -> FloodRerankResult:
        if pre_surge_buffer_minutes < 0:
            raise FloodWindowError("INVALID_BUFFER_MINUTES", "pre_surge_buffer_minutes must be >= 0")

        target_utc, target_epoch = parse_utc_epoch(target_entry_time)
        cache_key = (
            config_hash,
            target_utc,
            pre_surge_buffer_minutes,
            tuple(c.cave_id for c in candidates),
        )
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return FloodRerankResult(
                config_hash=cached.config_hash,
                target_entry_utc=cached.target_entry_utc,
                cache_hit=True,
                surviving=cached.surviving,
                excluded=cached.excluded,
                overlap_conflicts=cached.overlap_conflicts,
            )

        global_by_cave: dict[str, list[FloodHazardWindow]] = {}
        for raw_g in global_blackouts:
            cid = str(raw_g.get("cave_id", "")).strip()
            if cid:
                win = build_hazard_window(cid, raw_g)
                global_by_cave.setdefault(cid, []).append(win)

        surviving: list[FloodRerankedEntry] = []
        excluded: list[FloodExcludedCave] = []
        conflicts: list[FloodOverlapConflict] = []

        for cand in candidates:
            windows = [build_hazard_window(cand.cave_id, w) for w in cand.flood_windows]
            windows.extend(global_by_cave.get(cand.cave_id, []))
            windows.sort(key=lambda w: (w.start_epoch, w.end_epoch, w.window_id))

            # Pairwise overlap detection on [start, end) intervals
            for i in range(len(windows)):
                for j in range(i + 1, len(windows)):
                    if windows[i].overlaps(windows[j]):
                        conflicts.append(
                            FloodOverlapConflict(
                                cave_id=cand.cave_id,
                                first_window_id=windows[i].window_id,
                                second_window_id=windows[j].window_id,
                            )
                        )

            hit_window = next((w for w in windows if w.contains_epoch(target_epoch)), None)
            if hit_window is not None:
                excluded.append(
                    FloodExcludedCave(
                        cave_id=cand.cave_id,
                        name=cand.name,
                        morphology=cand.morphology,
                        window_id=hit_window.window_id,
                        start_utc=hit_window.start_utc,
                        end_utc=hit_window.end_utc,
                    )
                )
                continue

            future_minutes = [
                (w.start_epoch - target_epoch) / 60.0
                for w in windows
                if w.start_epoch > target_epoch
            ]
            nearest_min = min(future_minutes) if future_minutes else None
            penalty = 0.0
            if nearest_min is not None and pre_surge_buffer_minutes > 0 and nearest_min < pre_surge_buffer_minutes:
                proximity = 1.0 - (nearest_min / float(pre_surge_buffer_minutes))
                morph_factor = self.MORPHOLOGY_RISK_FACTOR.get(cand.morphology, 0.5)
                penalty = round(1.5 * proximity * morph_factor, 8)

            surviving.append(
                FloodRerankedEntry(
                    cave_id=cand.cave_id,
                    name=cand.name,
                    morphology=cand.morphology,
                    base_score=cand.base_score,
                    time_adjusted_score=cand.base_score - penalty,
                    pre_surge_penalty=penalty,
                    minutes_to_next_surge=nearest_min,
                )
            )

        surviving.sort(key=lambda item: (-item.time_adjusted_score, item.cave_id))
        result = FloodRerankResult(
            config_hash=config_hash,
            target_entry_utc=target_utc,
            cache_hit=False,
            surviving=tuple(surviving),
            excluded=tuple(excluded),
            overlap_conflicts=tuple(conflicts),
        )
        self._cache[cache_key] = result
        return result


def rerank_for_flood_windows(
    candidates: Sequence[FloodRerankCandidate],
    target_entry_time: str,
    global_blackouts: Sequence[dict[str, Any]] = (),
    pre_surge_buffer_minutes: int = 45,
    config_hash: str = "default-flood-v1",
) -> FloodRerankResult:
    """Convenience entry point for UTC half-open flood hazard reranking."""
    return FloodSurgeRerankService().rerank(
        candidates=candidates,
        target_entry_time=target_entry_time,
        global_blackouts=global_blackouts,
        pre_surge_buffer_minutes=pre_surge_buffer_minutes,
        config_hash=config_hash,
    )
