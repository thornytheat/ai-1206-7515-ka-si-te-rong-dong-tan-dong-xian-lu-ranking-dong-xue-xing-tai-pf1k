"""Normalization and constraint extraction for caver leader expedition briefs."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    CANONICAL_MORPHOLOGIES,
    FULLWIDTH_TRANSLATION,
    MORPHOLOGY_ALIASES,
    SRT_LABEL_LEVELS,
    WATERPROOF_LABEL_GRADES,
    ZERO_WIDTH_CHARS,
    ExpeditionBrief,
    PrepDiagnostic,
    PrepInputError,
    RawLeaderRequest,
)

_SRT_RE = re.compile(r"(?:srt[-\s:]*)?l([0-4])\b", re.IGNORECASE)
_IPX_RE = re.compile(r"\bipx([0-8])\b", re.IGNORECASE)
_HEADCOUNT_RE = re.compile(r"(?:队员|人数|team|headcount)?\s*[:：]?\s*(\d{1,3})\s*(?:人|名|cavers?)\b", re.IGNORECASE)
_DEPTH_RE = re.compile(r"(?:垂深|深度|depth|pitch)?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(m|meter|meters|米|ft|feet|英尺)\b", re.IGNORECASE)
_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)")


def sanitize_brief_text(text: str) -> str:
    """Strip BOM/zero-width markers, convert fullwidth chars, and collapse whitespace."""
    if not isinstance(text, str):
        raise PrepInputError("INVALID_TEXT_TYPE", "raw_text must be a string")
    cleaned = text
    for marker in ZERO_WIDTH_CHARS:
        cleaned = cleaned.replace(marker, "")
    cleaned = cleaned.translate(FULLWIDTH_TRANSLATION)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_utc_timestamp(value: str | None) -> tuple[str, bool]:
    """Normalize an ISO-8601 string with Z or offset into canonical UTC YYYY-MM-DDTHH:MM:SSZ."""
    if value is None or not str(value).strip():
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), True
    raw = str(value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if " " in raw and "T" not in raw:
        raw = raw.replace(" ", "T", 1)
    if re.search(r"[+-]\d{4}$", raw):
        raw = raw[:-2] + ":" + raw[-2:]
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise PrepInputError("INVALID_TIMESTAMP", f"Malformed target entry timestamp: {value}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), False


class CaverPrefPrepService:
    """Parses messy leader expedition briefs into validated ExpeditionBrief contracts."""

    DEFAULT_SRT_LEVEL = 1
    DEFAULT_WATERPROOF = 4
    DEFAULT_HEADCOUNT = 4
    DEFAULT_MAX_VERTICAL_M = 80.0
    MIN_HEADCOUNT = 1
    MAX_HEADCOUNT = 24

    def parse(self, req: RawLeaderRequest | dict[str, Any]) -> ExpeditionBrief:
        if isinstance(req, dict):
            req = self._coerce_dict_request(req)
        if not req.brief_id or not str(req.brief_id).strip():
            raise PrepInputError("MISSING_BRIEF_ID", "brief_id cannot be empty")

        diagnostics: list[PrepDiagnostic] = []
        cleaned_text = sanitize_brief_text(req.raw_text)
        srt_level = self._extract_srt(req.srt_level, cleaned_text, diagnostics)
        waterproof = self._extract_waterproof(req.waterproof_rating, cleaned_text, diagnostics)
        morphs = self._extract_morphologies(req.preferred_morphologies, cleaned_text, diagnostics)
        headcount = self._extract_headcount(req.headcount, cleaned_text, diagnostics)
        max_vert = self._extract_vertical_depth(req.max_vertical_m, cleaned_text, diagnostics)

        ts_candidate = req.target_entry_time
        if not ts_candidate and cleaned_text:
            match = _ISO_RE.search(cleaned_text)
            if match:
                ts_candidate = match.group(1)
        target_utc, used_clock_fallback = normalize_utc_timestamp(ts_candidate)
        if used_clock_fallback:
            diagnostics.append(
                PrepDiagnostic(
                    code="FALLBACK_ENTRY_TIME",
                    field="target_entry_utc",
                    detail="No explicit target_entry_time provided; used current UTC timestamp",
                )
            )

        return ExpeditionBrief(
            brief_id=str(req.brief_id).strip(),
            cleaned_text=cleaned_text,
            srt_level=srt_level,
            waterproof_grade=waterproof,
            preferred_morphologies=morphs,
            headcount=headcount,
            max_vertical_m=max_vert,
            target_entry_utc=target_utc,
            diagnostics=tuple(diagnostics),
            is_degraded=bool(diagnostics),
        )

    def _coerce_dict_request(self, payload: dict[str, Any]) -> RawLeaderRequest:
        if not isinstance(payload, dict):
            raise PrepInputError("INVALID_PAYLOAD", "Request payload must be a JSON object")
        morphs_raw = payload.get("preferred_morphologies") or ()
        if isinstance(morphs_raw, str):
            morphs = tuple(p.strip() for p in re.split(r"[,，、/\s]+", morphs_raw) if p.strip())
        elif isinstance(morphs_raw, (list, tuple)):
            morphs = tuple(str(x) for x in morphs_raw)
        else:
            raise PrepInputError("INVALID_MORPHOLOGY_LIST", "preferred_morphologies must be a list or string")
        return RawLeaderRequest(
            brief_id=str(payload.get("brief_id", "")).strip(),
            raw_text=str(payload.get("raw_text", "")),
            srt_level=payload.get("srt_level"),
            waterproof_rating=payload.get("waterproof_rating"),
            preferred_morphologies=morphs,
            headcount=payload.get("headcount"),
            max_vertical_m=payload.get("max_vertical_m"),
            target_entry_time=payload.get("target_entry_time"),
            metadata=dict(payload.get("metadata") or {}),
        )

    def _extract_srt(
        self,
        explicit: str | int | None,
        cleaned_text: str,
        diagnostics: list[PrepDiagnostic],
    ) -> int:
        if explicit is not None and str(explicit).strip() != "":
            if isinstance(explicit, int) and not isinstance(explicit, bool):
                if 0 <= explicit <= 4:
                    return explicit
                raise PrepInputError("OUT_OF_RANGE_SRT", f"SRT level must be in 0..4, got {explicit}")
            token = str(explicit).strip().lower()
            if token.isdigit() and 0 <= int(token) <= 4:
                return int(token)
            if token in SRT_LABEL_LEVELS:
                return SRT_LABEL_LEVELS[token]
            match = _SRT_RE.search(token)
            if match:
                return int(match.group(1))
            raise PrepInputError("INVALID_SRT_LABEL", f"Unrecognized SRT level: {explicit}")

        match = _SRT_RE.search(cleaned_text)
        if match:
            return int(match.group(1))
        lowered = cleaned_text.lower()
        for label, level in SRT_LABEL_LEVELS.items():
            if len(label) >= 2 and label in lowered:
                return level
        diagnostics.append(
            PrepDiagnostic(
                code="FALLBACK_SRT_LEVEL",
                field="srt_level",
                detail=f"Defaulted SRT level to L{self.DEFAULT_SRT_LEVEL}",
            )
        )
        return self.DEFAULT_SRT_LEVEL

    def _extract_waterproof(
        self,
        explicit: str | int | None,
        cleaned_text: str,
        diagnostics: list[PrepDiagnostic],
    ) -> int:
        if explicit is not None and str(explicit).strip() != "":
            if isinstance(explicit, int) and not isinstance(explicit, bool):
                if 0 <= explicit <= 8:
                    return explicit
                raise PrepInputError("OUT_OF_RANGE_WATERPROOF", f"Waterproof grade must be in 0..8, got {explicit}")
            token = str(explicit).strip().lower()
            if token.isdigit() and 0 <= int(token) <= 8:
                return int(token)
            if token in WATERPROOF_LABEL_GRADES:
                return WATERPROOF_LABEL_GRADES[token]
            match = _IPX_RE.search(token)
            if match:
                return int(match.group(1))
            raise PrepInputError("INVALID_WATERPROOF", f"Unrecognized waterproof rating: {explicit}")

        match = _IPX_RE.search(cleaned_text)
        if match:
            return int(match.group(1))
        lowered = cleaned_text.lower()
        for label, grade in WATERPROOF_LABEL_GRADES.items():
            if label in lowered:
                return grade
        diagnostics.append(
            PrepDiagnostic(
                code="FALLBACK_WATERPROOF",
                field="waterproof_grade",
                detail=f"Defaulted waterproof grade to IPX{self.DEFAULT_WATERPROOF}",
            )
        )
        return self.DEFAULT_WATERPROOF

    def _extract_morphologies(
        self,
        explicit: tuple[str, ...],
        cleaned_text: str,
        diagnostics: list[PrepDiagnostic],
    ) -> tuple[str, ...]:
        ordered: list[str] = []
        if explicit:
            for item in explicit:
                key = sanitize_brief_text(str(item)).lower()
                canonical = MORPHOLOGY_ALIASES.get(key)
                if canonical is None:
                    raise PrepInputError("UNKNOWN_MORPHOLOGY", f"Unsupported cave morphology: {item}")
                if canonical not in ordered:
                    ordered.append(canonical)
            return tuple(ordered)

        lowered = cleaned_text.lower()
        for alias, canonical in MORPHOLOGY_ALIASES.items():
            if alias in lowered and canonical not in ordered:
                ordered.append(canonical)
        if ordered:
            return tuple(ordered)

        diagnostics.append(
            PrepDiagnostic(
                code="FALLBACK_MORPHOLOGIES",
                field="preferred_morphologies",
                detail="No morphology keywords matched; using balanced full set",
            )
        )
        return CANONICAL_MORPHOLOGIES

    def _extract_headcount(
        self,
        explicit: int | str | None,
        cleaned_text: str,
        diagnostics: list[PrepDiagnostic],
    ) -> int:
        if explicit is not None and str(explicit).strip() != "":
            try:
                count = int(sanitize_brief_text(str(explicit)))
            except ValueError as exc:
                raise PrepInputError("INVALID_HEADCOUNT", f"Invalid headcount: {explicit}") from exc
            if count < self.MIN_HEADCOUNT or count > self.MAX_HEADCOUNT:
                raise PrepInputError(
                    "OUT_OF_RANGE_HEADCOUNT",
                    f"Headcount must be in [{self.MIN_HEADCOUNT}, {self.MAX_HEADCOUNT}], got {count}",
                )
            return count

        match = _HEADCOUNT_RE.search(cleaned_text)
        if match:
            parsed = int(match.group(1))
            if self.MIN_HEADCOUNT <= parsed <= self.MAX_HEADCOUNT:
                return parsed
            clamped = max(self.MIN_HEADCOUNT, min(self.MAX_HEADCOUNT, parsed))
            diagnostics.append(
                PrepDiagnostic(
                    code="FALLBACK_HEADCOUNT",
                    field="headcount",
                    detail=f"Clamped parsed headcount {parsed} to {clamped}",
                )
            )
            return clamped

        diagnostics.append(
            PrepDiagnostic(
                code="FALLBACK_HEADCOUNT",
                field="headcount",
                detail=f"Headcount absent in brief; defaulted to {self.DEFAULT_HEADCOUNT}",
            )
        )
        return self.DEFAULT_HEADCOUNT

    def _extract_vertical_depth(
        self,
        explicit: float | str | None,
        cleaned_text: str,
        diagnostics: list[PrepDiagnostic],
    ) -> float:
        if explicit is not None and str(explicit).strip() != "":
            try:
                val = float(sanitize_brief_text(str(explicit)))
            except ValueError as exc:
                raise PrepInputError("INVALID_VERTICAL_DEPTH", f"Invalid max_vertical_m: {explicit}") from exc
            if val <= 0.0:
                raise PrepInputError("OUT_OF_RANGE_DEPTH", "max_vertical_m must be positive")
            return val

        match = _DEPTH_RE.search(cleaned_text)
        if match:
            raw_num = float(match.group(1))
            unit = match.group(2).lower()
            if unit in {"ft", "feet", "英尺"}:
                return raw_num * 0.3048
            return raw_num

        diagnostics.append(
            PrepDiagnostic(
                code="FALLBACK_VERTICAL_DEPTH",
                field="max_vertical_m",
                detail=f"Depth omitted; defaulted to {self.DEFAULT_MAX_VERTICAL_M}m",
            )
        )
        return self.DEFAULT_MAX_VERTICAL_M


def parse_expedition_brief(payload: RawLeaderRequest | dict[str, Any]) -> ExpeditionBrief:
    """Convenience entry point for parsing leader expedition briefs."""
    return CaverPrefPrepService().parse(payload)
