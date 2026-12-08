"""Data contracts and domain tables for caver expedition preference parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_MORPHOLOGIES: tuple[str, ...] = ("shaft", "stream", "dry_gallery")

MORPHOLOGY_ALIASES: dict[str, str] = {
    "shaft": "shaft",
    "vertical": "shaft",
    "pit": "shaft",
    "tiankeng": "shaft",
    "竖井": "shaft",
    "天坑": "shaft",
    "落水洞": "shaft",
    "stream": "stream",
    "water": "stream",
    "siphon": "stream",
    "river": "stream",
    "水洞": "stream",
    "暗河": "stream",
    "地下河": "stream",
    "虹吸": "stream",
    "dry_gallery": "dry_gallery",
    "dry": "dry_gallery",
    "gallery": "dry_gallery",
    "fossil": "dry_gallery",
    "hall": "dry_gallery",
    "旱洞": "dry_gallery",
    "干洞": "dry_gallery",
    "廊道": "dry_gallery",
    "化石洞": "dry_gallery",
}

SRT_LABEL_LEVELS: dict[str, int] = {
    "l0": 0,
    "none": 0,
    "horizontal": 0,
    "平洞": 0,
    "观光": 0,
    "l1": 1,
    "basic": 1,
    "初级": 1,
    "基础": 1,
    "l2": 2,
    "intermediate": 2,
    "中级": 2,
    "常规": 2,
    "l3": 3,
    "advanced": 3,
    "高级": 3,
    "救援": 3,
    "l4": 4,
    "expedition": 4,
    "专家": 4,
    "深井": 4,
}

WATERPROOF_LABEL_GRADES: dict[str, int] = {
    "ipx0": 0,
    "ipx1": 1,
    "ipx2": 2,
    "dry": 2,
    "干燥": 2,
    "防滴": 2,
    "ipx3": 3,
    "ipx4": 4,
    "splash": 4,
    "防溅": 4,
    "ipx5": 5,
    "ipx6": 6,
    "wade": 6,
    "涉水": 6,
    "涉水级": 6,
    "ipx7": 7,
    "immersion": 7,
    "浸水": 7,
    "ipx8": 8,
    "siphon_dive": 8,
    "潜水": 8,
    "潜洞": 8,
}

FULLWIDTH_TRANSLATION = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－．：｜，、（）",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-.:|,,()",
)

ZERO_WIDTH_CHARS: tuple[str, ...] = ("\ufeff", "\u200b", "\u200c", "\u200d", "\u2060")


class PrepInputError(ValueError):
    """Raised when expedition leader brief input is structurally invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class RawLeaderRequest:
    """Raw incoming expedition request before normalization."""

    brief_id: str
    raw_text: str = ""
    srt_level: str | int | None = None
    waterproof_rating: str | int | None = None
    preferred_morphologies: tuple[str, ...] = ()
    headcount: int | str | None = None
    max_vertical_m: float | str | None = None
    target_entry_time: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrepDiagnostic:
    """Structured diagnostic emitted during preference normalization."""

    code: str
    field: str
    detail: str


@dataclass(frozen=True)
class ExpeditionBrief:
    """Normalized expedition constraints consumed by downstream ranking modules."""

    brief_id: str
    cleaned_text: str
    srt_level: int
    waterproof_grade: int
    preferred_morphologies: tuple[str, ...]
    headcount: int
    max_vertical_m: float
    target_entry_utc: str
    diagnostics: tuple[PrepDiagnostic, ...] = ()
    is_degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "brief_id": self.brief_id,
            "cleaned_text": self.cleaned_text,
            "srt_level": self.srt_level,
            "waterproof_grade": self.waterproof_grade,
            "preferred_morphologies": list(self.preferred_morphologies),
            "headcount": self.headcount,
            "max_vertical_m": round(self.max_vertical_m, 3),
            "target_entry_utc": self.target_entry_utc,
            "is_degraded": self.is_degraded,
            "diagnostics": [
                {"code": d.code, "field": d.field, "detail": d.detail}
                for d in self.diagnostics
            ],
        }
