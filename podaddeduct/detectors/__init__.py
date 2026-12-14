from __future__ import annotations

from .adtagger import PodcastAdTaggerDetector
from .base import (
    AdSpan,
    DetectionContext,
    DetectionReport,
    Detector,
    Segment,
    Transcript,
    Word,
    snap_spans_to_silence,
)
from .gemini_decisions import GeminiDecisionsDetector
from .gemini_hydrogen import (
    GeminiHybridDetector,
    GeminiHydrogenDetector,
    _supports_temperature,
    escalate_suspicious_windows,
    find_suspicious_uncut_windows,
)

BACKEND_ALIASES: dict[str, str] = {
    "a": "adtagger",
    "adtagger": "adtagger",
    "podcast-ad-tagger": "adtagger",
    "b": "decisions",
    "decisions": "decisions",
    "gemini-decision-1": "decisions",
    "c": "hydrogen",
    "hydrogen": "hydrogen",
    "gemini-4-hydrogen": "hydrogen",
    "bc": "decisions+hydrogen",
    "b+c": "decisions+hydrogen",
    "hybrid": "decisions+hydrogen",
    "decisions+hydrogen": "decisions+hydrogen",
}


_VALID_THINKING = {"MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"}


def _parse_llm_spec(name: str) -> tuple[str, str | None] | None:
    raw = (name or "").strip().lower()
    if raw.startswith("llm:"):
        rest = raw[4:]
    elif raw.startswith("gemini-") and raw != "gemini-decision-1":
        rest = raw
    else:
        return None
    if ":" in rest:
        model, tl = rest.rsplit(":", 1)
        if tl.upper() in _VALID_THINKING and model.strip():
            return model.strip(), tl.upper()
    if not rest.strip():
        return None
    return rest.strip(), None


def canonical_backend_name(name: str) -> str:
    key = (name or "").strip().lower()
    if key in BACKEND_ALIASES:
        return BACKEND_ALIASES[key]
    spec = _parse_llm_spec(key)
    if spec is not None:
        model, tl = spec
        return f"llm:{model}:{tl.lower()}" if tl else f"llm:{model}"
    valid = ", ".join(sorted({"a", "b", "c", "bc", "adtagger", "decisions", "hydrogen", "decisions+hydrogen"}))
    raise ValueError(f"Unknown backend '{name}'. Choose from: {valid}, or llm:<gemini-model>[:thinking]")


def create_detector(name: str, **kwargs) -> Detector:
    canon = canonical_backend_name(name)
    if canon == "adtagger":
        return PodcastAdTaggerDetector(**kwargs)
    if canon == "decisions":
        return GeminiDecisionsDetector(**kwargs)
    if canon == "hydrogen":
        return GeminiHydrogenDetector(**kwargs)
    if canon == "decisions+hydrogen":
        return GeminiHybridDetector(**kwargs)
    if canon.startswith("llm:"):
        spec = _parse_llm_spec(canon)
        assert spec is not None
        model, tl = spec
        kw = dict(kwargs)
        kw["model"] = model
        if tl:
            kw["thinking_level"] = tl
        eff_tl = kw.get("thinking_level")
        default_label = f"{model}({str(eff_tl).lower()})" if eff_tl else model
        kw.setdefault("backend_label", default_label)
        return GeminiHydrogenDetector(**kw)
    raise ValueError(f"Unsupported backend: {name}")


__all__ = [
    "AdSpan",
    "BACKEND_ALIASES",
    "DetectionContext",
    "DetectionReport",
    "Detector",
    "GeminiDecisionsDetector",
    "GeminiHybridDetector",
    "GeminiHydrogenDetector",
    "PodcastAdTaggerDetector",
    "Segment",
    "Transcript",
    "Word",
    "canonical_backend_name",
    "create_detector",
    "escalate_suspicious_windows",
    "find_suspicious_uncut_windows",
    "snap_spans_to_silence",
]
