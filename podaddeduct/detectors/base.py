from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..intervals import Interval


@dataclass(slots=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Word:
        return cls(
            text=str(data.get("text") or ""),
            start=float(data["start"]),
            end=float(data["end"]),
            probability=float(data.get("probability", 1.0)),
        )


@dataclass(slots=True)
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    lufs: float | None = None
    lufs_delta: float | None = None
    pre_silence_s: float = 0.0
    post_silence_s: float = 0.0
    spectral_shift: float | None = None
    rms_db: float | None = None
    energy_delta_db: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
            "lufs": None if self.lufs is None else round(self.lufs, 2),
            "lufs_delta": None if self.lufs_delta is None else round(self.lufs_delta, 2),
            "pre_silence_s": round(self.pre_silence_s, 3),
            "post_silence_s": round(self.post_silence_s, 3),
            "spectral_shift": None if self.spectral_shift is None else round(self.spectral_shift, 3),
            "rms_db": None if self.rms_db is None else round(self.rms_db, 2),
            "energy_delta_db": None if self.energy_delta_db is None else round(self.energy_delta_db, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        return cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data.get("text") or ""),
            words=[Word.from_dict(w) for w in (data.get("words") or [])],
            lufs=None if data.get("lufs") is None else float(data["lufs"]),
            lufs_delta=None if data.get("lufs_delta") is None else float(data["lufs_delta"]),
            pre_silence_s=float(data.get("pre_silence_s") or 0.0),
            post_silence_s=float(data.get("post_silence_s") or 0.0),
            spectral_shift=None if data.get("spectral_shift") is None else float(data["spectral_shift"]),
            rms_db=None if data.get("rms_db") is None else float(data["rms_db"]),
            energy_delta_db=None if data.get("energy_delta_db") is None else float(data["energy_delta_db"]),
        )


@dataclass(slots=True)
class Transcript:
    audio_path: str
    duration: float
    language: str
    model: str
    segments: list[Segment]
    silence_gaps: list[Interval] = field(default_factory=list)
    episode_median_lufs: float | None = None
    transcribe_seconds: float = 0.0
    cues_seconds: float = 0.0

    def segment_by_id(self, seg_id: int) -> Segment | None:
        if 0 <= seg_id < len(self.segments) and self.segments[seg_id].id == seg_id:
            return self.segments[seg_id]
        for seg in self.segments:
            if seg.id == seg_id:
                return seg
        return None

    def overlapping_segments(self, start: float, end: float) -> list[Segment]:
        hits = [s for s in self.segments if s.end > start and s.start < end]
        if hits or not self.segments:
            return hits
        mid = 0.5 * (start + end)
        nearest = min(self.segments, key=lambda s: abs(0.5 * (s.start + s.end) - mid))
        return [nearest]

    def text_for_span(self, start: float, end: float, *, context_segments: int = 1) -> str:
        """Return transcript lines overlapping [start, end) with surrounding context."""
        if not self.segments:
            return ""
        hits = [i for i, s in enumerate(self.segments) if s.end > start and s.start < end]
        if not hits:
            return ""
        first_idx = max(0, hits[0] - context_segments)
        last_idx = min(len(self.segments) - 1, hits[-1] + context_segments)
        hit_set = set(hits)
        lines: list[str] = []
        for idx in range(first_idx, last_idx + 1):
            seg = self.segments[idx]
            prefix = "CUT " if idx in hit_set else "CTX "
            lines.append(
                f"[{prefix}S{seg.id:04d} {_fmt_ts(seg.start)}-{_fmt_ts(seg.end)}] {seg.text}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_path": self.audio_path,
            "duration": round(self.duration, 3),
            "language": self.language,
            "model": self.model,
            "segments": [s.to_dict() for s in self.segments],
            "silence_gaps": [
                {"start": round(g.start, 3), "end": round(g.end, 3)}
                for g in self.silence_gaps
            ],
            "episode_median_lufs": (
                None if self.episode_median_lufs is None else round(self.episode_median_lufs, 2)
            ),
            "transcribe_seconds": round(self.transcribe_seconds, 3),
            "cues_seconds": round(self.cues_seconds, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        return cls(
            audio_path=str(data.get("audio_path") or ""),
            duration=float(data.get("duration") or 0.0),
            language=str(data.get("language") or "en"),
            model=str(data.get("model") or ""),
            segments=[Segment.from_dict(s) for s in (data.get("segments") or [])],
            silence_gaps=[
                Interval(float(g["start"]), float(g["end"]))
                for g in (data.get("silence_gaps") or [])
            ],
            episode_median_lufs=(
                None
                if data.get("episode_median_lufs") is None
                else float(data["episode_median_lufs"])
            ),
            transcribe_seconds=float(data.get("transcribe_seconds") or 0.0),
            cues_seconds=float(data.get("cues_seconds") or 0.0),
        )


@dataclass(slots=True)
class AdSpan:
    start: float
    end: float
    confidence: float = 1.0
    ad_type: str = "sponsor_ad"
    sponsor: str = ""
    reason: str = ""
    segment_ids: list[int] = field(default_factory=list)
    borderline: bool = False
    tie_broken_by: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_interval(self) -> Interval:
        return Interval(self.start, self.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "confidence": round(self.confidence, 4),
            "ad_type": self.ad_type,
            "sponsor": self.sponsor,
            "reason": self.reason,
            "segment_ids": list(self.segment_ids),
            "borderline": self.borderline,
            "tie_broken_by": self.tie_broken_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdSpan:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            confidence=float(data.get("confidence", 1.0)),
            ad_type=str(data.get("ad_type") or "sponsor_ad"),
            sponsor=str(data.get("sponsor") or ""),
            reason=str(data.get("reason") or ""),
            segment_ids=[int(x) for x in (data.get("segment_ids") or [])],
            borderline=bool(data.get("borderline", False)),
            tie_broken_by=data.get("tie_broken_by"),
        )


@dataclass(slots=True)
class DetectionReport:
    backend: str
    spans: list[AdSpan]
    runtime_seconds: float
    transcribe_seconds: float = 0.0
    cues_seconds: float = 0.0
    inference_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str = ""
    raw_segment_scores: dict[int, float] = field(default_factory=dict)
    candidates: list[AdSpan] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_ad_seconds(self) -> float:
        return sum(s.duration for s in self.spans)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "spans": [s.to_dict() for s in self.spans],
            "candidates": [c.to_dict() for c in self.candidates],
            "total_ad_seconds": round(self.total_ad_seconds, 3),
            "runtime_seconds": round(self.runtime_seconds, 3),
            "transcribe_seconds": round(self.transcribe_seconds, 3),
            "cues_seconds": round(self.cues_seconds, 3),
            "inference_seconds": round(self.inference_seconds, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "raw_segment_scores": {str(k): round(v, 4) for k, v in self.raw_segment_scores.items()},
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectionReport:
        raw_scores = data.get("raw_segment_scores") or {}
        return cls(
            backend=str(data.get("backend") or ""),
            model=str(data.get("model") or ""),
            spans=[AdSpan.from_dict(s) for s in (data.get("spans") or [])],
            candidates=[AdSpan.from_dict(c) for c in (data.get("candidates") or [])],
            runtime_seconds=float(data.get("runtime_seconds") or 0.0),
            transcribe_seconds=float(data.get("transcribe_seconds") or 0.0),
            cues_seconds=float(data.get("cues_seconds") or 0.0),
            inference_seconds=float(data.get("inference_seconds") or 0.0),
            input_tokens=int(data.get("input_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            cached_tokens=int(data.get("cached_tokens") or 0),
            estimated_cost_usd=float(data.get("estimated_cost_usd") or 0.0),
            raw_segment_scores={int(k): float(v) for k, v in raw_scores.items()},
            error=data.get("error"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class DetectionContext:
    transcript: Transcript | None = None
    cache_dir: Path | None = None
    use_cache: bool = True
    stt_engine: str = "parakeet"
    whisper_model: str | None = None
    shared_reports: dict[str, DetectionReport] = field(default_factory=dict)


class Detector(ABC):
    name: str = "base"

    @abstractmethod
    def find_ad_spans(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> list[AdSpan]:
        """Detect commercial/sponsor ad spans in an audio file."""

    def detect_with_report(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> DetectionReport:
        import time

        t0 = time.monotonic()
        spans = self.find_ad_spans(mp3_path, context=context)
        dt = time.monotonic() - t0
        return DetectionReport(
            backend=self.name,
            spans=spans,
            runtime_seconds=dt,
            inference_seconds=dt,
        )


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _nearest_silence_edge(
    t: float,
    silence_gaps: list[Interval],
    *,
    prefer: str,
    window: float,
) -> float | None:
    """Return midpoint of best matching silence gap near timestamp t, or None."""
    if not silence_gaps or window <= 0:
        return None
    if prefer == "before":
        lo, hi = max(0.0, t - window), t + min(0.5, window * 0.25)
    else:
        lo, hi = max(0.0, t - min(0.5, window * 0.25)), t + window

    best_mid: float | None = None
    best_dist = float("inf")
    for gap in silence_gaps:
        if gap.end < lo or gap.start > hi:
            continue
        mid = 0.5 * (gap.start + gap.end)
        # Clamp midpoint into the search window while staying inside the silence gap.
        snapped = max(gap.start, min(gap.end, max(lo, min(hi, mid))))
        dist = abs(snapped - t)
        if dist < best_dist:
            best_dist = dist
            best_mid = snapped
    return best_mid


def snap_spans_to_silence(
    spans: list[AdSpan],
    silence_gaps: list[Interval],
    audio_path: Path | str | None,
    duration: float,
    *,
    window: float = 2.0,
    early_clamp: float = 3.0,
    late_clamp: float = 3.0,
    first_seg_id: int | None = None,
    last_seg_id: int | None = None,
    edge_music_clamp: float = 30.0,
) -> list[AdSpan]:
    """Snap ad span boundaries to nearby silence gaps (or RMS valleys if needed)."""
    if not spans:
        return []

    from ..seed import snap_edges_windowed

    path_obj = Path(audio_path) if audio_path else None
    can_rms_fallback = bool(path_obj and path_obj.exists() and duration > 0)

    out: list[AdSpan] = []
    for span in spans:
        start = max(0.0, span.start)
        end = min(duration, span.end) if duration > 0 else span.end

        starts_at_first_seg = (
            first_seg_id is not None
            and bool(span.segment_ids)
            and span.segment_ids[0] == first_seg_id
            and start <= edge_music_clamp
        )
        ends_at_last_seg = (
            last_seg_id is not None
            and bool(span.segment_ids)
            and span.segment_ids[-1] == last_seg_id
            and duration > 0
            and (duration - end) <= edge_music_clamp
        )

        if start <= early_clamp or starts_at_first_seg:
            new_start = 0.0
        else:
            sil_start = _nearest_silence_edge(start, silence_gaps, prefer="before", window=window)
            if sil_start is not None:
                new_start = sil_start
            elif can_rms_fallback:
                snapped = snap_edges_windowed(
                    [Interval(start, end)],
                    path_obj,
                    duration,
                    window=window,
                )
                new_start = snapped[0].start if snapped else start
            else:
                new_start = start

        if (duration > 0 and end >= duration - late_clamp) or ends_at_last_seg:
            new_end = duration
        else:
            sil_end = _nearest_silence_edge(end, silence_gaps, prefer="after", window=window)
            if sil_end is not None:
                new_end = sil_end
            elif can_rms_fallback:
                snapped = snap_edges_windowed(
                    [Interval(start, end)],
                    path_obj,
                    duration,
                    window=window,
                )
                new_end = snapped[0].end if snapped else end
            else:
                new_end = end

        if duration > 0:
            new_start = max(0.0, min(duration, new_start))
            new_end = max(0.0, min(duration, new_end))
        if new_end <= new_start + 0.5:
            new_start, new_end = start, end

        out.append(
            AdSpan(
                start=round(new_start, 3),
                end=round(new_end, 3),
                confidence=span.confidence,
                ad_type=span.ad_type,
                sponsor=span.sponsor,
                reason=span.reason,
                segment_ids=list(span.segment_ids),
                borderline=span.borderline,
                tie_broken_by=span.tie_broken_by,
            )
        )
    return out
