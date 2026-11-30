from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from ..audio_cues import format_annotated_transcript, format_segment_line
from ..secrets import get_gemini_api_key
from ..transcribe import DEFAULT_STT_ENGINE, resolve_stt_model
from .base import (
    AdSpan,
    DetectionContext,
    DetectionReport,
    Detector,
    Segment,
    Transcript,
    snap_spans_to_silence,
)

logger = logging.getLogger("podaddeduct.detectors.gemini_decisions")

DECISION_MODEL_DEFAULT = "gemini-decision-1"
DECISION_INPUT_COST_PER_M = 0.10
MAX_API_QUESTIONS = 1000
MAX_API_INPUT_TOKENS = 262144
DEFAULT_BATCH_QUESTIONS = 800
SAFE_TOTAL_INPUT_TOKENS = 190000
MAX_TRANSCRIPT_WINDOW_TOKENS = 110000
WINDOW_OVERLAP_SEGMENTS = 25

_SHARED_RUBRIC = """You are evaluating segments of an English podcast transcript annotated with local acoustic cues.

Audio cue guide:
- LUFS:<val>(<delta>dB): Shown when segment loudness deviates >=1.5 dB from the episode's median loudness. Dynamically inserted ads are often louder (+2 to +6 dB) and heavily compressed; segments without LUFS are near median loudness.
- pre_sil / post_sil: Preceding or following silence gap in seconds. Ad splices frequently sit next to clean silence gaps.
- dE:+/-X.XdB: Sudden jump in RMS energy vs. the previous segment.
- shift:HIGH: Large spectral/timbre change (different microphone, studio acoustics, voice, or music bed).

What counts as TRUE (advertisement / cuttable sponsor segment):
1. Dynamically inserted pre-roll, mid-roll, or post-roll commercials.
2. Host-read sponsor advertisements (brand/product pitch + offer, URL, promo code, or call-to-action).
3. Direct host "tee-up" segues immediately leading into an ad break (e.g., "This episode is brought to you by...", "Let's take a quick break for...") and brief return transitions ("Welcome back to the show").
4. House promos that interrupt content as structured commercial spots.

What counts as FALSE (keep in episode):
1. Normal show discussion, analysis, storytelling, interviews, or banter.
2. Organic mentions of brands, products, apps, sponsors, or companies during normal conversation.
3. News or commentary ABOUT commercials, marketing campaigns, or business deals.
4. Non-commercial intros/outros that are part of the show itself.
"""


def _estimate_tokens(text: str) -> int:
    # Conservative estimate for mixed prose + dense numeric/bracketed transcript metadata.
    return max(1, int(math.ceil(len(text) / 1.8)))


def _question_for_segment(seg: Segment) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": f"Is segment [S{seg.id:04d}] an ad, sponsor read, or direct ad-break segue?",
        "criteria": {
            "true_description": "Commercial ad, sponsor read, or direct ad-break tee-up/return segue.",
            "false_description": "Show content, banter, or organic brand mention.",
        },
    }


def _estimate_question_tokens(seg: Segment) -> int:
    payload = json.dumps({f"seg_{seg.id:04d}": _question_for_segment(seg)}, separators=(",", ":"))
    return _estimate_tokens(payload) + 12


def _is_token_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "exceeds the maximum number of tokens" in msg
        or "input token count" in msg
        or "token limit" in msg
    )


def _build_windows(
    transcript: Transcript,
    *,
    max_window_tokens: int = MAX_TRANSCRIPT_WINDOW_TOKENS,
    overlap_segments: int = WINDOW_OVERLAP_SEGMENTS,
) -> list[tuple[int, int]]:
    """Return index slices [(start_idx, end_idx)] fitting comfortably inside context limit."""
    n = len(transcript.segments)
    if n == 0:
        return []
    full_text = f"{_SHARED_RUBRIC}\nTRANSCRIPT:\n{format_annotated_transcript(transcript)}"
    if _estimate_tokens(full_text) <= max_window_tokens:
        return [(0, n)]

    windows: list[tuple[int, int]] = []
    rubric_tokens = _estimate_tokens(_SHARED_RUBRIC) + 300
    budget = max(15000, max_window_tokens - rubric_tokens)
    start = 0
    while start < n:
        tok = 0
        end = start
        while end < n:
            seg = transcript.segments[end]
            line_tok = _estimate_tokens(format_segment_line(seg)) + 2
            if end > start and tok + line_tok > budget:
                break
            tok += line_tok
            end += 1
        windows.append((start, end))
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_segments)
        start = next_start
    return windows


def _pack_question_batches(
    segments: list[Segment],
    *,
    shared_input_tokens_est: int,
    max_questions: int,
    max_total_tokens: int = SAFE_TOTAL_INPUT_TOKENS,
) -> list[list[Segment]]:
    """Pack segments into question batches respecting both count and total token limits."""
    batches: list[list[Segment]] = []
    cur: list[Segment] = []
    cur_q_tokens = 0
    room = max(4000, max_total_tokens - shared_input_tokens_est)

    for seg in segments:
        q_tok = _estimate_question_tokens(seg)
        if cur and (len(cur) >= max_questions or (cur_q_tokens + q_tok) > room):
            batches.append(cur)
            cur = []
            cur_q_tokens = 0
        cur.append(seg)
        cur_q_tokens += q_tok

    if cur:
        batches.append(cur)
    return batches


def _is_fatal_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "401",
            "403",
            "api key",
            "api_key",
            "permission_denied",
            "unauthenticated",
            "quota",
            "resource_exhausted",
            "invalid argument",
            "400",
        )
    )


def _group_runs(
    indices: list[bool],
    segments: list[Segment],
    *,
    max_gap_segments: int,
    max_gap_seconds: float,
) -> list[tuple[int, int]]:
    """Group True mask indices into [start_idx, end_idx] bridging tiny interior gaps."""
    n = len(indices)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not indices[i]:
            i += 1
            continue
        end = i
        j = i + 1
        while j < n:
            if indices[j]:
                end = j
                j += 1
                continue
            # Look ahead up to max_gap_segments to see if True resumes quickly.
            found_next: int | None = None
            limit = min(n, j + max_gap_segments + 1)
            for k in range(j + 1, limit):
                if indices[k]:
                    gap_dur = segments[k].start - segments[end].end
                    if gap_dur <= max_gap_seconds:
                        found_next = k
                    break
            if found_next is not None:
                end = found_next
                j = found_next + 1
            else:
                break
        runs.append((i, end))
        i = end + 1
    return runs


def group_segment_probabilities(
    segments: list[Segment],
    scores: dict[int, float],
    *,
    ad_threshold: float = 0.65,
    borderline_low: float = 0.35,
    high_conf_threshold: float = 0.80,
    min_segments: int = 2,
    max_gap_segments: int = 2,
    max_gap_seconds: float = 10.0,
    min_span_seconds: float = 10.0,
    max_span_seconds: float = 360.0,
) -> tuple[list[AdSpan], list[AdSpan]]:
    """Group per-segment P(ad) scores into cut spans and borderline candidates."""
    n = len(segments)
    if n == 0:
        return [], []

    probs = [float(scores.get(seg.id, 0.0)) for seg in segments]
    core = [p >= ad_threshold for p in probs]

    raw_runs = _group_runs(
        core,
        segments,
        max_gap_segments=max_gap_segments,
        max_gap_seconds=max_gap_seconds,
    )

    # Filter isolated 1-segment blips unless long & very confident.
    kept_runs: list[tuple[int, int]] = []
    for lo, hi in raw_runs:
        count = hi - lo + 1
        dur = segments[hi].end - segments[lo].start
        peak = max(probs[lo : hi + 1])
        if count >= min_segments or (dur >= 15.0 and peak >= 0.85):
            kept_runs.append((lo, hi))

    # Hysteresis expansion: include immediate segue/return lines >= borderline_low.
    expanded: list[tuple[int, int]] = []
    for idx, (lo, hi) in enumerate(kept_runs):
        prev_hi = expanded[-1][1] if expanded else -1
        next_lo = kept_runs[idx + 1][0] if idx + 1 < len(kept_runs) else n
        steps = 0
        while (
            steps < 2
            and lo - 1 > prev_hi
            and probs[lo - 1] >= borderline_low
            and (segments[lo].start - segments[lo - 1].end) <= 3.0
        ):
            lo -= 1
            steps += 1
        steps = 0
        while (
            steps < 2
            and hi + 1 < next_lo
            and probs[hi + 1] >= borderline_low
            and (segments[hi + 1].start - segments[hi].end) <= 3.0
        ):
            hi += 1
            steps += 1
        if expanded and (segments[lo].start - segments[expanded[-1][1]].end) <= 2.0:
            expanded[-1] = (expanded[-1][0], hi)
        else:
            expanded.append((lo, hi))

    spans: list[AdSpan] = []
    candidates: list[AdSpan] = []
    covered = [False] * n

    for lo, hi in expanded:
        start = segments[lo].start
        end = segments[hi].end
        dur = end - start
        mean_p = sum(probs[lo : hi + 1]) / float(hi - lo + 1)
        seg_ids = [segments[k].id for k in range(lo, hi + 1)]

        if dur > 600.0:
            logger.warning(
                "Dropping oversized Decisions run %.1f-%.1f (%.0fs)", start, end, dur
            )
            continue

        if dur < min_span_seconds:
            if mean_p >= borderline_low:
                candidates.append(
                    AdSpan(
                        start=round(start, 3),
                        end=round(end, 3),
                        confidence=round(mean_p, 4),
                        ad_type="sponsor_ad",
                        reason=f"short borderline stretch ({dur:.1f}s, p={mean_p:.2f})",
                        segment_ids=seg_ids,
                        borderline=True,
                    )
                )
            continue

        for k in range(lo, hi + 1):
            covered[k] = True

        is_borderline = mean_p < high_conf_threshold or dur > max_span_seconds
        spans.append(
            AdSpan(
                start=round(start, 3),
                end=round(end, 3),
                confidence=round(mean_p, 4),
                ad_type="sponsor_ad",
                reason=f"gemini-decision-1 mean P(ad)={mean_p:.2f} over {len(seg_ids)} segments",
                segment_ids=seg_ids,
                borderline=is_borderline,
            )
        )

    # Extract near-miss borderline candidates outside cut spans for QA / Backend C tie-breaking.
    cand_mask = [not covered[i] and probs[i] >= borderline_low for i in range(n)]
    cand_runs = _group_runs(
        cand_mask,
        segments,
        max_gap_segments=1,
        max_gap_seconds=5.0,
    )
    for lo, hi in cand_runs:
        if any(covered[k] for k in range(lo, hi + 1)):
            continue
        count = hi - lo + 1
        dur = segments[hi].end - segments[lo].start
        mean_p = sum(probs[lo : hi + 1]) / float(count)
        if (count >= 2 or dur >= 10.0) and mean_p >= 0.38:
            candidates.append(
                AdSpan(
                    start=round(segments[lo].start, 3),
                    end=round(segments[hi].end, 3),
                    confidence=round(mean_p, 4),
                    ad_type="sponsor_ad",
                    reason=f"near-miss candidate mean P(ad)={mean_p:.2f}",
                    segment_ids=[segments[k].id for k in range(lo, hi + 1)],
                    borderline=True,
                )
            )

    return spans, candidates


class GeminiDecisionsDetector(Detector):
    """Backend B: Local Apple Silicon STT + FFmpeg acoustic cues + Gemini Decisions API (`gemini-decision-1`)."""

    name = "decisions"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DECISION_MODEL_DEFAULT,
        stt_engine: str = DEFAULT_STT_ENGINE,
        whisper_model: str | None = None,
        ad_threshold: float = 0.65,
        borderline_low: float = 0.35,
        high_conf_threshold: float = 0.80,
        min_segments: int = 2,
        max_gap_segments: int = 2,
        max_gap_seconds: float = 10.0,
        min_span_seconds: float = 10.0,
        max_span_seconds: float = 360.0,
        max_questions_per_request: int = DEFAULT_BATCH_QUESTIONS,
        silence_snap_window: float = 2.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.stt_engine = stt_engine
        self.whisper_model = resolve_stt_model(stt_engine, whisper_model)
        self.ad_threshold = ad_threshold
        self.borderline_low = borderline_low
        self.high_conf_threshold = high_conf_threshold
        self.min_segments = min_segments
        self.max_gap_segments = max_gap_segments
        self.max_gap_seconds = max_gap_seconds
        self.min_span_seconds = min_span_seconds
        self.max_span_seconds = max_span_seconds
        self.max_questions_per_request = max(1, min(950, int(max_questions_per_request)))
        self.silence_snap_window = silence_snap_window
        self.max_retries = max(1, int(max_retries))

    def _build_client(self):
        from google import genai

        key = (self.api_key or "").strip() or get_gemini_api_key()
        if not key:
            raise RuntimeError(
                "No Gemini API key configured. Set GEMINI_API_KEY in .env or environment."
            )
        return genai.Client(api_key=key, http_options={"api_version": "v1beta"})

    def _call_decisions(self, client, shared_input: str, questions: dict[str, dict[str, Any]]):
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return client.decisions.create(
                    model=self.model,
                    input=shared_input,
                    questions=questions,
                )
            except Exception as exc:
                last_exc = exc
                if _is_fatal_api_error(exc) or attempt >= self.max_retries:
                    raise
                wait = min(30.0, float(2 ** attempt))
                logger.warning(
                    "Gemini Decisions attempt %d failed (%s); retrying in %.0fs",
                    attempt,
                    exc,
                    wait,
                )
                time.sleep(wait)
        assert last_exc is not None
        raise last_exc

    def find_ad_spans(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> list[AdSpan]:
        return self.detect_with_report(mp3_path, context=context).spans

    def detect_with_report(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> DetectionReport:
        path = Path(mp3_path)
        if not path.exists():
            raise FileNotFoundError(path)

        t_total = time.monotonic()
        ctx = context or DetectionContext(
            stt_engine=self.stt_engine,
            whisper_model=self.whisper_model,
        )

        if ctx.transcript is not None:
            transcript = ctx.transcript
        else:
            from ..transcribe import load_or_build_annotated_transcript

            transcript = load_or_build_annotated_transcript(
                path,
                engine=ctx.stt_engine,
                model=ctx.whisper_model or self.whisper_model,
                cache_dir=ctx.cache_dir,
                use_cache=ctx.use_cache,
            )
            ctx.transcript = transcript

        if not transcript.segments:
            return DetectionReport(
                backend=self.name,
                spans=[],
                runtime_seconds=time.monotonic() - t_total,
                transcribe_seconds=transcript.transcribe_seconds,
                cues_seconds=transcript.cues_seconds,
                model=self.model,
            )

        client = self._build_client()
        t_inf = time.monotonic()

        windows = _build_windows(transcript)
        score_lists: dict[int, list[float]] = {}
        total_input_tokens = 0
        total_output_tokens = 0
        total_cached_tokens = 0
        api_calls = 0

        for win_lo, win_hi in windows:
            body = format_annotated_transcript(transcript, seg_slice=(win_lo, win_hi))
            shared_input = f"{_SHARED_RUBRIC}\nTRANSCRIPT:\n{body}"
            input_tokens_est = _estimate_tokens(shared_input)
            win_segments = transcript.segments[win_lo:win_hi]
            pending_batches = _pack_question_batches(
                win_segments,
                shared_input_tokens_est=input_tokens_est,
                max_questions=self.max_questions_per_request,
            )

            while pending_batches:
                batch_segs = pending_batches.pop(0)
                questions = {
                    f"seg_{seg.id:04d}": _question_for_segment(seg)
                    for seg in batch_segs
                }
                try:
                    resp = self._call_decisions(client, shared_input, questions)
                except Exception as exc:
                    if _is_token_limit_error(exc) and len(batch_segs) > 1:
                        mid = len(batch_segs) // 2
                        logger.warning(
                            "Gemini Decisions batch of %d questions hit token limit; splitting into %d + %d",
                            len(batch_segs),
                            mid,
                            len(batch_segs) - mid,
                        )
                        pending_batches = [batch_segs[:mid], batch_segs[mid:]] + pending_batches
                        continue
                    raise
                api_calls += 1

                answers = getattr(resp, "answers", None) or {}
                for seg in batch_segs:
                    qid = f"seg_{seg.id:04d}"
                    ans = answers.get(qid)
                    if ans is None:
                        continue
                    prob = getattr(ans, "noul", None)
                    if prob is not None:
                        score_lists.setdefault(seg.id, []).append(float(prob))

                usage = getattr(resp, "usage", None)
                if usage is not None:
                    total_input_tokens += int(getattr(usage, "total_input_tokens", 0) or 0)
                    total_output_tokens += int(getattr(usage, "total_output_tokens", 0) or 0)
                    total_cached_tokens += int(getattr(usage, "total_cached_tokens", 0) or 0)

        inference_s = time.monotonic() - t_inf
        raw_scores: dict[int, float] = {
            seg_id: sum(vals) / float(len(vals)) for seg_id, vals in score_lists.items()
        }

        spans, candidates = group_segment_probabilities(
            transcript.segments,
            raw_scores,
            ad_threshold=self.ad_threshold,
            borderline_low=self.borderline_low,
            high_conf_threshold=self.high_conf_threshold,
            min_segments=self.min_segments,
            max_gap_segments=self.max_gap_segments,
            max_gap_seconds=self.max_gap_seconds,
            min_span_seconds=self.min_span_seconds,
            max_span_seconds=self.max_span_seconds,
        )

        spans = snap_spans_to_silence(
            spans,
            transcript.silence_gaps,
            path,
            transcript.duration,
            window=self.silence_snap_window,
        )

        est_cost = (total_input_tokens / 1_000_000.0) * DECISION_INPUT_COST_PER_M
        report = DetectionReport(
            backend=self.name,
            spans=spans,
            runtime_seconds=time.monotonic() - t_total,
            transcribe_seconds=transcript.transcribe_seconds,
            cues_seconds=transcript.cues_seconds,
            inference_seconds=inference_s,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cached_tokens=total_cached_tokens,
            estimated_cost_usd=est_cost,
            model=self.model,
            raw_segment_scores=raw_scores,
            candidates=candidates,
            metadata={"api_calls": api_calls, "windows": len(windows)},
        )
        ctx.shared_reports[self.name] = report
        return report
