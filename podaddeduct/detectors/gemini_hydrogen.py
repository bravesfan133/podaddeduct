from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..audio_cues import format_annotated_transcript, format_bare_transcript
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
from .gemini_decisions import GeminiDecisionsDetector, _is_fatal_api_error

logger = logging.getLogger("podaddeduct.detectors.gemini_hydrogen")

HYDROGEN_MODEL_DEFAULT = "gemini-4-hydrogen"
HYDROGEN_INPUT_COST_PER_M = 1.50
HYDROGEN_CACHED_INPUT_COST_PER_M = 0.075
HYDROGEN_OUTPUT_COST_PER_M = 7.50

# Standard-tier list prices (USD per 1M tokens): (input, cached_input, output+thinking).
# Flex and Batch tiers apply a 50% discount multiplier (0.5x).
GEMINI_MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-3.5-flash-lite": (0.30, 0.030, 2.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-3.7-flash": (0.75, 0.075, 3.75),
    "gemini-3.6-flash": (0.75, 0.075, 3.75),
    "gemini-3.5-flash": (1.50, 0.150, 9.00),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-4-neon": (3.00, 0.150, 15.00),
    "gemini-4-argon": (4.00, 0.200, 20.00),
    "gemini-4-carbon": (4.00, 0.200, 20.00),
}

_BARE_SYSTEM_PROMPT = """You are a precise podcast advertisement boundary detector.

The transcript uses `<id>: <text>` lines with `[gap X.Xs]` markers for pauses >= 1.5s.
Return the EXACT inclusive `start_segment_id` and `end_segment_id` for each individual commercial ad read:
- Emit ONE item per individual sponsor/commercial (adjacent back-to-back sponsors in the same break are merged automatically).
- Dynamic pre-roll, mid-roll, and post-roll commercials (including standalone gambling/pharma/legal disclaimers like "Must be 21+ ... 1-800-GAMBLER" even after a pause or sign-off).
- Host-read sponsor pitches (brand pitch + promo code, URL, or CTA), including short 8–15s sponsor bumpers with a pitch + URL/CTA.
- Direct ad-break tee-up/return lines and structured commercial house promos.
- Judge by commercial pitch + URL/code/offer/CTA even when speech-to-text misspells a sponsor name (e.g. "call she" = Kalshi, "Fandle" = FanDuel, "Viore" = Vuori).

CRITICAL RULES:
- Split sponsored/branded editorial segments! If a host says "This segment/clip is brought to you by Brand X [pitch/CTA]", then talks about sports/news/podcast topics (e.g. games, players, stories) without pitching the product, and then ends with "Brought to you by Brand X [pitch/CTA]", output TWO separate ad spans for ONLY the sponsor intro pitch (stopping right after the CTA like "download the app today") and the sponsor outro pitch — NEVER include the opening line or body of the sports/news/topic commentary in between.
- NEVER merge two separate ad breaks across show discussion, sports/news commentary, or host goodbyes.
- Do NOT cut organic brand mentions, normal conversation, banter, or show sign-offs.
- Keep `reason` very short (<= 6 words). Return JSON conforming strictly to the schema using integer segment IDs."""

_SYSTEM_PROMPT = """You are an expert podcast advertisement boundary detector.

You will receive a podcast transcript divided into numbered segments [S0000], [S0001], ...
Each segment includes timestamps and acoustic cues:
- LUFS:<val>(<delta>dB): loudness relative to episode median, shown when |delta| >= 1.5 dB (omitted near median; inserted ads are often louder/compressed).
- pre_sil / post_sil: silence gaps right before/after the segment (common at dynamic ad splice points).
- dE:+/-X.XdB: sudden jump in RMS energy.
- shift:HIGH: strong timbre/speaker/music-bed change.

Your task is to identify the EXACT segment ranges containing commercial advertisements:
1. Dynamically inserted pre-roll, mid-roll, and post-roll commercials.
2. Host-read sponsor reads (product/brand pitch + promo code, URL, or offer/CTA).
3. Include the host's direct "tee-up" segue into an ad break (e.g., "Quick break to tell you about...") AND their direct return transition out of the ad break (e.g., "Thanks to X for sponsoring, now back to...") when those lines are part of the sponsor handoff.
4. House promos that run as structured commercial breaks.

Do NOT mark:
- Organic mentions of brands, products, apps, or companies during normal conversation.
- News, stories, or commentary ABOUT advertisements, sponsorships, or companies.
- Regular show intros, topic transitions, banter, or non-sponsor sign-offs.
- Long stretches of normal episode content. Never merge separate ad breaks across show content.

Return JSON conforming strictly to the schema using integer segment IDs from [S####]."""

_TIE_BREAKER_SYSTEM_PROMPT = """You are reviewing borderline podcast ad candidates flagged by a fast first-pass classifier.

For each candidate ID, inspect the surrounding +/-10 context segments, acoustic cues (LUFS, silence gaps, spectral shifts), and first-pass p_ad probabilities.
Decide whether each candidate is genuinely an advertisement / sponsor read (including any adjacent host "tee-up" segue and return transition) or normal show content / organic brand mention.
If is_ad is true, return the tightest inclusive start_segment_id and end_segment_id for that ad break."""


class HydrogenAdItem(BaseModel):
    start_segment_id: int = Field(description="Inclusive start segment integer ID from [S####].")
    end_segment_id: int = Field(description="Inclusive end segment integer ID from [S####].")
    ad_type: Literal["dynamic_ad", "host_read", "house_promo", "segue"] = Field(
        default="host_read"
    )
    sponsor: str = Field(default="", description="Sponsor or brand name if identifiable.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score in [0, 1].")
    reason: str = Field(default="", description="Short reason for marking this span.")


class HydrogenAdResponse(BaseModel):
    ads: list[HydrogenAdItem] = Field(default_factory=list)


class BorderlineVerdict(BaseModel):
    candidate_id: str = Field(description="Candidate identifier from the prompt, e.g. C0 or N1.")
    is_ad: bool = Field(description="True if this stretch is an ad/sponsor read.")
    start_segment_id: int = Field(description="Refined inclusive start segment ID.")
    end_segment_id: int = Field(description="Refined inclusive end segment ID.")
    ad_type: Literal["dynamic_ad", "host_read", "house_promo", "segue", "not_ad"] = Field(
        default="host_read"
    )
    sponsor: str = Field(default="")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="")


class AdjudicationResponse(BaseModel):
    verdicts: list[BorderlineVerdict] = Field(default_factory=list)


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", t)
    return m.group(1).strip() if m else t


def _supports_temperature(model: str) -> bool:
    """Gemini 3.8+ and Gemini 4 models reject or deprecate legacy `temperature`."""
    m = (model or "").removeprefix("models/").strip().lower()
    return not (m.startswith("gemini-4-") or m in {"gemini-3.8-flash", "gemini-3.7-flash"})


def _effective_thinking_level(model: str, thinking_level: str) -> str:
    m = (model or "").removeprefix("models/").strip().lower()
    tl = (thinking_level or "LOW").strip().upper()
    if tl == "MINIMAL" and (m.startswith("gemini-4-") or m in {"gemini-3.8-flash", "gemini-3.7-flash"}):
        return "LOW"
    if tl == "XHIGH" and m != "gemini-4-hydrogen":
        return "HIGH"
    return tl


def _pricing_for_model(model: str) -> tuple[float, float, float]:
    clean_model = (model or HYDROGEN_MODEL_DEFAULT).removeprefix("models/").strip().lower()
    if clean_model in {"gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"} and date.today() >= date(2027, 1, 1):
        return (1.50, 0.150, 7.50)
    return GEMINI_MODEL_PRICING.get(
        clean_model,
        (HYDROGEN_INPUT_COST_PER_M, HYDROGEN_CACHED_INPUT_COST_PER_M, HYDROGEN_OUTPUT_COST_PER_M),
    )


def _is_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("503", "unavailable", "high demand", "overloaded"))


def _usage_from_response(
    resp: Any,
    *,
    model: str = HYDROGEN_MODEL_DEFAULT,
    service_tier: str = "standard",
) -> tuple[int, int, int, float]:
    usage = getattr(resp, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0, 0.0
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
    cand_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    thought_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
    out_tokens = cand_tokens + thought_tokens
    uncached_in = max(0, prompt_tokens - cached_tokens)

    in_rate, cached_rate, out_rate = _pricing_for_model(model)
    tier_mult = 0.5 if (service_tier or "").strip().lower() in {"flex", "batch"} else 1.0
    cost = (
        (
            uncached_in * in_rate
            + cached_tokens * cached_rate
            + out_tokens * out_rate
        )
        * tier_mult
        / 1_000_000.0
    )
    return prompt_tokens, out_tokens, cached_tokens, cost


def _segments_to_span(
    transcript: Transcript,
    start_id: int,
    end_id: int,
    *,
    confidence: float,
    ad_type: str,
    sponsor: str,
    reason: str,
    tie_broken_by: str | None = None,
) -> AdSpan | None:
    if not transcript.segments:
        return None
    lo_id, hi_id = min(start_id, end_id), max(start_id, end_id)
    matched = [s for s in transcript.segments if lo_id <= s.id <= hi_id]
    if not matched:
        seg_lo = transcript.segment_by_id(lo_id)
        seg_hi = transcript.segment_by_id(hi_id)
        if seg_lo and seg_hi:
            matched = [seg_lo, seg_hi] if seg_lo.id != seg_hi.id else [seg_lo]
        elif seg_lo:
            matched = [seg_lo]
        elif seg_hi:
            matched = [seg_hi]
    if not matched:
        return None
    return AdSpan(
        start=round(matched[0].start, 3),
        end=round(matched[-1].end, 3),
        confidence=max(0.0, min(1.0, float(confidence))),
        ad_type=ad_type or "host_read",
        sponsor=sponsor or "",
        reason=reason or "",
        segment_ids=[s.id for s in matched],
        borderline=False,
        tie_broken_by=tie_broken_by,
    )


def _merge_ad_spans(spans: list[AdSpan], *, gap_seconds: float = 5.0) -> list[AdSpan]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    merged: list[AdSpan] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if cur.start <= prev.end + gap_seconds:
            combined_ids = sorted(set(prev.segment_ids) | set(cur.segment_ids))
            sponsors = [x for x in (prev.sponsor, cur.sponsor) if x]
            reasons = [x for x in (prev.reason, cur.reason) if x]
            merged[-1] = AdSpan(
                start=prev.start,
                end=max(prev.end, cur.end),
                confidence=round(max(prev.confidence, cur.confidence), 4),
                ad_type=prev.ad_type or cur.ad_type,
                sponsor="; ".join(dict.fromkeys(sponsors)),
                reason=" | ".join(dict.fromkeys(reasons)),
                segment_ids=combined_ids,
                borderline=prev.borderline and cur.borderline,
                tie_broken_by=prev.tie_broken_by or cur.tie_broken_by,
            )
        else:
            merged.append(cur)
    return merged


class GeminiHydrogenDetector(Detector):
    """Backend C: Local Apple Silicon STT + FFmpeg acoustic cues + Gemini 4 Hydrogen structured JSON."""

    name = "hydrogen"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = HYDROGEN_MODEL_DEFAULT,
        stt_engine: str = DEFAULT_STT_ENGINE,
        whisper_model: str | None = None,
        thinking_level: str = "LOW",
        service_tier: str = "standard",
        prompt_format: str = "cues",
        backend_label: str | None = None,
        lightweight_cues: bool = False,
        min_confidence: float = 0.60,
        min_span_seconds: float = 8.0,
        max_item_seconds: float = 240.0,
        max_span_seconds: float = 360.0,
        silence_snap_window: float = 2.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.stt_engine = stt_engine
        self.whisper_model = resolve_stt_model(stt_engine, whisper_model)
        eff_tl = _effective_thinking_level(model, thinking_level)
        if eff_tl != (thinking_level or "").strip().upper():
            logger.info("Coerced unsupported thinking_level %s -> %s for %s", thinking_level, eff_tl, model)
        self.thinking_level = eff_tl
        self.service_tier = (service_tier or "standard").strip().lower()
        self._last_service_tier = self.service_tier
        fmt = (prompt_format or "cues").strip().lower()
        if fmt not in {"bare", "cues"}:
            raise ValueError(f"Unknown prompt_format '{prompt_format}'. Choose 'bare' or 'cues'.")
        self.prompt_format = fmt
        if backend_label:
            self.name = backend_label
        self.lightweight_cues = bool(lightweight_cues)
        self.min_confidence = min_confidence
        self.min_span_seconds = min_span_seconds
        self.max_item_seconds = max_item_seconds
        self.max_span_seconds = max_span_seconds
        self.silence_snap_window = silence_snap_window
        self.max_retries = max(1, int(max_retries))

    def _build_client(self):
        from google import genai

        key = (self.api_key or "").strip() or get_gemini_api_key()
        if not key:
            raise RuntimeError(
                "No Gemini API key configured. Set GEMINI_API_KEY in .env or environment."
            )
        return genai.Client(api_key=key)

    def _generate_structured(
        self,
        client,
        *,
        system_instruction: str,
        user_content: str,
        schema: type[BaseModel],
    ) -> tuple[BaseModel, Any]:
        from google.genai import types

        def _make_cfg(tier: str):
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "response_mime_type": "application/json",
                "response_schema": schema,
                "thinking_config": types.ThinkingConfig(thinking_level=self.thinking_level),
            }
            if _supports_temperature(self.model):
                cfg_kwargs["temperature"] = 0.1
            if tier and tier != "standard":
                cfg_kwargs["service_tier"] = tier
            return types.GenerateContentConfig(**cfg_kwargs)

        tiers = [self.service_tier]
        if self.service_tier == "flex":
            tiers.append("standard")

        last_exc: Exception | None = None
        for tier_idx, active_tier in enumerate(tiers):
            self._last_service_tier = active_tier
            cfg = _make_cfg(active_tier)
            tries_for_tier = (
                min(self.max_retries, 2)
                if (self.service_tier == "flex" and active_tier == "flex")
                else self.max_retries
            )
            for attempt in range(1, tries_for_tier + 1):
                try:
                    resp = client.models.generate_content(
                        model=self.model,
                        contents=user_content,
                        config=cfg,
                    )
                    parsed = getattr(resp, "parsed", None)
                    if parsed is not None:
                        if isinstance(parsed, schema):
                            return parsed, resp
                        return schema.model_validate(parsed), resp
                    raw_text = _strip_fences(getattr(resp, "text", "") or "")
                    if not raw_text:
                        raise RuntimeError(f"{self.model} returned empty response")
                    return schema.model_validate_json(raw_text), resp
                except Exception as exc:
                    last_exc = exc
                    if _is_fatal_api_error(exc):
                        raise
                    if attempt < tries_for_tier:
                        base_wait = (3.0, 8.0, 18.0)[min(attempt - 1, 2)]
                        wait = min(30.0, base_wait + random.uniform(0.0, 1.5))
                        logger.warning(
                            "Gemini %s (%s) attempt %d failed (%s); retrying in %.1fs",
                            self.model,
                            active_tier,
                            attempt,
                            exc,
                            wait,
                        )
                        time.sleep(wait)
                    elif tier_idx + 1 < len(tiers) and _is_unavailable_error(exc):
                        logger.warning(
                            "Gemini %s flex tier unavailable (503); falling back to %s tier",
                            self.model,
                            tiers[tier_idx + 1],
                        )
                        break
                    else:
                        raise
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
                lightweight_cues=self.lightweight_cues,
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
        if self.prompt_format == "bare":
            body = format_bare_transcript(transcript)
            sys_prompt = _BARE_SYSTEM_PROMPT
            user_prompt = f"PODCAST TRANSCRIPT:\n\n{body}"
        else:
            body = format_annotated_transcript(transcript)
            sys_prompt = _SYSTEM_PROMPT
            user_prompt = f"ANNOTATED PODCAST TRANSCRIPT:\n\n{body}"

        self._last_service_tier = self.service_tier
        parsed, resp = self._generate_structured(
            client,
            system_instruction=sys_prompt,
            user_content=user_prompt,
            schema=HydrogenAdResponse,
        )
        inference_s = time.monotonic() - t_inf
        assert isinstance(parsed, HydrogenAdResponse)
        used_tier = getattr(self, "_last_service_tier", self.service_tier)

        in_tok, out_tok, cached_tok, est_cost = _usage_from_response(
            resp,
            model=self.model,
            service_tier=used_tier,
        )

        raw_spans: list[AdSpan] = []
        candidates: list[AdSpan] = []
        dropped_oversized: list[AdSpan] = []
        for item in parsed.ads:
            span = _segments_to_span(
                transcript,
                item.start_segment_id,
                item.end_segment_id,
                confidence=item.confidence,
                ad_type=item.ad_type,
                sponsor=item.sponsor,
                reason=item.reason,
            )
            if span is None:
                continue
            if span.duration > self.max_item_seconds:
                logger.warning(
                    "Dropping oversized LLM item %.1f-%.1f (%.0fs > %.0fs)",
                    span.start,
                    span.end,
                    span.duration,
                    self.max_item_seconds,
                )
                dropped_oversized.append(span)
                continue
            if span.confidence < self.min_confidence:
                span.borderline = True
                candidates.append(span)
                continue
            raw_spans.append(span)

        # Merge adjacent spans (e.g. back-to-back sponsors in one commercial pod) BEFORE min_span filtering.
        merged_all = _merge_ad_spans(raw_spans, gap_seconds=5.0)
        merged: list[AdSpan] = []
        for sp in merged_all:
            if sp.duration > self.max_span_seconds:
                logger.warning(
                    "Dropping oversized merged LLM span %.1f-%.1f (%.0fs > %.0fs)",
                    sp.start,
                    sp.end,
                    sp.duration,
                    self.max_span_seconds,
                )
                dropped_oversized.append(sp)
                continue
            if sp.duration < self.min_span_seconds:
                sp.borderline = True
                candidates.append(sp)
            else:
                merged.append(sp)
        first_seg_id = transcript.segments[0].id if transcript.segments else None
        last_seg_id = transcript.segments[-1].id if transcript.segments else None
        snapped = snap_spans_to_silence(
            merged,
            transcript.silence_gaps,
            path,
            transcript.duration,
            window=self.silence_snap_window,
            first_seg_id=first_seg_id,
            last_seg_id=last_seg_id,
        )

        report = DetectionReport(
            backend=self.name,
            spans=snapped,
            runtime_seconds=time.monotonic() - t_total,
            transcribe_seconds=transcript.transcribe_seconds,
            cues_seconds=transcript.cues_seconds,
            inference_seconds=inference_s,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            estimated_cost_usd=est_cost,
            model=self.model,
            candidates=candidates,
            metadata={
                "thinking_level": self.thinking_level,
                "service_tier": used_tier,
                "prompt_format": self.prompt_format,
                "dropped_oversized": [s.to_dict() for s in dropped_oversized],
            },
        )
        ctx.shared_reports[self.name] = report
        return report

    def adjudicate_borderline(
        self,
        mp3_path: Path | str,
        transcript: Transcript,
        base_report: DetectionReport,
        *,
        context_window: int = 10,
    ) -> DetectionReport:
        """Use Gemini 4 Hydrogen strictly as a tie-breaker on borderline spans/candidates."""
        t0 = time.monotonic()
        path = Path(mp3_path)

        confident_spans = [s for s in base_report.spans if not s.borderline]
        borderline_cuts = [s for s in base_report.spans if s.borderline]
        near_misses = list(base_report.candidates)

        review_items: list[tuple[str, str, AdSpan]] = []
        for idx, sp in enumerate(borderline_cuts):
            review_items.append((f"C{idx}", "borderline_cut", sp))
        for idx, sp in enumerate(near_misses):
            review_items.append((f"N{idx}", "near_miss_candidate", sp))

        if not review_items:
            return DetectionReport(
                backend="decisions+hydrogen",
                spans=list(base_report.spans),
                runtime_seconds=base_report.runtime_seconds,
                transcribe_seconds=base_report.transcribe_seconds,
                cues_seconds=base_report.cues_seconds,
                inference_seconds=base_report.inference_seconds,
                input_tokens=base_report.input_tokens,
                output_tokens=base_report.output_tokens,
                cached_tokens=base_report.cached_tokens,
                estimated_cost_usd=base_report.estimated_cost_usd,
                model=f"{base_report.model} + {self.model} (tie-breaker skipped: 0 borderline)",
                raw_segment_scores=dict(base_report.raw_segment_scores),
                candidates=[],
                metadata={
                    "tie_breaker_calls": 0,
                    "borderline_reviewed": 0,
                    "base_backend": base_report.backend,
                },
            )

        id_to_idx = {seg.id: idx for idx, seg in enumerate(transcript.segments)}
        blocks: list[str] = []
        for cid, kind, sp in review_items:
            if sp.segment_ids:
                idxs = [id_to_idx[sid] for sid in sp.segment_ids if sid in id_to_idx]
            else:
                idxs = [
                    i
                    for i, s in enumerate(transcript.segments)
                    if s.end > sp.start and s.start < sp.end
                ]
            if not idxs:
                continue
            lo_idx = min(idxs)
            hi_idx = max(idxs)
            win_lo = max(0, lo_idx - context_window)
            win_hi = min(len(transcript.segments), hi_idx + context_window + 1)
            seg_range = f"S{transcript.segments[lo_idx].id:04d}-S{transcript.segments[hi_idx].id:04d}"
            snippet = format_annotated_transcript(
                transcript,
                seg_slice=(win_lo, win_hi),
                include_legend=False,
                segment_scores=base_report.raw_segment_scores or None,
            )
            blocks.append(
                f"### CANDIDATE {cid} ({kind}, flagged={seg_range}, p={sp.confidence:.2f}, dur={sp.duration:.1f}s)\n"
                f"{snippet}"
            )

        if not blocks:
            return DetectionReport(
                backend="decisions+hydrogen",
                spans=list(confident_spans),
                runtime_seconds=base_report.runtime_seconds,
                transcribe_seconds=base_report.transcribe_seconds,
                cues_seconds=base_report.cues_seconds,
                inference_seconds=base_report.inference_seconds,
                input_tokens=base_report.input_tokens,
                output_tokens=base_report.output_tokens,
                cached_tokens=base_report.cached_tokens,
                estimated_cost_usd=base_report.estimated_cost_usd,
                model=f"{base_report.model} + {self.model}",
                raw_segment_scores=dict(base_report.raw_segment_scores),
                metadata={"tie_breaker_calls": 0, "borderline_reviewed": 0},
            )

        client = self._build_client()
        prompt = (
            "Review ONLY the following borderline candidate windows and return one verdict "
            "per candidate_id:\n\n" + "\n\n".join(blocks)
        )
        self._last_service_tier = self.service_tier
        parsed, resp = self._generate_structured(
            client,
            system_instruction=_TIE_BREAKER_SYSTEM_PROMPT,
            user_content=prompt,
            schema=AdjudicationResponse,
        )
        assert isinstance(parsed, AdjudicationResponse)
        tb_inf_s = time.monotonic() - t0
        used_tier = getattr(self, "_last_service_tier", self.service_tier)
        tb_in, tb_out, tb_cached, tb_cost = _usage_from_response(
            resp,
            model=self.model,
            service_tier=used_tier,
        )

        verdict_map = {v.candidate_id: v for v in parsed.verdicts}
        final_spans: list[AdSpan] = list(confident_spans)
        rejected: list[AdSpan] = []

        for cid, kind, orig in review_items:
            v = verdict_map.get(cid)
            if v is None:
                # Fallback if model omitted a candidate ID: keep only strong borderline cuts.
                if kind == "borderline_cut" and orig.confidence >= 0.65:
                    final_spans.append(orig)
                continue
            if not v.is_ad or v.ad_type == "not_ad" or v.confidence < 0.55:
                rejected.append(
                    AdSpan(
                        start=orig.start,
                        end=orig.end,
                        confidence=v.confidence,
                        ad_type="not_ad",
                        sponsor=v.sponsor,
                        reason=f"rejected by {self.model}: {v.reason}",
                        segment_ids=list(orig.segment_ids),
                        borderline=False,
                        tie_broken_by=self.model,
                    )
                )
                continue
            refined = _segments_to_span(
                transcript,
                v.start_segment_id,
                v.end_segment_id,
                confidence=v.confidence,
                ad_type=v.ad_type,
                sponsor=v.sponsor,
                reason=v.reason or orig.reason,
                tie_broken_by=self.model,
            )
            if refined is not None and self.min_span_seconds <= refined.duration <= self.max_span_seconds:
                final_spans.append(refined)

        merged = _merge_ad_spans(final_spans, gap_seconds=3.0)
        snapped = snap_spans_to_silence(
            merged,
            transcript.silence_gaps,
            path,
            transcript.duration,
            window=self.silence_snap_window,
        )

        return DetectionReport(
            backend="decisions+hydrogen",
            spans=snapped,
            runtime_seconds=base_report.runtime_seconds + tb_inf_s,
            transcribe_seconds=base_report.transcribe_seconds,
            cues_seconds=base_report.cues_seconds,
            inference_seconds=base_report.inference_seconds + tb_inf_s,
            input_tokens=base_report.input_tokens + tb_in,
            output_tokens=base_report.output_tokens + tb_out,
            cached_tokens=base_report.cached_tokens + tb_cached,
            estimated_cost_usd=base_report.estimated_cost_usd + tb_cost,
            model=f"{base_report.model} + {self.model}",
            raw_segment_scores=dict(base_report.raw_segment_scores),
            candidates=rejected,
            metadata={
                "tie_breaker_calls": 1,
                "borderline_reviewed": len(review_items),
                "tie_breaker_extra_cost_usd": round(tb_cost, 6),
                "tie_breaker_extra_seconds": round(tb_inf_s, 3),
                "base_backend": base_report.backend,
            },
        )


class GeminiHybridDetector(Detector):
    """Backend B+C: Gemini Decisions primary pass + Gemini 4 Hydrogen tie-breaker on borderline spans."""

    name = "decisions+hydrogen"

    def __init__(
        self,
        *,
        decisions: GeminiDecisionsDetector | None = None,
        hydrogen: GeminiHydrogenDetector | None = None,
        api_key: str | None = None,
        stt_engine: str = DEFAULT_STT_ENGINE,
        whisper_model: str | None = None,
        thinking_level: str = "LOW",
        service_tier: str = "standard",
        prompt_format: str = "cues",
    ) -> None:
        resolved = resolve_stt_model(stt_engine, whisper_model)
        self.decisions = decisions or GeminiDecisionsDetector(
            api_key=api_key,
            stt_engine=stt_engine,
            whisper_model=resolved,
        )
        self.hydrogen = hydrogen or GeminiHydrogenDetector(
            api_key=api_key,
            stt_engine=stt_engine,
            whisper_model=resolved,
            thinking_level=thinking_level,
            service_tier=service_tier,
            prompt_format=prompt_format,
        )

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
        ctx = context or DetectionContext(
            stt_engine=self.decisions.stt_engine,
            whisper_model=self.decisions.whisper_model,
        )

        base_report = ctx.shared_reports.get(self.decisions.name)
        if base_report is None:
            base_report = self.decisions.detect_with_report(path, context=ctx)
        assert ctx.transcript is not None

        report = self.hydrogen.adjudicate_borderline(
            path,
            ctx.transcript,
            base_report,
        )
        ctx.shared_reports[self.name] = report
        return report


_SELF_PROMO_HOSTS = {
    "youtube.com",
    "youtu.be",
    "rumble.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "patreon.com",
    "substack.com",
    "bongino.com",
    "twitch.tv",
    "spotify.com",
    "podcasts.apple.com",
    "feedlink.io",
}

_STRONG_AD_CUE_RE = re.compile(
    r"(?i)("
    r"\b(?:promo|offer|discount)\s+code\b|"
    r"\b(?:use|enter)\s+(?:the\s+)?(?:promo\s+|offer\s+|discount\s+)?code\s+[a-z0-9]{2,}|"
    r"\b(?:sponsored\s+by|paid\s+partnership|for\s+this\s+sponsorship|today'?s\s+sponsor|thanks\s+to\s+our\s+sponsor|word\s+from\s+our\s+sponsor)\b|"
    r"\bsupport\s+for\s+(?:the\s+|this\s+)?(?:show|podcast|episode|[a-z]+)\s+comes\s+from\b|"
    r"\b(?:1-?800[- ]?gambl\w*|gambling\s+problem|gambling\s+helpline|must\s+be\s+21\s*(?:\+|plus)|21\s*\+\s*(?:in|only))\b"
    r")"
)

_BROUGHT_TO_YOU_RE = re.compile(
    r"(?i)\b(?:brought\s+to\s+you|presented)\s+by\b(?!(?:\s+the)?\s+[\w\s]{0,30}\bpodcast\s+network\b)"
)

_SLASH_URL_RE = re.compile(
    r"(?i)\b([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|io|ai|co|org|net))\s*(?:slash|/)\s*([a-z0-9_-]{2,})\b"
)

_COMMERCIAL_URL_CTA_RE = re.compile(
    r"(?i)\b(?:visit|go\s+to|head\s+to|download)\s+([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|io|ai|co))\b.*\b(?:code|discount|offer|% off|percent\s+off|free\s+trial|off\s+your|save\s+\$)\b"
)

_ESCALATION_SYSTEM_PROMPT = """You are reviewing flagged excerpts of a podcast transcript that a faster first-pass ad detector may have missed or truncated.

Each excerpt uses `<id>: <text>` lines with `[gap X.Xs]` markers.
Return the EXACT inclusive `start_segment_id` and `end_segment_id` (using ONLY segment IDs present in the excerpts) for every genuine commercial advertisement, host-read sponsor pitch, standalone gambling/pharma/legal disclaimer (e.g. "Must be 21+ ... 1-800-GAMBLER"), or short sponsor bumper with a pitch + URL/code/CTA.

CRITICAL RULES:
- Emit ONE item per individual sponsor/commercial (adjacent sponsors merge automatically).
- Judge by commercial pitch + CTA/URL/code/disclaimer even if speech-to-text misspelled a brand name (e.g. "call she" = Kalshi, "Fandle" = FanDuel, "Viore" = Vuori).
- Do NOT mark organic brand/company mentions, sports/news commentary, or social media follow plugs (YouTube/Rumble/X/Instagram).
- If none of the excerpts contain an advertisement, return {"ads": []}. Keep `reason` <= 6 words."""


def _segment_has_uncut_ad_cue(text: str) -> bool:
    if not text:
        return False
    if _STRONG_AD_CUE_RE.search(text) or _BROUGHT_TO_YOU_RE.search(text):
        return True
    for m in _SLASH_URL_RE.finditer(text):
        host = m.group(1).lower()
        if not any(host == sp or host.endswith("." + sp) for sp in _SELF_PROMO_HOSTS):
            return True
    for m in _COMMERCIAL_URL_CTA_RE.finditer(text):
        host = m.group(1).lower()
        if not any(host == sp or host.endswith("." + sp) for sp in _SELF_PROMO_HOSTS):
            return True
    return False


def _is_segment_covered(seg: Segment, spans: list[AdSpan]) -> bool:
    mid = 0.5 * (seg.start + seg.end)
    for sp in spans:
        if sp.start <= mid <= sp.end:
            return True
        ov = min(seg.end, sp.end) - max(seg.start, sp.start)
        if ov > 0 and ov >= 0.4 * max(0.1, seg.duration):
            return True
    return False


def find_suspicious_uncut_windows(
    transcript: Transcript,
    covered_spans: list[AdSpan],
    dropped_oversized: list[AdSpan | dict[str, Any]] | tuple[AdSpan | dict[str, Any], ...] = (),
    *,
    context_segments: int = 15,
    max_windows: int = 4,
    max_total_segments: int = 140,
) -> list[tuple[int, int]]:
    """Find compact uncut segment windows containing leftover ad CTAs or dropped oversized spans."""
    segs = transcript.segments
    n = len(segs)
    if n == 0:
        return []

    raw_windows: list[tuple[int, int]] = []
    for idx, seg in enumerate(segs):
        if _is_segment_covered(seg, covered_spans):
            continue
        if _segment_has_uncut_ad_cue(seg.text):
            raw_windows.append((max(0, idx - context_segments), min(n, idx + context_segments + 1)))

    for item in dropped_oversized:
        s_val = float(item["start"] if isinstance(item, dict) else item.start)
        e_val = float(item["end"] if isinstance(item, dict) else item.end)
        idxs = [i for i, seg in enumerate(segs) if seg.end > s_val and seg.start < e_val]
        if idxs:
            raw_windows.append((max(0, idxs[0] - 5), min(n, idxs[-1] + 6)))

    if not raw_windows:
        return []

    raw_windows.sort()
    merged: list[tuple[int, int]] = [raw_windows[0]]
    for lo, hi in raw_windows[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 5:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))

    selected: list[tuple[int, int]] = []
    total_segs = 0
    for lo, hi in merged:
        if len(selected) >= max_windows:
            break
        win_len = hi - lo
        if total_segs + win_len > max_total_segments:
            if not selected:
                center = (lo + hi) // 2
                half = max_total_segments // 2
                c_lo = max(0, center - half)
                c_hi = min(n, c_lo + max_total_segments)
                selected.append((c_lo, c_hi))
                break
            remaining = max_total_segments - total_segs
            if remaining >= 12:
                selected.append((lo, lo + remaining))
            break
        selected.append((lo, hi))
        total_segs += win_len

    return selected


def escalate_suspicious_windows(
    audio_path: Path | str,
    transcript: Transcript,
    base_report: DetectionReport,
    *,
    api_key: str | None = None,
    escalation_model: str = HYDROGEN_MODEL_DEFAULT,
    service_tier: str = "flex",
    min_confidence: float = 0.70,
    min_span_seconds: float = 8.0,
    max_item_seconds: float = 240.0,
    max_span_seconds: float = 360.0,
    silence_snap_window: float = 2.0,
    detector_factory: Any = None,
) -> DetectionReport:
    """Escalate ONLY flagged uncut windows / dropped oversized spans to a stronger model."""
    raw_dropped = list((base_report.metadata or {}).get("dropped_oversized") or [])
    windows = find_suspicious_uncut_windows(
        transcript,
        base_report.spans,
        dropped_oversized=raw_dropped,
    )
    if not windows:
        return base_report

    blocks: list[str] = []
    allowed_seg_ids: set[int] = set()
    for w_idx, (lo, hi) in enumerate(windows):
        excerpt = format_bare_transcript(transcript, seg_slice=(lo, hi))
        if not excerpt.strip():
            continue
        blocks.append(f"### WINDOW W{w_idx}\n{excerpt}")
        for seg in transcript.segments[lo:hi]:
            allowed_seg_ids.add(seg.id)

    if not blocks:
        return base_report

    prompt = "FLAGGED TRANSCRIPT EXCERPTS:\n\n" + "\n\n".join(blocks)
    esc_det = (
        detector_factory(
            api_key=api_key,
            model=escalation_model,
            thinking_level="LOW",
            service_tier=service_tier,
            prompt_format="bare",
            lightweight_cues=True,
            min_confidence=min_confidence,
            min_span_seconds=min_span_seconds,
            max_item_seconds=max_item_seconds,
            max_span_seconds=max_span_seconds,
            silence_snap_window=silence_snap_window,
        )
        if detector_factory is not None
        else GeminiHydrogenDetector(
            api_key=api_key,
            model=escalation_model,
            thinking_level="LOW",
            service_tier=service_tier,
            prompt_format="bare",
            lightweight_cues=True,
            min_confidence=min_confidence,
            min_span_seconds=min_span_seconds,
            max_item_seconds=max_item_seconds,
            max_span_seconds=max_span_seconds,
            silence_snap_window=silence_snap_window,
        )
    )

    t0 = time.monotonic()
    try:
        client = esc_det._build_client()
        esc_det._last_service_tier = esc_det.service_tier
        parsed, resp = esc_det._generate_structured(
            client,
            system_instruction=_ESCALATION_SYSTEM_PROMPT,
            user_content=prompt,
            schema=HydrogenAdResponse,
        )
    except Exception as exc:
        logger.warning(
            "Targeted escalation (%s) failed (%s); keeping first-pass spans",
            escalation_model,
            exc,
        )
        return base_report

    esc_s = time.monotonic() - t0
    assert isinstance(parsed, HydrogenAdResponse)
    used_esc_tier = getattr(esc_det, "_last_service_tier", esc_det.service_tier)
    esc_in, esc_out, esc_cached, esc_cost = _usage_from_response(
        resp,
        model=escalation_model,
        service_tier=used_esc_tier,
    )

    added_spans: list[AdSpan] = []
    for item in parsed.ads:
        lo_id, hi_id = min(item.start_segment_id, item.end_segment_id), max(item.start_segment_id, item.end_segment_id)
        if not (lo_id in allowed_seg_ids and hi_id in allowed_seg_ids):
            continue
        sp = _segments_to_span(
            transcript,
            lo_id,
            hi_id,
            confidence=item.confidence,
            ad_type=item.ad_type,
            sponsor=item.sponsor,
            reason=item.reason,
            tie_broken_by=escalation_model,
        )
        if sp is None or sp.confidence < min_confidence or sp.duration > max_item_seconds:
            continue
        added_spans.append(sp)

    merged_raw = _merge_ad_spans(list(base_report.spans) + added_spans, gap_seconds=5.0)
    kept: list[AdSpan] = [
        sp for sp in merged_raw if min_span_seconds <= sp.duration <= max_span_seconds
    ]
    first_seg_id = transcript.segments[0].id if transcript.segments else None
    last_seg_id = transcript.segments[-1].id if transcript.segments else None
    snapped = snap_spans_to_silence(
        kept,
        transcript.silence_gaps,
        audio_path,
        transcript.duration,
        window=silence_snap_window,
        first_seg_id=first_seg_id,
        last_seg_id=last_seg_id,
    )

    meta = dict(base_report.metadata or {})
    meta["escalation_model"] = escalation_model
    meta["escalation_windows"] = len(windows)
    meta["escalation_added"] = len(added_spans)
    meta["escalation_cost_usd"] = round(esc_cost, 6)
    meta["escalation_service_tier"] = used_esc_tier

    return DetectionReport(
        backend=f"{base_report.backend}+{escalation_model}" if added_spans else base_report.backend,
        spans=snapped,
        runtime_seconds=base_report.runtime_seconds + esc_s,
        transcribe_seconds=base_report.transcribe_seconds,
        cues_seconds=base_report.cues_seconds,
        inference_seconds=base_report.inference_seconds + esc_s,
        input_tokens=base_report.input_tokens + esc_in,
        output_tokens=base_report.output_tokens + esc_out,
        cached_tokens=base_report.cached_tokens + esc_cached,
        estimated_cost_usd=base_report.estimated_cost_usd + esc_cost,
        model=base_report.model,
        raw_segment_scores=dict(base_report.raw_segment_scores),
        candidates=list(base_report.candidates),
        metadata=meta,
    )
