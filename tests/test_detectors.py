from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from podaddeduct.detectors import (
    AdSpan,
    DetectionContext,
    DetectionReport,
    GeminiDecisionsDetector,
    GeminiHybridDetector,
    GeminiHydrogenDetector,
    PodcastAdTaggerDetector,
    Segment,
    Transcript,
)
from podaddeduct.detectors.gemini_decisions import (
    MAX_API_INPUT_TOKENS,
    MAX_API_QUESTIONS,
    SAFE_TOTAL_INPUT_TOKENS,
    _build_windows,
    _estimate_tokens,
    _pack_question_batches,
    _question_for_segment,
    group_segment_probabilities,
)
from podaddeduct.detectors.gemini_hydrogen import AdjudicationResponse, BorderlineVerdict, HydrogenAdItem, HydrogenAdResponse
from podaddeduct.intervals import Interval


def _sample_transcript(n: int = 12) -> Transcript:
    segs = [
        Segment(
            id=i,
            start=float(i * 5),
            end=float(i * 5 + 4.8),
            text=f"Segment number {i} content.",
            lufs=-18.0,
            lufs_delta=0.0,
        )
        for i in range(n)
    ]
    segs[3].text = "Quick break for our sponsor Acme Sleep."
    segs[4].text = "Go to acme.com slash bedtime for twenty percent off."
    segs[5].text = "Use code SLEEP at checkout today."
    segs[3].lufs_delta = 3.5
    segs[4].lufs_delta = 4.0
    segs[5].lufs_delta = 3.8
    return Transcript(
        audio_path="ep.mp3",
        duration=float(n * 5),
        language="en",
        model="mlx-community/whisper-large-v3-turbo",
        segments=segs,
        silence_gaps=[Interval(14.7, 15.1), Interval(29.8, 30.3)],
        episode_median_lufs=-18.0,
        transcribe_seconds=1.2,
        cues_seconds=0.3,
    )


def test_backend_a_adtagger_parses_json(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    fake_bin = tmp_path / "adstrip"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    sample_json = {
        "duration": 1800.0,
        "segments": 300,
        "spans": [
            {"start": 10.0, "end": 55.0, "type": "sponsor_ad", "p": 0.96},
            {"start": 120.0, "end": 140.0, "type": "boilerplate", "p": 0.88},
        ],
        "candidates": [
            {"start": 600.0, "end": 625.0, "p": 0.42},
        ],
    }

    def fake_run(cmd, capture_output, text, env, timeout, check):
        assert "--find-only" in cmd
        json_idx = cmd.index("--json") + 1
        Path(cmd[json_idx]).write_text(json.dumps(sample_json), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    det = PodcastAdTaggerDetector(adstrip_bin=fake_bin, strip="sponsor")
    with patch("podaddeduct.detectors.adtagger.subprocess.run", side_effect=fake_run):
        rep = det.detect_with_report(audio)

    assert rep.backend == "adtagger"
    assert rep.estimated_cost_usd == 0.0
    assert len(rep.spans) == 1
    assert rep.spans[0].start == 10.0
    assert rep.spans[0].end == 55.0
    assert rep.spans[0].confidence == 0.96
    assert len(rep.candidates) == 1
    assert len(rep.metadata["kept_spans"]) == 1


def test_group_segment_probabilities_hysteresis_blip_and_gaps():
    tx = _sample_transcript(14)
    scores = {i: 0.05 for i in range(14)}
    # Single isolated blip at seg 1 -> must be dropped
    scores[1] = 0.91
    # Core ad at 4, 6 with 1-seg dip at 5, plus borderline tee-up at 3 -> bridged & expanded
    scores[3] = 0.48
    scores[4] = 0.92
    scores[5] = 0.40
    scores[6] = 0.89
    # Near-miss candidate at 10, 11
    scores[10] = 0.45
    scores[11] = 0.50

    spans, candidates = group_segment_probabilities(tx.segments, scores)
    assert len(spans) == 1
    assert spans[0].segment_ids == [3, 4, 5, 6]
    assert spans[0].borderline is True  # mean includes 0.48 and 0.40 -> < 0.80
    assert len(candidates) == 1
    assert candidates[0].segment_ids == [10, 11]


def test_backend_b_decisions_sdk_contract_and_batching(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    tx = _sample_transcript(10)
    ctx = DetectionContext(transcript=tx)

    captured_calls: list[dict] = []

    class FakeDecisionsAPI:
        def create(self, *, model, input, questions):
            captured_calls.append({"model": model, "input": input, "questions": questions})
            answers = {}
            for qid in questions:
                seg_num = int(qid.split("_")[1])
                p = 0.95 if seg_num in (3, 4, 5) else 0.04
                answers[qid] = SimpleNamespace(type="noul", noul=p, confidence=max(p, 1 - p))
            usage = SimpleNamespace(
                total_input_tokens=1500,
                total_output_tokens=0,
                total_cached_tokens=0,
            )
            return SimpleNamespace(answers=answers, usage=usage)

    fake_client = SimpleNamespace(decisions=FakeDecisionsAPI())
    # Force batching with max_questions_per_request=4 over 10 segments -> 3 calls
    det = GeminiDecisionsDetector(api_key="AIza-test", max_questions_per_request=4)
    with patch.object(det, "_build_client", return_value=fake_client):
        rep = det.detect_with_report(audio, context=ctx)

    assert len(captured_calls) == 3
    assert captured_calls[0]["model"] == "gemini-decision-1"
    first_q = next(iter(captured_calls[0]["questions"].values()))
    assert first_q["type"] == "noul"
    assert "true_description" in first_q["criteria"]
    assert "false_description" in first_q["criteria"]
    assert "[S0003" in captured_calls[0]["input"]
    assert "LUFS:-18.0" in captured_calls[0]["input"]

    assert rep.input_tokens == 4500
    assert rep.output_tokens == 0
    assert abs(rep.estimated_cost_usd - 0.00045) < 1e-8
    assert len(rep.spans) == 1
    assert rep.spans[0].segment_ids == [3, 4, 5]
    assert rep.spans[0].borderline is False
    # Boundary snapped cleanly to silence gaps around 14.9 and 30.05
    assert 14.5 <= rep.spans[0].start <= 15.2
    assert 29.7 <= rep.spans[0].end <= 30.5


def test_backend_c_hydrogen_structured_schema_and_cost(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    tx = _sample_transcript(10)
    ctx = DetectionContext(transcript=tx)

    json_text = json.dumps(
        {
            "ads": [
                {
                    "start_segment_id": 3,
                    "end_segment_id": 5,
                    "ad_type": "host_read",
                    "sponsor": "Acme Sleep",
                    "confidence": 0.93,
                    "reason": "Host-read sponsor pitch with promo code SLEEP.",
                }
            ]
        }
    )
    fake_resp = SimpleNamespace(
        parsed=None,
        text=f"```json\n{json_text}\n```",
        usage_metadata=SimpleNamespace(
            prompt_token_count=2000,
            cached_content_token_count=500,
            candidates_token_count=100,
            thoughts_token_count=50,
        ),
    )

    seen_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_calls.append({"model": model, "contents": contents, "config": config})
            return fake_resp

    fake_client = SimpleNamespace(models=FakeModels())

    det = GeminiHydrogenDetector(api_key="AIza-test", thinking_level="LOW")
    with patch.object(det, "_build_client", return_value=fake_client):
        rep = det.detect_with_report(audio, context=ctx)

    assert len(seen_calls) == 1
    assert seen_calls[0]["model"] == "gemini-4-hydrogen"
    assert seen_calls[0]["config"].response_mime_type == "application/json"
    assert str(seen_calls[0]["config"].thinking_config.thinking_level).endswith("LOW")

    assert rep.backend == "hydrogen"
    assert len(rep.spans) == 1
    assert rep.spans[0].sponsor == "Acme Sleep"
    assert rep.spans[0].ad_type == "host_read"
    assert rep.input_tokens == 2000
    assert rep.output_tokens == 150
    expected_cost = (1500 * 1.50 + 500 * 0.075 + 150 * 7.50) / 1_000_000.0
    assert abs(rep.estimated_cost_usd - expected_cost) < 1e-8


def test_hybrid_tie_breaker_skips_when_no_borderline_and_adjudicates_when_needed(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    tx = _sample_transcript(12)
    ctx = DetectionContext(transcript=tx)

    # Case 1: no borderline spans or candidates -> zero extra Hydrogen calls.
    clean_base = DetectionReport(
        backend="decisions",
        spans=[AdSpan(start=15.0, end=30.0, confidence=0.95, segment_ids=[3, 4, 5], borderline=False)],
        runtime_seconds=2.0,
        inference_seconds=0.5,
        input_tokens=1000,
        estimated_cost_usd=0.0001,
        model="gemini-decision-1",
    )
    ctx.shared_reports["decisions"] = clean_base

    hybrid = GeminiHybridDetector(api_key="AIza-test")
    with patch.object(hybrid.hydrogen, "_generate_structured", side_effect=AssertionError("must not call")):
        rep_clean = hybrid.detect_with_report(audio, context=ctx)
    assert rep_clean.metadata["tie_breaker_calls"] == 0
    assert len(rep_clean.spans) == 1

    # Case 2: 1 borderline cut (rejected) + 1 near-miss candidate (promoted)
    borderline_base = DetectionReport(
        backend="decisions",
        spans=[
            AdSpan(start=5.0, end=20.0, confidence=0.68, segment_ids=[1, 2, 3], borderline=True),
        ],
        candidates=[
            AdSpan(start=30.0, end=45.0, confidence=0.52, segment_ids=[6, 7, 8], borderline=True),
        ],
        raw_segment_scores={i: 0.5 for i in range(12)},
        runtime_seconds=2.0,
        inference_seconds=0.5,
        input_tokens=1000,
        estimated_cost_usd=0.0001,
        model="gemini-decision-1",
    )
    ctx.shared_reports["decisions"] = borderline_base

    adjudication = AdjudicationResponse(
        verdicts=[
            BorderlineVerdict(
                candidate_id="C0",
                is_ad=False,
                start_segment_id=1,
                end_segment_id=3,
                ad_type="not_ad",
                confidence=0.92,
                reason="Organic product discussion",
            ),
            BorderlineVerdict(
                candidate_id="N0",
                is_ad=True,
                start_segment_id=6,
                end_segment_id=8,
                ad_type="host_read",
                sponsor="BetterBed",
                confidence=0.89,
                reason="Host-read sponsor pitch",
            ),
        ]
    )
    fake_resp = SimpleNamespace(
        parsed=adjudication,
        usage_metadata=SimpleNamespace(
            prompt_token_count=400,
            cached_content_token_count=0,
            candidates_token_count=60,
            thoughts_token_count=0,
        ),
    )

    with (
        patch.object(hybrid.hydrogen, "_build_client", return_value=SimpleNamespace()),
        patch.object(hybrid.hydrogen, "_generate_structured", return_value=(adjudication, fake_resp)),
    ):
        rep_tb = hybrid.detect_with_report(audio, context=ctx)

    assert rep_tb.metadata["tie_breaker_calls"] == 1
    assert len(rep_tb.spans) == 1
    assert rep_tb.spans[0].sponsor == "BetterBed"
    assert rep_tb.spans[0].tie_broken_by == "gemini-4-hydrogen"
    assert len(rep_tb.candidates) == 1
    assert rep_tb.candidates[0].ad_type == "not_ad"


def test_decisions_large_episode_windows_and_batches_safely_under_limit():
    # Simulate a very long 3,500-segment podcast with dense acoustic cues.
    segs = [
        Segment(
            id=i,
            start=float(i * 3),
            end=float(i * 3 + 2.8),
            text=f"This is a typical podcast discussion sentence number {i} with about fifteen spoken words total.",
            lufs=-18.5 if i % 4 else -14.0,
            lufs_delta=0.1 if i % 4 else 4.5,
            pre_silence_s=0.0 if i % 5 else 0.7,
        )
        for i in range(3500)
    ]
    tx = Transcript(
        audio_path="long.mp3",
        duration=10500.0,
        language="en",
        model="test",
        segments=segs,
        episode_median_lufs=-18.5,
    )
    windows = _build_windows(tx)
    assert len(windows) >= 2
    covered = set()
    from podaddeduct.audio_cues import format_annotated_transcript
    from podaddeduct.detectors.gemini_decisions import _SHARED_RUBRIC

    for lo, hi in windows:
        covered.update(range(lo, hi))
        shared_input = f"{_SHARED_RUBRIC}\nTRANSCRIPT:\n{format_annotated_transcript(tx, seg_slice=(lo, hi))}"
        in_est = _estimate_tokens(shared_input)
        batches = _pack_question_batches(
            tx.segments[lo:hi],
            shared_input_tokens_est=in_est,
            max_questions=800,
        )
        for batch in batches:
            assert len(batch) <= MAX_API_QUESTIONS
            q_json = json.dumps({f"seg_{s.id:04d}": _question_for_segment(s) for s in batch})
            total_est = in_est + _estimate_tokens(q_json)
            assert total_est <= SAFE_TOTAL_INPUT_TOKENS + 2000
            assert total_est < MAX_API_INPUT_TOKENS
    assert covered == set(range(3500))


def test_decisions_dynamic_batch_split_on_token_limit_400(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    tx = _sample_transcript(8)
    ctx = DetectionContext(transcript=tx)
    seen_sizes: list[int] = []

    class FakeSplittingAPI:
        def create(self, *, model, input, questions):
            seen_sizes.append(len(questions))
            if len(questions) > 4:
                raise RuntimeError(
                    "Error code: 400 - {'error': {'message': 'The input token count exceeds the maximum number of tokens allowed (262144); input token count: 270000.'}}"
                )
            answers = {}
            for qid in questions:
                seg_num = int(qid.split("_")[1])
                p = 0.94 if seg_num in (3, 4, 5) else 0.05
                answers[qid] = SimpleNamespace(type="noul", noul=p, confidence=0.95)
            return SimpleNamespace(
                answers=answers,
                usage=SimpleNamespace(total_input_tokens=1000, total_output_tokens=0, total_cached_tokens=0),
            )

    det = GeminiDecisionsDetector(api_key="AIza-test", max_questions_per_request=8)
    with patch.object(det, "_build_client", return_value=SimpleNamespace(decisions=FakeSplittingAPI())):
        rep = det.detect_with_report(audio, context=ctx)

    assert seen_sizes == [8, 4, 4]
    assert len(rep.spans) == 1
    assert rep.spans[0].segment_ids == [3, 4, 5]


def test_bare_prompt_flex_tier_flash_lite_pricing_and_dynamic_registry(tmp_path: Path):
    from podaddeduct.detectors import canonical_backend_name, create_detector

    assert canonical_backend_name("llm:gemini-3.5-flash-lite:minimal") == "llm:gemini-3.5-flash-lite:minimal"
    det = create_detector(
        "llm:gemini-3.1-flash-lite:minimal",
        api_key="AIza-test",
        service_tier="flex",
        prompt_format="bare",
    )
    assert det.name == "gemini-3.1-flash-lite(minimal)"
    assert det.model == "gemini-3.1-flash-lite"
    assert det.thinking_level == "MINIMAL"
    assert det.service_tier == "flex"
    assert det.prompt_format == "bare"

    # Hydrogen/3.8 coerce MINIMAL -> LOW cleanly so API never rejects with 400.
    det_h = create_detector("llm:gemini-4-hydrogen:minimal", api_key="AIza-test")
    assert det_h.thinking_level == "LOW"

    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"mp3")
    tx = _sample_transcript(10)
    tx.segments[3].start = 17.5  # > 1.5s gap after seg 2 (end=14.8) -> inserts [gap 2.7s]
    ctx = DetectionContext(transcript=tx)

    json_text = json.dumps(
        {
            "ads": [
                {
                    "start_segment_id": 3,
                    "end_segment_id": 5,
                    "ad_type": "host_read",
                    "sponsor": "Acme Sleep",
                    "confidence": 0.94,
                    "reason": "Host read",
                }
            ]
        }
    )
    fake_resp = SimpleNamespace(
        parsed=None,
        text=json_text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=100_000,
            cached_content_token_count=0,
            candidates_token_count=200,
            thoughts_token_count=100,
        ),
    )

    seen_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_calls.append({"model": model, "contents": contents, "config": config})
            return fake_resp

    with patch.object(det, "_build_client", return_value=SimpleNamespace(models=FakeModels())):
        rep = det.detect_with_report(audio, context=ctx)

    assert len(seen_calls) == 1
    assert seen_calls[0]["model"] == "gemini-3.1-flash-lite"
    assert "3: Quick break for our sponsor Acme Sleep." in seen_calls[0]["contents"]
    assert "[gap 2.7s]" in seen_calls[0]["contents"]
    assert "LUFS:" not in seen_calls[0]["contents"]
    assert str(seen_calls[0]["config"].service_tier).lower().endswith("flex")
    # Flex 50% off gemini-3.1-flash-lite: (100k * 0.25 + 300 * 1.50) * 0.5 / 1e6 = 0.012725
    expected = (100_000 * 0.25 + 300 * 1.50) * 0.5 / 1_000_000.0
    assert abs(rep.estimated_cost_usd - expected) < 1e-8
    assert len(rep.spans) == 1


def test_hydrogen_omits_temperature_on_gemini_4_and_38_flash(tmp_path):
    from podaddeduct.detectors.gemini_hydrogen import _effective_thinking_level, _supports_temperature

    assert _supports_temperature("gemini-4-hydrogen") is False
    assert _supports_temperature("gemini-3.8-flash") is False
    assert _supports_temperature("gemini-3.5-flash-lite") is True
    assert _effective_thinking_level("gemini-4-hydrogen", "MINIMAL") == "LOW"
    assert _effective_thinking_level("gemini-3.8-flash", "MINIMAL") == "LOW"

    det = GeminiHydrogenDetector(
        model="gemini-4-hydrogen",
        thinking_level="MINIMAL",
        service_tier="flex",
        prompt_format="bare",
        api_key="AIza-test",
    )
    assert det.thinking_level == "LOW"

    audio = tmp_path / "ep_g4.mp3"
    audio.write_bytes(b"mp3")
    ctx = DetectionContext(transcript=_sample_transcript(8))

    seen_cfgs: list = []
    fake_resp = SimpleNamespace(
        parsed=HydrogenAdResponse(ads=[]),
        text='{"ads": []}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            cached_content_token_count=0,
            candidates_token_count=20,
            thoughts_token_count=0,
        ),
    )

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_cfgs.append(config)
            return fake_resp

    with patch.object(det, "_build_client", return_value=SimpleNamespace(models=FakeModels())):
        det.detect_with_report(audio, context=ctx)

    assert len(seen_cfgs) == 1
    assert getattr(seen_cfgs[0], "temperature", None) is None
    assert str(seen_cfgs[0].thinking_config.thinking_level).upper().endswith("LOW")


def test_hydrogen_flex_falls_back_to_standard_on_503(tmp_path, monkeypatch):
    import podaddeduct.detectors.gemini_hydrogen as gh_mod

    monkeypatch.setattr(gh_mod.time, "sleep", lambda *a, **kw: None)
    det = GeminiHydrogenDetector(
        model="gemini-4-hydrogen",
        thinking_level="LOW",
        service_tier="flex",
        prompt_format="bare",
        api_key="AIza-test",
        max_retries=3,
    )
    audio = tmp_path / "ep_503.mp3"
    audio.write_bytes(b"mp3")
    ctx = DetectionContext(transcript=_sample_transcript(10))

    tiers_seen: list[str] = []
    fake_resp = SimpleNamespace(
        parsed=HydrogenAdResponse(
            ads=[
                HydrogenAdItem(
                    start_segment_id=3,
                    end_segment_id=5,
                    ad_type="host_read",
                    sponsor="Acme Sleep",
                    confidence=0.95,
                    reason="Sponsor pitch",
                )
            ]
        ),
        text="",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100_000,
            cached_content_token_count=0,
            candidates_token_count=100,
            thoughts_token_count=0,
        ),
    )

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            tier = str(getattr(config, "service_tier", None) or "standard").lower()
            tiers_seen.append(tier)
            if "flex" in tier:
                raise RuntimeError("503 UNAVAILABLE")
            return fake_resp

    with patch.object(det, "_build_client", return_value=SimpleNamespace(models=FakeModels())):
        rep = det.detect_with_report(audio, context=ctx)

    assert len([t for t in tiers_seen if "flex" in t]) == 2
    assert tiers_seen[-1] == "standard"
    assert rep.metadata["service_tier"] == "standard"
    # Standard pricing on gemini-4-hydrogen: (100k * 1.50 + 100 * 7.50) / 1e6 = 0.15075
    expected = (100_000 * 1.50 + 100 * 7.50) / 1_000_000.0
    assert abs(rep.estimated_cost_usd - expected) < 1e-8
    assert len(rep.spans) == 1


def test_snap_spans_clamps_segment_zero_preroll_music_bed():
    from podaddeduct.detectors.base import snap_spans_to_silence

    spans = [
        AdSpan(start=18.2, end=50.0, segment_ids=[0, 1, 2], sponsor="Pre"),
        AdSpan(start=200.0, end=230.0, segment_ids=[5, 6], sponsor="Mid"),
        AdSpan(start=560.0, end=588.0, segment_ids=[9, 10], sponsor="Post"),
    ]
    snapped = snap_spans_to_silence(
        spans,
        [],
        "",
        600.0,
        first_seg_id=0,
        last_seg_id=10,
        edge_music_clamp=30.0,
    )
    assert snapped[0].start == 0.0
    assert snapped[1].start == 200.0
    assert snapped[2].end == 600.0


def test_hybrid_escalation_skips_clean_and_catches_missed_ctas(tmp_path):
    from podaddeduct.detectors.gemini_hydrogen import escalate_suspicious_windows

    audio = tmp_path / "hybrid.mp3"
    audio.write_bytes(b"mp3")

    # (a) No uncut CTA cues and no dropped_oversized -> escalation is skipped cleanly.
    tx_clean = _sample_transcript(10)
    tx_clean.segments[3].text = "Clean topic segment 3."
    tx_clean.segments[4].text = "Clean topic segment 4."
    tx_clean.segments[5].text = "Clean topic segment 5."
    base_clean = DetectionReport(
        backend="gemini-3.5-flash-lite(minimal)",
        spans=[],
        runtime_seconds=1.0,
        estimated_cost_usd=0.002,
        model="gemini-3.5-flash-lite",
        metadata={},
    )
    called = {"count": 0}

    def _boom_factory(**kw):
        called["count"] += 1
        raise AssertionError("Should not invoke escalation when no suspicious cues exist")

    out_clean = escalate_suspicious_windows(
        audio,
        tx_clean,
        base_clean,
        detector_factory=_boom_factory,
    )
    assert called["count"] == 0
    assert out_clean is base_clean

    # (b) Uncut segment with promo code CTA -> invokes escalation ONLY on flagged window and merges result.
    tx_miss = _sample_transcript(50)
    tx_miss.segments[30].text = "Try Kalshi today and use code RUBEN for twenty dollars."
    tx_miss.segments[31].text = "Must be 21+ to trade, visit kalshi.com."
    tx_miss.silence_gaps.extend([Interval(149.6, 150.1), Interval(159.7, 160.2)])
    base_miss = DetectionReport(
        backend="gemini-3.5-flash-lite(minimal)",
        spans=[AdSpan(start=15.0, end=29.8, confidence=0.95, sponsor="Acme Sleep", segment_ids=[3, 4, 5])],
        runtime_seconds=1.0,
        input_tokens=5000,
        output_tokens=100,
        estimated_cost_usd=0.002,
        model="gemini-3.5-flash-lite",
        metadata={},
    )

    seen_prompts: list[str] = []
    esc_resp = SimpleNamespace(
        parsed=HydrogenAdResponse(
            ads=[
                HydrogenAdItem(
                    start_segment_id=30,
                    end_segment_id=31,
                    ad_type="host_read",
                    sponsor="Kalshi",
                    confidence=0.92,
                    reason="Promo code CTA",
                )
            ]
        ),
        text="",
        usage_metadata=SimpleNamespace(
            prompt_token_count=2000,
            cached_content_token_count=0,
            candidates_token_count=80,
            thoughts_token_count=20,
        ),
    )

    class EscDet:
        def __init__(self, **kw):
            self.service_tier = kw.get("service_tier", "flex")
            self._last_service_tier = self.service_tier

        def _build_client(self):
            return object()

        def _generate_structured(self, client, *, system_instruction, user_content, schema):
            seen_prompts.append(user_content)
            return esc_resp.parsed, esc_resp

    out_caught = escalate_suspicious_windows(
        audio,
        tx_miss,
        base_miss,
        escalation_model="gemini-4-hydrogen",
        service_tier="flex",
        min_span_seconds=8.0,
        detector_factory=EscDet,
    )
    assert len(seen_prompts) == 1
    assert "30: Try Kalshi today" in seen_prompts[0]
    assert "0: Segment number 0 content." not in seen_prompts[0]
    assert [sp.sponsor for sp in out_caught.spans] == ["Acme Sleep", "Kalshi"]
    assert out_caught.metadata["escalation_added"] == 1
    assert out_caught.estimated_cost_usd > base_miss.estimated_cost_usd
