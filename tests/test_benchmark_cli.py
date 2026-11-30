from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from podaddeduct import benchmark
from podaddeduct.detectors import AdSpan, DetectionReport, Segment, Transcript


def test_parse_apple_podcasts_url():
    pid, eid = benchmark.parse_apple_podcasts_url(
        "https://podcasts.apple.com/us/podcast/the-bill-simmons-podcast/id1043699613?i=1000803871549"
    )
    assert pid == "1043699613"
    assert eid == "1000803871549"


def test_resolve_apple_podcasts_episode_mocked():
    payload = {
        "results": [
            {
                "wrapperType": "track",
                "trackId": 1043699613,
                "collectionName": "The Bill Simmons Podcast",
                "feedUrl": "https://feeds.megaphone.fm/the-bill-simmons-podcast",
            },
            {
                "wrapperType": "podcastEpisode",
                "trackId": 1000803871549,
                "trackName": "Wemby vs. Kareem",
                "episodeUrl": "https://traffic.megaphone.fm/ep.mp3",
                "feedUrl": "https://feeds.megaphone.fm/the-bill-simmons-podcast",
            },
        ]
    }

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            return FakeResp()

    with patch("podaddeduct.benchmark.httpx.Client", FakeClient):
        info = benchmark.resolve_apple_podcasts_episode(
            "https://podcasts.apple.com/us/podcast/the-bill-simmons-podcast/id1043699613?i=1000803871549"
        )
    assert info["episode_title"] == "Wemby vs. Kareem"
    assert info["audio_url"] == "https://traffic.megaphone.fm/ep.mp3"


def test_interval_overlap_metrics():
    a = [AdSpan(start=10.0, end=40.0)]
    b = [AdSpan(start=20.0, end=50.0)]
    m = benchmark.interval_overlap_metrics(a, b)
    assert m["overlap_s"] == 20.0
    assert m["union_s"] == 40.0
    assert m["iou"] == 0.5


def test_benchmark_cli_end_to_end_mocked(tmp_path: Path, capsys):
    audio = tmp_path / "show.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 512)
    out_dir = tmp_path / "out"

    tx = Transcript(
        audio_path=str(audio),
        duration=120.0,
        language="en",
        model="mlx-community/whisper-large-v3-turbo",
        segments=[
            Segment(id=0, start=0.0, end=10.0, text="Welcome back."),
            Segment(id=1, start=10.0, end=40.0, text="This episode is brought to you by Acme."),
            Segment(id=2, start=40.0, end=90.0, text="Main discussion continues."),
            Segment(id=3, start=90.0, end=110.0, text="Quick word from Beta Mattress."),
        ],
        episode_median_lufs=-18.5,
        transcribe_seconds=2.5,
        cues_seconds=0.4,
    )

    rep_a = DetectionReport(
        backend="adtagger",
        spans=[AdSpan(start=10.0, end=40.0, confidence=0.95, ad_type="sponsor_ad", reason="podcast-ad-tagger")],
        runtime_seconds=6.0,
        inference_seconds=6.0,
        model="adstrip (whisper=small.en)",
    )
    rep_b = DetectionReport(
        backend="decisions",
        spans=[
            AdSpan(start=10.0, end=40.0, confidence=0.94, ad_type="sponsor_ad", sponsor="Acme"),
            AdSpan(start=90.0, end=110.0, confidence=0.88, ad_type="sponsor_ad", sponsor="Beta Mattress"),
        ],
        runtime_seconds=1.1,
        inference_seconds=0.4,
        input_tokens=3000,
        output_tokens=0,
        estimated_cost_usd=0.0003,
        model="gemini-decision-1",
    )

    def fake_create(name, **kwargs):
        if name == "adtagger":
            return SimpleNamespace(detect_with_report=lambda p, context=None: rep_a)
        if name == "decisions":
            return SimpleNamespace(detect_with_report=lambda p, context=None: rep_b)
        raise AssertionError(name)

    with (
        patch("podaddeduct.benchmark.probe_duration", return_value=120.0),
        patch("podaddeduct.benchmark.load_or_build_annotated_transcript", return_value=tx),
        patch("podaddeduct.benchmark.create_detector", side_effect=fake_create),
    ):
        rc = benchmark.main(
            [
                str(audio),
                "--backends",
                "a,b",
                "--output-dir",
                str(out_dir),
            ]
        )

    assert rc == 0
    md_path = out_dir / "report.md"
    json_path = out_dir / "report.json"
    assert md_path.exists() and json_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "Side-by-Side Summary" in md_text
    assert "Pairwise Agreement" in md_text
    assert "Disagreements Between Backends" in md_text
    assert "Beta Mattress" in md_text

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["reports"]) == 2
    assert len(payload["disagreements"]) == 1
    assert "Saved JSON report" in capsys.readouterr().out


def test_merge_report_preserves_baseline_backend(tmp_path: Path):
    baseline_path = tmp_path / "baseline.json"
    rep_a = DetectionReport(
        backend="adtagger",
        spans=[AdSpan(start=10.0, end=40.0, confidence=0.95, reason="podcast-ad-tagger")],
        runtime_seconds=120.0,
        inference_seconds=120.0,
        model="adstrip (whisper=small.en)",
    )
    rep_b_old = DetectionReport(
        backend="decisions",
        spans=[],
        runtime_seconds=0.0,
        error="old failure",
    )
    baseline_path.write_text(
        json.dumps({"reports": [rep_a.to_dict(), rep_b_old.to_dict()]}),
        encoding="utf-8",
    )

    loaded = benchmark.load_reports_from_json(baseline_path)
    assert [r.backend for r in loaded] == ["adtagger"]

    rep_b_new = DetectionReport(
        backend="decisions",
        spans=[AdSpan(start=10.0, end=42.0, confidence=0.92, sponsor="Acme")],
        runtime_seconds=5.0,
        inference_seconds=3.0,
        model="gemini-decision-1",
    )
    bench = {
        "audio_path": "ep.mp3",
        "duration": 120.0,
        "transcript": None,
        "reports": [rep_b_new],
        "agreement": {},
        "disagreements": [],
    }
    merged = benchmark.merge_benchmark_reports(bench, loaded)
    assert [r.backend for r in merged["reports"]] == ["adtagger", "decisions"]
    assert merged["agreement"]["adtagger"]["decisions"]["iou"] > 0.90
