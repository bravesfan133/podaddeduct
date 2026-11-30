from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from podaddeduct.detectors.base import Segment, Transcript, Word
from podaddeduct.transcribe import (
    DEFAULT_MLX_WHISPER_MODEL,
    DEFAULT_PARAKEET_MODEL,
    cache_key_for,
    is_sentence_end,
    load_or_build_annotated_transcript,
    resolve_stt_model,
    split_words_to_segments,
    transcribe_mlx,
    transcribe_parakeet,
)


def test_is_sentence_end_handles_abbreviations():
    assert is_sentence_end("done.") is True
    assert is_sentence_end('really?!"') is True
    assert is_sentence_end("Dr.") is False
    assert is_sentence_end("U.S.") is False
    assert is_sentence_end("e.g.") is False
    assert is_sentence_end("hello") is False


def test_split_words_sentence_pause_and_max_len():
    words = [
        Word(" Dr.", 0.0, 0.3),
        Word(" Smith", 0.35, 0.7),
        Word(" spoke.", 0.75, 1.2),
        # 1.6s silence pause without punctuation -> forces segment split
        Word(" Promo", 2.8, 3.2),
        Word(" code", 3.25, 3.6),
        Word(" SAVE20", 3.65, 4.1),
        Word(" works", 4.15, 4.5),
        # Long unpunctuated run > max_segment_s (6.0s) with widest gap between 12.0 and 13.0
        Word(" one", 10.0, 10.5),
        Word(" two", 10.6, 11.0),
        Word(" three", 11.1, 12.0),
        Word(" four", 13.0, 14.0),
        Word(" five", 14.2, 16.5),
    ]
    segs = split_words_to_segments(words, max_segment_s=6.0, pause_split_s=1.2)
    assert [s.id for s in segs] == list(range(len(segs)))
    assert segs[0].text == "Dr. Smith spoke."
    assert segs[1].text == "Promo code SAVE20 works"
    assert len(segs) >= 4
    # Widest gap split in the long run should separate before "four".
    assert "four" not in segs[2].text or "three" not in segs[3].text


def test_split_words_no_one_word_peeling_on_zero_gap_unpunctuated_speech():
    # Regression test: 120 unpunctuated words over 36s with zero inter-word gaps
    # must never peel off single-word segments.
    words = [Word(f" word{i}", i * 0.3, (i + 1) * 0.3) for i in range(120)]
    segs = split_words_to_segments(words, max_segment_s=15.0, pause_split_s=1.2)
    assert 2 <= len(segs) <= 4
    assert all(len(s.words) >= 10 for s in segs)
    assert all(s.duration <= 15.5 for s in segs)


def test_transcript_cache_roundtrip(tmp_path: Path):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 1024)
    cache_dir = tmp_path / "cache"

    key1 = cache_key_for(audio, "mlx-community/whisper-large-v3-turbo")
    key2 = cache_key_for(audio, "mlx-community/whisper-tiny")
    assert key1 != key2

    fake_raw = Transcript(
        audio_path=str(audio),
        duration=12.0,
        language="en",
        model="mlx-community/whisper-large-v3-turbo",
        segments=[],
        transcribe_seconds=0.5,
    )
    from podaddeduct.detectors.base import Segment

    fake_raw.segments = [
        Segment(id=0, start=0.0, end=5.0, text="Hello world."),
        Segment(id=1, start=5.5, end=10.0, text="This episode is brought to you by Acme."),
    ]

    with (
        patch("podaddeduct.transcribe.transcribe_mlx", return_value=fake_raw) as m_tx,
        patch("podaddeduct.audio_cues.annotate_audio_cues", side_effect=lambda p, t: t) as m_cue,
    ):
        t1 = load_or_build_annotated_transcript(
            audio,
            engine="mlx-whisper",
            cache_dir=cache_dir,
            use_cache=True,
        )
        assert m_tx.call_count == 1
        assert m_cue.call_count == 1
        cached_files = list(cache_dir.glob("*.json"))
        assert len(cached_files) == 1
        data = json.loads(cached_files[0].read_text(encoding="utf-8"))
        assert len(data["segments"]) == 2

        # Second call reuses cache without invoking transcribe_mlx again.
        t2 = load_or_build_annotated_transcript(
            audio,
            engine="mlx-whisper",
            cache_dir=cache_dir,
            use_cache=True,
        )
        assert m_tx.call_count == 1
        assert len(t2.segments) == 2
        assert t2.segments[1].text == t1.segments[1].text


def test_resolve_stt_model_and_engine_dispatch(tmp_path: Path):
    assert resolve_stt_model("parakeet") == DEFAULT_PARAKEET_MODEL
    assert resolve_stt_model("mlx-whisper") == DEFAULT_MLX_WHISPER_MODEL
    assert resolve_stt_model("parakeet", "custom/model") == "custom/model"

    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 512)
    cache_dir = tmp_path / "cache"

    fake_pk = Transcript(
        audio_path=str(audio),
        duration=10.0,
        language="en",
        model=DEFAULT_PARAKEET_MODEL,
        segments=[Segment(id=0, start=0.0, end=4.0, text="Welcome back.")],
        transcribe_seconds=0.2,
    )
    with (
        patch("podaddeduct.transcribe.transcribe_parakeet", return_value=fake_pk) as m_pk,
        patch("podaddeduct.audio_cues.annotate_audio_cues", side_effect=lambda p, t: t),
    ):
        out = load_or_build_annotated_transcript(audio, cache_dir=cache_dir, use_cache=True)
        assert m_pk.call_count == 1
        assert out.model == DEFAULT_PARAKEET_MODEL


def test_transcribe_parakeet_and_mlx_options(tmp_path: Path):
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 512)

    fake_result = SimpleNamespace(
        sentences=[
            SimpleNamespace(
                text="Hello world.",
                start=0.0,
                end=2.5,
                tokens=[
                    SimpleNamespace(text="Hello", start=0.0, end=1.0, duration=1.0, confidence=0.99),
                    SimpleNamespace(text=" world.", start=1.1, end=2.5, duration=1.4, confidence=0.98),
                ],
            ),
            SimpleNamespace(
                text=" Brought to you by Acme.",
                start=3.0,
                end=6.0,
                tokens=[
                    SimpleNamespace(text=" Brought", start=3.0, end=3.5, duration=0.5, confidence=0.95),
                    SimpleNamespace(text=" to you by Acme.", start=3.6, end=6.0, duration=2.4, confidence=0.97),
                ],
            ),
        ]
    )
    fake_model = SimpleNamespace(transcribe=lambda *a, **kw: fake_result)
    with (
        patch("parakeet_mlx.from_pretrained", return_value=fake_model),
        patch("podaddeduct.transcribe.probe_duration", return_value=6.0),
    ):
        tx = transcribe_parakeet(audio)
    assert len(tx.segments) == 2
    assert tx.segments[0].text == "Hello world."
    assert tx.segments[1].text == "Brought to you by Acme."

    seen_kw = {}

    def fake_mlx_tx(path, **kwargs):
        seen_kw.update(kwargs)
        return {"language": "en", "segments": [{"start": 0.0, "end": 2.0, "text": "Hi."}]}

    with (
        patch("mlx_whisper.transcribe", side_effect=fake_mlx_tx),
        patch("podaddeduct.transcribe.probe_duration", return_value=2.0),
    ):
        tx_mlx = transcribe_mlx(audio)
    assert seen_kw["verbose"] is False
    assert seen_kw["temperature"] == 0.0
    assert seen_kw["path_or_hf_repo"] == DEFAULT_MLX_WHISPER_MODEL
    assert len(tx_mlx.segments) == 1
