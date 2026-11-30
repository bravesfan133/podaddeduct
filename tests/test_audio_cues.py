from __future__ import annotations

import subprocess
from pathlib import Path

from podaddeduct.audio_cues import (
    annotate_audio_cues,
    annotate_silences_only,
    format_annotated_transcript,
    format_bare_transcript,
)
from podaddeduct.decode import find_ffmpeg
from podaddeduct.detectors.base import Segment, Transcript


def _build_synthetic_episode(dest: Path) -> None:
    ffmpeg = find_ffmpeg()
    assert ffmpeg, "ffmpeg required for audio cues test"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=280:duration=2.0",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=0.6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=2200:duration=2.0",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=0.6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=280:duration=2.0",
        "-filter_complex",
        "[0:a]volume=0.12[s0];[2:a]volume=0.80[s2];[4:a]volume=0.12[s4];"
        "[s0][1:a][s2][3:a][s4]concat=n=5:v=0:a=1[outa]",
        "-map",
        "[outa]",
        "-ar",
        "16000",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_annotate_audio_cues_real_ffmpeg(tmp_path: Path):
    wav = tmp_path / "synthetic.wav"
    _build_synthetic_episode(wav)

    tx = Transcript(
        audio_path=str(wav),
        duration=7.2,
        language="en",
        model="test",
        segments=[
            Segment(id=0, start=0.0, end=2.0, text="Normal show intro."),
            Segment(id=1, start=2.6, end=4.6, text="Loud commercial break with bright music."),
            Segment(id=2, start=5.2, end=7.2, text="Back to the show."),
        ],
    )

    annotated = annotate_audio_cues(wav, tx)
    assert len(annotated.silence_gaps) == 2
    assert annotated.episode_median_lufs is not None

    s0, s1, s2 = annotated.segments
    assert s1.lufs is not None and s0.lufs is not None
    assert s1.lufs > s0.lufs + 8.0
    assert s1.lufs_delta is not None and s1.lufs_delta > 5.0
    assert s1.pre_silence_s >= 0.4
    assert s1.post_silence_s >= 0.4
    assert s1.energy_delta_db is not None and s1.energy_delta_db > 8.0
    assert s2.energy_delta_db is not None and s2.energy_delta_db < -8.0
    assert s1.spectral_shift is not None and s2.spectral_shift is not None

    formatted = format_annotated_transcript(annotated)
    assert "[S0001 00:00:03" in formatted
    assert "LUFS:" in formatted
    assert "pre_sil:" in formatted
    assert "post_sil:" in formatted
    assert "dE:" in formatted
    # Near-median normal segments omit verbose LUFS tags to keep prompts compact.
    s0_line = next(line for line in formatted.splitlines() if line.startswith("[S0000 "))
    assert "LUFS:" not in s0_line


def test_format_bare_transcript_and_silences_only(tmp_path: Path):
    wav = tmp_path / "synthetic.wav"
    _build_synthetic_episode(wav)

    tx = Transcript(
        audio_path=str(wav),
        duration=7.2,
        language="en",
        model="test",
        segments=[
            Segment(id=0, start=0.0, end=2.0, text="Normal show intro."),
            Segment(id=1, start=4.2, end=5.5, text="Sponsored message."),
            Segment(id=2, start=5.6, end=7.2, text="Back to the show."),
        ],
    )
    sil_tx = annotate_silences_only(wav, tx)
    assert len(sil_tx.silence_gaps) == 2
    assert sil_tx.episode_median_lufs is None

    bare = format_bare_transcript(sil_tx, gap_threshold_s=1.5)
    assert "0: Normal show intro." in bare
    assert "[gap 2.2s]" in bare
    assert "1: Sponsored message." in bare
    assert "2: Back to the show." in bare
    assert "LUFS:" not in bare
    # Only the >=1.5s gap before segment 1 gets a marker, not the 0.1s gap before seg 2.
    assert bare.count("[gap ") == 1
