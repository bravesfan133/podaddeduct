from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from podaddeduct.cut import (
    _inspect_m4a_timing,
    build_crossfade_filter,
    cut_and_normalize,
    m4a_needs_timescale_repair,
    measure_loudnorm_stats,
    parse_loudnorm_json,
    repair_m4a_timescale,
)
from podaddeduct.decode import find_ffmpeg, find_ffprobe, probe_duration
from podaddeduct.intervals import Interval


def test_build_crossfade_filter_single_and_multi():
    single = build_crossfade_filter([Interval(5.0, 20.0)], crossfade_ms=150.0, duration=30.0)
    assert "atrim=start=5.000:end=20.000" in single
    assert "afade=t=in" in single
    assert "afade=t=out" in single
    assert "[outa]" in single

    multi = build_crossfade_filter(
        [Interval(0.0, 10.0), Interval(15.0, 25.0), Interval(30.0, 40.0)],
        crossfade_ms=150.0,
        loudnorm_filter="loudnorm=I=-16.0:TP=-1.5:LRA=11.0",
        duration=40.0,
    )
    assert "acrossfade=d=0.150:c1=tri:c2=tri" in multi
    assert multi.count("acrossfade=") == 2
    assert "loudnorm=I=-16.0" in multi
    assert "[outa]" in multi

    # Very short clip clamps crossfade safely or falls back to concat
    tiny = build_crossfade_filter([Interval(0.0, 0.02), Interval(1.0, 2.0)], crossfade_ms=200.0)
    assert "concat=n=2:v=0:a=1" in tiny


def test_parse_loudnorm_json():
    stderr = """
[Parsed_loudnorm_0 @ 0x1]
{
    "input_i" : "-24.15",
    "input_tp" : "-6.20",
    "input_lra" : "4.80",
    "input_thresh" : "-34.50",
    "output_i" : "-16.00",
    "output_tp" : "-1.50",
    "output_lra" : "4.50",
    "output_thresh" : "-26.30",
    "normalization_type" : "linear",
    "target_offset" : "0.10"
}
"""
    parsed = parse_loudnorm_json(stderr)
    assert parsed is not None
    assert parsed["input_i"] == -24.15
    assert parsed["target_offset"] == 0.10

    bad_inf = stderr.replace('"-24.15"', '"-inf"')
    assert parse_loudnorm_json(bad_inf) is None


def test_cut_and_normalize_real_ffmpeg_preserves_id3_art_and_strips_chapters(tmp_path: Path):
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    assert ffmpeg and ffprobe

    # Generate tiny JPEG cover art via FFmpeg
    cover = tmp_path / "cover.jpg"
    p_cov = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=64x64:d=0.1",
            "-frames:v",
            "1",
            str(cover),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cov.returncode == 0, p_cov.stderr

    # FFMETADATA chapters file
    meta_txt = tmp_path / "ffmeta.txt"
    meta_txt.write_text(
        ";FFMETADATA1\n"
        "title=Sleepy History\n"
        "artist=Bedtime Host\n"
        "album=Nightly Cast\n"
        "\n"
        "[CHAPTER]\n"
        "TIMEBASE=1/1000\n"
        "START=0\n"
        "END=4000\n"
        "title=Intro\n"
        "\n"
        "[CHAPTER]\n"
        "TIMEBASE=1/1000\n"
        "START=4000\n"
        "END=8000\n"
        "title=Ad Break\n",
        encoding="utf-8",
    )

    src = tmp_path / "source.mp3"
    # 12 seconds quiet audio (-28-ish dB) with cover art + ID3 tags + chapters
    p_src = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=320:duration=12.0",
            "-i",
            str(cover),
            "-i",
            str(meta_txt),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-map_metadata",
            "2",
            "-map_chapters",
            "2",
            "-filter:a",
            "volume=0.12",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-c:v",
            "mjpeg",
            "-disposition:v:0",
            "attached_pic",
            "-id3v2_version",
            "3",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_src.returncode == 0, p_src.stderr

    dest = tmp_path / "clean.mp3"
    out = cut_and_normalize(
        src,
        [Interval(4.0, 8.0)],
        dest,
        crossfade_ms=150.0,
        loudnorm=True,
        loudnorm_mode="two-pass",
        target_i=-16.0,
        strip_chapters=True,
    )
    assert out == dest and dest.exists()

    out_dur = probe_duration(dest)
    # 12s minus 4s ad minus 0.15s crossfade ≈ 7.85s (MP3 framing adds tiny padding)
    assert 7.4 <= out_dur <= 8.3

    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-show_chapters",
            "-of",
            "json",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    tags = {k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()}
    assert tags.get("title") == "Sleepy History"
    assert tags.get("artist") == "Bedtime Host"
    assert tags.get("album") == "Nightly Cast"
    assert info.get("chapters") == []
    streams = info.get("streams") or []
    assert any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") == 1 for s in streams)

    stats = measure_loudnorm_stats(
        ffmpeg,
        dest,
        [Interval(0.0, out_dur)],
        crossfade_ms=0.0,
        duration=out_dur,
    )
    assert stats is not None
    assert abs(stats["input_i"] - (-16.0)) <= 1.5


def test_cut_and_normalize_multi_span_with_attached_pic_no_truncation(tmp_path: Path):
    """Regression test: FFmpeg 9+ must not truncate multi-span MP3s with embedded cover art."""
    ffmpeg = find_ffmpeg()
    assert ffmpeg

    cover = tmp_path / "art.jpg"
    p_cov = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=darkred:s=256x256:d=0.1",
            "-frames:v",
            "1",
            str(cover),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cov.returncode == 0, p_cov.stderr

    src = tmp_path / "long_with_art.mp3"
    p_src = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=400:duration=70.0",
            "-i",
            str(cover),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-filter:a",
            "volume=0.15",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-c:v",
            "mjpeg",
            "-disposition:v:0",
            "attached_pic",
            "-metadata",
            "title=Long Bedtime Show",
            "-id3v2_version",
            "3",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_src.returncode == 0, p_src.stderr

    dest = tmp_path / "long_clean.mp3"
    cut_and_normalize(
        src,
        [Interval(10.0, 20.0), Interval(35.0, 45.0), Interval(55.0, 60.0)],
        dest,
        crossfade_ms=150.0,
        loudnorm=True,
        loudnorm_mode="single-pass",
        target_i=-16.0,
    )
    out_dur = probe_duration(dest)
    assert 43.0 <= out_dur <= 46.0


def test_invert_ranges_clamps_beyond_duration():
    from podaddeduct.intervals import invert_ranges

    content = invert_ranges([Interval(-5.0, 10.0), Interval(80.0, 140.0)], 100.0)
    assert [(c.start, c.end) for c in content] == [(10.0, 80.0)]

    assert invert_ranges([Interval(0.0, 150.0)], 100.0) == []


def test_cut_and_normalize_m4a_aac_and_skips_broken_attached_pic(tmp_path, monkeypatch):
    from podaddeduct import cut as cut_mod

    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    assert ffmpeg and ffprobe

    src = tmp_path / "sample.mp3"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=12",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(src),
        ],
        check=True,
        capture_output=True,
    )

    dest = tmp_path / "out.clean.m4a"
    cut_and_normalize(
        src,
        [Interval(4.0, 7.0)],
        dest,
        crossfade_ms=150.0,
        loudnorm=True,
        loudnorm_mode="single-pass",
        target_i=-16.0,
        bitrate="64k",
    )
    assert dest.exists()
    out_dur = probe_duration(dest)
    assert 8.5 <= out_dur <= 9.2
    info = json.loads(
        subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(dest)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert any(s.get("codec_name") == "aac" for s in info.get("streams", []))

    # Missing dimensions on a cover stream must report False for _has_valid_attached_pic.
    fake_proc = subprocess.CompletedProcess(
        args=["ffprobe"],
        returncode=0,
        stdout=json.dumps({"streams": [{"codec_name": "png", "width": 0, "height": 0}]}),
        stderr="",
    )
    monkeypatch.setattr(cut_mod.subprocess, "run", lambda *a, **kw: fake_proc)
    assert cut_mod._has_valid_attached_pic(src) is False


def _make_mp3_with_cover(ffmpeg: str, tmp_path: Path, name: str = "src.mp3") -> Path:
    cover = tmp_path / f"{name}.cover.jpg"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=teal:s=64x64:d=0.1",
            "-frames:v",
            "1",
            str(cover),
        ],
        check=True,
        capture_output=True,
    )
    src = tmp_path / name
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=12",
            "-i",
            str(cover),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-ar",
            "44100",
            "-c:v",
            "mjpeg",
            "-disposition:v:0",
            "attached_pic",
            "-metadata",
            "title=Episode Title",
            "-metadata",
            "album=Show Name",
            "-id3v2_version",
            "3",
            str(src),
        ],
        check=True,
        capture_output=True,
    )
    return src


def test_cut_and_normalize_m4a_with_attached_pic_uses_safe_movie_timescale(tmp_path: Path):
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    assert ffmpeg and ffprobe

    src = _make_mp3_with_cover(ffmpeg, tmp_path, "with_art.mp3")
    dest = tmp_path / "out.clean.m4a"
    cut_and_normalize(
        src,
        [Interval(4.0, 7.0)],
        dest,
        crossfade_ms=150.0,
        loudnorm=False,
        bitrate="64k",
    )
    assert dest.exists()
    out_dur = probe_duration(dest)
    assert 8.5 <= out_dur <= 9.2

    info = json.loads(
        subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(dest)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    streams = info.get("streams") or []
    assert any(s.get("codec_name") == "aac" for s in streams)
    assert any(
        s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") == 1
        for s in streams
    )
    tags = {k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()}
    assert tags.get("title") == "Episode Title"
    assert tags.get("album") == "Show Name"

    timing = _inspect_m4a_timing(dest)
    assert "mvhd" in timing
    mvhd_ver, mvhd_ts, _mvhd_dur = timing["mvhd"]  # type: ignore[misc]
    assert mvhd_ver == 0
    assert mvhd_ts == 1000
    assert all(ver == 0 for ver, _entries in timing["elst"])  # type: ignore[misc]
    assert m4a_needs_timescale_repair(dest) is False

    afinfo = shutil.which("afinfo")
    if afinfo:
        af_out = subprocess.check_output([afinfo, str(dest)], text=True)
        m = re.search(r"estimated duration:\s+([\d.]+)", af_out)
        assert m is not None
        assert 8.4 <= float(m.group(1)) <= 9.3


def test_repair_m4a_timescale_fixes_high_timescale_and_is_idempotent(tmp_path: Path):
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    assert ffmpeg and ffprobe

    src = _make_mp3_with_cover(ffmpeg, tmp_path, "repair_src.mp3")
    bad = tmp_path / "bad.clean.m4a"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:a",
            "-map",
            "0:v:0",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-ar",
            "44100",
            "-c:v",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            "-movie_timescale",
            "4410000",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "0",
            str(bad),
        ],
        check=True,
        capture_output=True,
    )
    orig_dur = probe_duration(bad)
    assert m4a_needs_timescale_repair(bad) is True

    assert repair_m4a_timescale(bad, ffmpeg=ffmpeg) is True
    assert m4a_needs_timescale_repair(bad) is False
    timing = _inspect_m4a_timing(bad)
    assert timing["mvhd"][1] == 1000  # type: ignore[index]
    assert abs(probe_duration(bad) - orig_dur) <= 0.2

    info = json.loads(
        subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(bad)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert any(
        s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") == 1
        for s in info.get("streams", [])
    )

    assert repair_m4a_timescale(bad, ffmpeg=ffmpeg) is False
