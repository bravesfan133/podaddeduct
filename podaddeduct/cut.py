from __future__ import annotations

import json
import logging
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

from .config import settings
from .decode import find_ffmpeg as _decode_find_ffmpeg, find_ffprobe, probe_duration
from .intervals import Interval, invert_ranges, merge_intervals

logger = logging.getLogger("podaddeduct.cut")

_aac_encoder_cache: dict[str, str] = {}


def audio_mime_for_path(path: Path | str | None, *, fallback_format: str = "mp3") -> str:
    """Return MIME type matching the served file suffix (or configured fallback format)."""
    if path is not None:
        ext = Path(path).suffix.lower()
        if ext in {".m4a", ".mp4", ".aac"}:
            return "audio/mp4"
        if ext in {".opus", ".ogg"}:
            return "audio/ogg"
        if ext == ".mp3":
            return "audio/mpeg"
    fmt = (fallback_format or "mp3").strip().lower()
    if fmt in {"m4a", "aac", "mp4"}:
        return "audio/mp4"
    return "audio/mpeg"


def clean_path_for(episode_id: int, audio_format: str | None = None) -> Path:
    fmt = (audio_format or "").strip().lower()
    if not fmt:
        try:
            from . import db

            fmt = (db.runtime_str("audio_format") or settings.audio_format or "m4a").strip().lower()
        except Exception:
            fmt = (settings.audio_format or "m4a").strip().lower()
    ext = "m4a" if fmt in {"m4a", "aac", "mp4"} else "mp3"
    return settings.audio_dir / f"{episode_id}.clean.{ext}"


def all_clean_paths_for(episode_id: int) -> list[Path]:
    """All possible clean and partial clean paths (across formats) for an episode."""
    return [
        settings.audio_dir / f"{episode_id}.clean.mp3",
        settings.audio_dir / f"{episode_id}.clean.partial.mp3",
        settings.audio_dir / f"{episode_id}.clean.m4a",
        settings.audio_dir / f"{episode_id}.clean.partial.m4a",
    ]


_M4A_CONTAINERS = {b"moov", b"trak", b"edts"}


def _inspect_m4a_timing(path: Path) -> dict[str, object]:
    """Parse MP4 mvhd/tkhd/elst boxes to inspect timescales and 32-bit vs 64-bit box versions."""
    info: dict[str, object] = {"tkhd": [], "elst": []}

    def _read_exact(f, n: int) -> bytes:
        buf = f.read(n)
        if len(buf) != n:
            raise struct.error(f"short read: expected {n}, got {len(buf)}")
        return buf

    def _walk(f, start: int, end: int) -> None:
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            size, btype = struct.unpack(">I4s", hdr)
            hdr_len = 8
            if size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
                hdr_len = 16
            elif size == 0:
                size = end - pos
            if size < hdr_len:
                break
            box_end = min(end, pos + size)
            payload_start = pos + hdr_len

            if btype == b"mvhd" and payload_start + 4 <= box_end:
                ver = _read_exact(f, 1)[0]
                _read_exact(f, 3)
                if ver == 0 and payload_start + 20 <= box_end:
                    _, _, ts, dur = struct.unpack(">IIII", _read_exact(f, 16))
                    info["mvhd"] = (ver, ts, dur)
                elif ver == 1 and payload_start + 32 <= box_end:
                    _, _, ts, dur = struct.unpack(">QQIQ", _read_exact(f, 28))
                    info["mvhd"] = (ver, ts, dur)
            elif btype == b"tkhd" and payload_start + 4 <= box_end:
                ver = _read_exact(f, 1)[0]
                _read_exact(f, 3)
                if ver == 0 and payload_start + 24 <= box_end:
                    _, _, _, _, dur = struct.unpack(">IIIII", _read_exact(f, 20))
                    info["tkhd"].append((ver, dur))  # type: ignore[union-attr]
                elif ver == 1 and payload_start + 36 <= box_end:
                    _, _, _, _, dur = struct.unpack(">QQIIQ", _read_exact(f, 32))
                    info["tkhd"].append((ver, dur))  # type: ignore[union-attr]
            elif btype == b"elst" and payload_start + 8 <= box_end:
                ver = _read_exact(f, 1)[0]
                _read_exact(f, 3)
                cnt = struct.unpack(">I", _read_exact(f, 4))[0]
                entry_fmt = ">Iihh" if ver == 0 else ">Qqhh"
                entry_size = struct.calcsize(entry_fmt)
                if ver in (0, 1) and payload_start + 8 + cnt * entry_size <= box_end:
                    entries: list[tuple[int, int]] = []
                    for _ in range(cnt):
                        sd, mt, _, _ = struct.unpack(entry_fmt, _read_exact(f, entry_size))
                        entries.append((sd, mt))
                    info["elst"].append((ver, entries))  # type: ignore[union-attr]
            elif btype in _M4A_CONTAINERS:
                _walk(f, payload_start, box_end)

            pos = box_end

    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            file_size = f.tell()
            _walk(f, 0, file_size)
    except (OSError, struct.error):
        return {}

    if "mvhd" not in info:
        return {}
    return info


def m4a_needs_timescale_repair(path: Path) -> bool:
    """Return True if an M4A has CoreAudio-unsafe 64-bit/high-timescale mvhd/tkhd/elst boxes."""
    info = _inspect_m4a_timing(path)
    if "mvhd" not in info:
        return False
    mvhd_ver, mvhd_ts, mvhd_dur = info["mvhd"]  # type: ignore[misc]
    if mvhd_ver != 0 or mvhd_ts > 96000 or mvhd_dur >= (1 << 31):
        return True
    for ver, dur in info.get("tkhd", []):  # type: ignore[assignment]
        if ver != 0 or dur >= (1 << 31):
            return True
    for ver, entries in info.get("elst", []):  # type: ignore[assignment]
        if ver != 0:
            return True
        for sd, _mt in entries:
            if sd >= (1 << 31):
                return True
    return False


def repair_m4a_timescale(path: Path | str, *, ffmpeg: str | None = None) -> bool:
    """Losslessly remux an M4A with -movie_timescale 1000 so Apple CoreAudio reads full duration."""
    path = Path(path)
    if not path.exists() or path.suffix.lower() not in {".m4a", ".mp4", ".aac"}:
        return False
    if not m4a_needs_timescale_repair(path):
        return False

    orig_dur = probe_duration(path)
    ff = ffmpeg or find_ffmpeg()
    tmp = path.with_name(path.stem + ".repair" + path.suffix)
    cmd = [
        ff,
        "-hide_banner",
        "-y",
        "-i",
        str(path),
        "-map",
        "0:a",
        "-map",
        "0:v?",
        "-c",
        "copy",
        "-map_metadata",
        "0",
        "-movie_timescale",
        "1000",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp.exists():
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"ffmpeg repair_m4a_timescale failed ({proc.returncode}): {(proc.stderr or '')[-2000:]}"
        )

    new_dur = probe_duration(tmp)
    if orig_dur > 5.0 and (new_dur <= 0.0 or abs(new_dur - orig_dur) > max(2.0, orig_dur * 0.02)):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"ffmpeg repair_m4a_timescale duration mismatch ({new_dur:.1f}s vs {orig_dur:.1f}s)"
        )

    if m4a_needs_timescale_repair(tmp):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg repair_m4a_timescale did not fix timing headers for {path.name}")

    tmp.replace(path)
    return True


def _has_valid_attached_pic(path: Path) -> bool:
    """Return True only when v:0 is a valid cover image with positive dimensions."""
    ffprobe = find_ffprobe()
    if not ffprobe or not path.exists():
        return False
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    try:
        data = json.loads(proc.stdout or "{}")
        streams = data.get("streams") or []
    except json.JSONDecodeError:
        return False
    if not streams:
        return False
    st = streams[0]
    codec = str(st.get("codec_name") or "").lower()
    try:
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
    except (TypeError, ValueError):
        return False
    return w > 0 and h > 0 and codec in {"mjpeg", "jpeg", "png"}


def _preferred_aac_encoder(ffmpeg: str) -> str:
    """Prefer Apple AudioToolbox hardware/native AAC encoder when available, else built-in aac."""
    cached = _aac_encoder_cache.get(ffmpeg)
    if cached:
        return cached
    enc = "aac"
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and re.search(r"^\s*A\S*\s+aac_at\b", proc.stdout or "", re.MULTILINE):
            enc = "aac_at"
    except OSError:
        pass
    _aac_encoder_cache[ffmpeg] = enc
    return enc


def find_ffmpeg() -> str:
    path = _decode_find_ffmpeg()
    if not path:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install with: brew install ffmpeg"
        )
    return path


def build_atrim_filter(content: list[Interval]) -> str:
    """Build ffmpeg -filter_complex graph that keeps only content intervals."""
    if not content:
        raise ValueError("no content intervals to keep")
    parts: list[str] = []
    labels: list[str] = []
    for i, span in enumerate(content):
        label = f"a{i}"
        # atrim end is exclusive-ish; use end time directly
        parts.append(
            f"[0:a]atrim=start={span.start:.3f}:end={span.end:.3f},asetpts=PTS-STARTPTS[{label}]"
        )
        labels.append(f"[{label}]")
    n = len(content)
    if n == 1:
        parts.append(f"{labels[0]}anull[outa]")
    else:
        parts.append(f"{''.join(labels)}concat=n={n}:v=0:a=1[outa]")
    return ";".join(parts)


def build_ffmpeg_cmd(
    ffmpeg: str,
    src: Path,
    dest: Path,
    content: list[Interval],
    *,
    bitrate: str = "128k",
) -> list[str]:
    filt = build_atrim_filter(content)
    # -map_metadata 0 keeps ID3 tags (title/artist) from the source.
    # Cover art is often a video/attached_pic stream; map it if present.
    # Cap threads so N100 E-cores aren't saturated during re-encode.
    return [
        ffmpeg,
        "-y",
        "-threads",
        "1",
        "-i",
        str(src),
        "-filter_complex",
        filt,
        "-map",
        "[outa]",
        "-map",
        "0:v?",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-c:v",
        "copy",
        "-map_metadata",
        "0",
        "-id3v2_version",
        "3",
        str(dest),
    ]


def _probe_audio_codec(path: Path) -> str:
    ffprobe = find_ffprobe()
    if not ffprobe:
        return ""
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return ((getattr(proc, "stdout", None) or "")).strip().lower()


def _try_stream_copy_concat(
    ffmpeg: str,
    src: Path,
    dest: Path,
    content: list[Interval],
) -> bool:
    """Prefer -c copy concat when source audio is already MP3 (no lame)."""
    if _probe_audio_codec(src) not in {"mp3", "mp3float"}:
        return False
    import tempfile

    try:
        with tempfile.TemporaryDirectory(prefix="podcut_") as td:
            tdir = Path(td)
            list_path = tdir / "concat.txt"
            lines: list[str] = []
            for i, span in enumerate(content):
                part = tdir / f"part{i}.mp3"
                dur = max(0.01, span.end - span.start)
                cmd = [
                    ffmpeg,
                    "-y",
                    "-threads",
                    "1",
                    "-ss",
                    f"{span.start:.3f}",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    str(src),
                    "-c",
                    "copy",
                    "-map",
                    "0:a:0",
                    str(part),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not part.exists() or part.stat().st_size < 64:
                    return False
                esc = str(part).replace("'", r"'\''")
                lines.append(f"file '{esc}'")
            list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out_tmp = dest.with_name(dest.stem + ".partial" + dest.suffix)
            concat_cmd = [
                ffmpeg,
                "-y",
                "-threads",
                "1",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-c",
                "copy",
                "-id3v2_version",
                "3",
                str(out_tmp),
            ]
            proc = subprocess.run(concat_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_tmp.exists():
                try:
                    out_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return False
            out_tmp.replace(dest)
            return True
    except OSError:
        return False


def cut_ads(
    src: Path,
    ads: list[Interval],
    dest: Path,
    *,
    duration: float,
) -> Path:
    """
    Write cleaned MP3 with ad ranges removed.
    `duration` is the source timeline length in seconds.
    """
    src = Path(src)
    dest = Path(dest)
    if not src.exists():
        raise FileNotFoundError(src)
    ads = merge_intervals([a for a in ads if a.end > a.start], gap=0.25)
    content = invert_ranges(ads, duration)
    if not content:
        raise RuntimeError("cutting would remove entire episode")

    ffmpeg = find_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _try_stream_copy_concat(ffmpeg, src, dest, content):
        logger.info("ffmpeg copy-concat %s -> %s (%d spans)", src.name, dest.name, len(content))
        return dest
    tmp = dest.with_name(dest.stem + ".partial" + dest.suffix)
    cmd = build_ffmpeg_cmd(ffmpeg, src, tmp, content)
    logger.info("ffmpeg cut %s -> %s (%d content spans)", src.name, dest.name, len(content))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {(proc.stderr or '')[-2000:]}")
    tmp.replace(dest)
    return dest


def _probe_sample_rate(path: Path) -> int | None:
    ffprobe = find_ffprobe()
    if not ffprobe or not path.exists():
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        sr = int((proc.stdout or "").strip())
    except ValueError:
        return None
    # MP3 (MPEG-1 Layer III) supports 32000, 44100, 48000 Hz.
    if sr in (32000, 44100, 48000):
        return sr
    if sr > 0:
        return 44100
    return None


def build_crossfade_filter(
    content: list[Interval],
    *,
    crossfade_ms: float = 150.0,
    loudnorm_filter: str | None = None,
    duration: float = 0.0,
) -> str:
    """Build an FFmpeg filter_complex graph trimming content spans with smooth
    pairwise crossfades and optional loudness normalization."""
    if not content:
        raise ValueError("no content intervals to keep")

    parts: list[str] = []
    for i, span in enumerate(content):
        parts.append(
            f"[0:a]atrim=start={span.start:.3f}:end={span.end:.3f},asetpts=PTS-STARTPTS[a{i}]"
        )

    n = len(content)
    crossfade_s = max(0.0, float(crossfade_ms) / 1000.0)

    if n == 1:
        seg = content[0]
        seg_dur = seg.duration
        chain_filters: list[str] = []
        if seg.start > 0.1 and seg_dur > 0.02:
            fade_d = min(0.030, seg_dur * 0.4)
            chain_filters.append(f"afade=t=in:st=0:d={fade_d:.3f}")
        if duration > 0.0 and seg.end < duration - 0.1 and seg_dur > 0.02:
            fade_d = min(0.030, seg_dur * 0.4)
            fade_start = max(0.0, seg_dur - fade_d)
            chain_filters.append(f"afade=t=out:st={fade_start:.3f}:d={fade_d:.3f}")
        if loudnorm_filter:
            chain_filters.append(loudnorm_filter)
        if not chain_filters:
            chain_filters.append("anull")
        parts.append(f"[a0]{','.join(chain_filters)}[outa]")
        return ";".join(parts)

    prev_label = "a0"
    prev_dur = content[0].duration
    for i in range(1, n):
        cur_label = f"a{i}"
        cur_dur = content[i].duration
        is_last = i == n - 1
        d = min(crossfade_s, prev_dur * 0.4, cur_dur * 0.4)
        out_label = "stitched" if (is_last and loudnorm_filter) else ("outa" if is_last else f"cf{i}")
        if d >= 0.01:
            parts.append(
                f"[{prev_label}][{cur_label}]acrossfade=d={d:.3f}:c1=tri:c2=tri[{out_label}]"
            )
            prev_dur = prev_dur + cur_dur - d
        else:
            parts.append(
                f"[{prev_label}][{cur_label}]concat=n=2:v=0:a=1[{out_label}]"
            )
            prev_dur = prev_dur + cur_dur
        prev_label = out_label

    if loudnorm_filter:
        parts.append(f"[{prev_label}]{loudnorm_filter}[outa]")

    return ";".join(parts)


def parse_loudnorm_json(stderr: str) -> dict[str, float] | None:
    """Extract FFmpeg loudnorm JSON stats from stderr, returning None if invalid or -inf."""
    if not stderr:
        return None
    marker = stderr.rfind('"input_i"')
    if marker == -1:
        return None
    start = stderr.rfind("{", 0, marker)
    end = stderr.find("}", marker)
    if start == -1 or end == -1:
        return None
    try:
        raw = json.loads(stderr[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    parsed: dict[str, float] = {}
    for key in required:
        val = raw.get(key)
        if val is None:
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(num):
            return None
        parsed[key] = num
    return parsed


def measure_loudnorm_stats(
    ffmpeg: str,
    src: Path,
    content: list[Interval],
    *,
    crossfade_ms: float = 150.0,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    duration: float = 0.0,
    threads: int = 0,
) -> dict[str, float] | None:
    """Run FFmpeg Pass 1 loudnorm measurement over spliced content intervals."""
    measure_filter = (
        f"loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:print_format=json"
    )
    filt = build_crossfade_filter(
        content,
        crossfade_ms=crossfade_ms,
        loudnorm_filter=measure_filter,
        duration=duration,
    )
    cmd = [ffmpeg, "-hide_banner", "-y"]
    if threads > 0:
        cmd.extend(["-threads", str(threads)])
    cmd.extend(["-vn", "-i", str(src), "-filter_complex", filt, "-map", "[outa]", "-f", "null", "-"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        logger.warning("loudnorm pass-1 failed (%d): %s", proc.returncode, (proc.stderr or "")[-400:])
        return None
    return parse_loudnorm_json(proc.stderr or "")


def cut_and_normalize(
    src: Path | str,
    ads: list[Interval],
    dest: Path | str,
    *,
    duration: float = 0.0,
    crossfade_ms: float = 150.0,
    loudnorm: bool = True,
    loudnorm_mode: str = "two-pass",
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    bitrate: str = "128k",
    strip_chapters: bool = True,
    threads: int = 0,
) -> Path:
    """Cut ad spans with smooth crossfades, apply EBU R128 loudnorm, and preserve ID3 metadata."""
    src = Path(src)
    dest = Path(dest)
    if not src.exists():
        raise FileNotFoundError(src)

    if duration <= 0:
        duration = probe_duration(src)
    if duration <= 0:
        raise RuntimeError(f"Could not determine duration for {src}")

    cleaned_ads = merge_intervals([a for a in ads if a.end > a.start], gap=0.25)
    content = invert_ranges(cleaned_ads, duration)
    if not content:
        raise RuntimeError("cutting would remove entire episode")

    ffmpeg = find_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)

    loudnorm_filter: str | None = None
    if loudnorm:
        stats: dict[str, float] | None = None
        if loudnorm_mode == "two-pass":
            stats = measure_loudnorm_stats(
                ffmpeg,
                src,
                content,
                crossfade_ms=crossfade_ms,
                target_i=target_i,
                target_tp=target_tp,
                target_lra=target_lra,
                duration=duration,
                threads=threads,
            )
        if stats is not None:
            loudnorm_filter = (
                f"loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
                f":measured_I={stats['input_i']:.2f}"
                f":measured_TP={stats['input_tp']:.2f}"
                f":measured_LRA={stats['input_lra']:.2f}"
                f":measured_thresh={stats['input_thresh']:.2f}"
                f":offset={stats['target_offset']:.2f}"
                f":linear=true:print_format=summary"
            )
        else:
            loudnorm_filter = (
                f"loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
            )

    sample_rate = _probe_sample_rate(src) or 44100
    if loudnorm_filter:
        # loudnorm internally upsamples to 192 kHz; resample cleanly inside the filtergraph.
        loudnorm_filter = f"{loudnorm_filter},aresample={sample_rate}"

    filt = build_crossfade_filter(
        content,
        crossfade_ms=crossfade_ms,
        loudnorm_filter=loudnorm_filter,
        duration=duration,
    )

    tmp = dest.with_name(dest.stem + ".partial" + dest.suffix)
    is_m4a = dest.suffix.lower() in {".m4a", ".mp4", ".aac"}
    aac_enc = _preferred_aac_encoder(ffmpeg) if is_m4a else "libmp3lame"
    include_pic = _has_valid_attached_pic(src)

    def _build_cmd(with_pic: bool) -> list[str]:
        c = [ffmpeg, "-hide_banner", "-y"]
        if threads > 0:
            c.extend(["-threads", str(threads)])
        # Use -vn on input 0 (audio filtergraph) and a separate input 1 for attached_pic/metadata.
        # In FFmpeg 9+, mapping 0:v? from the same input as multi-atrim/acrossfade causes premature EOF truncation.
        c.extend(
            [
                "-vn",
                "-i",
                str(src),
                "-i",
                str(src),
                "-filter_complex",
                filt,
                "-map",
                "[outa]",
            ]
        )
        if with_pic:
            c.extend(["-map", "1:v:0", "-c:v", "copy"])
            if is_m4a:
                c.extend(["-disposition:v:0", "attached_pic"])
        if is_m4a:
            c.extend(
                [
                    "-c:a",
                    aac_enc,
                    "-b:a",
                    bitrate,
                    "-ar",
                    str(sample_rate),
                    # Pin movie timescale to 1000 Hz: FFmpeg 9 defaults to LCM of track timescales
                    # (e.g. 44100 & 90k art = 4.41 MHz), overflowing 32-bit elst/mvhd >16 min and
                    # causing Apple CoreAudio / Overcast to truncate elst duration to low 32 bits.
                    "-movie_timescale",
                    "1000",
                    "-movflags",
                    "+faststart",
                ]
            )
        else:
            c.extend(
                [
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    bitrate,
                    "-ar",
                    str(sample_rate),
                    "-id3v2_version",
                    "3",
                ]
            )
        c.extend(["-map_metadata", "1"])
        if strip_chapters:
            c.extend(["-map_chapters", "-1"])
        c.append(str(tmp))
        return c

    logger.info(
        "ffmpeg cut_and_normalize %s -> %s (%d spans, crossfade=%.0fms, loudnorm=%s, codec=%s@%s)",
        src.name,
        dest.name,
        len(content),
        crossfade_ms,
        loudnorm_mode if loudnorm else "off",
        aac_enc if is_m4a else "libmp3lame",
        bitrate,
    )
    proc = subprocess.run(_build_cmd(include_pic), capture_output=True, text=True, check=False)
    if proc.returncode != 0 and include_pic:
        err_low = (proc.stderr or "").lower()
        if any(tok in err_low for tok in ("dimensions not set", "could not write header", "invalid argument", "attached_pic")):
            logger.warning(
                "ffmpeg cut_and_normalize failed with cover art (%s); retrying without attached_pic",
                src.name,
            )
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            proc = subprocess.run(_build_cmd(False), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {(proc.stderr or '')[-2000:]}")

    expected_dur = sum(c.duration for c in content) - max(0, len(content) - 1) * (
        max(0.0, float(crossfade_ms)) / 1000.0
    )
    actual_dur = probe_duration(tmp)
    if expected_dur > 5.0 and actual_dur > 0.0 and actual_dur < expected_dur * 0.85:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"ffmpeg cut_and_normalize produced truncated output ({actual_dur:.1f}s vs expected ~{expected_dur:.1f}s)"
        )
    if is_m4a and m4a_needs_timescale_repair(tmp):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"ffmpeg cut_and_normalize produced CoreAudio-unsafe M4A timing headers for {dest.name}"
        )

    tmp.replace(dest)
    return dest
