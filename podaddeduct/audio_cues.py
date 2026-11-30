from __future__ import annotations

import logging
import math
import re
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .decode import find_ffmpeg
from .intervals import Interval

if TYPE_CHECKING:
    from .detectors.base import Segment, Transcript

logger = logging.getLogger("podaddeduct.audio_cues")

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")
_EBUR_FRAME_RE = re.compile(r"\bt:\s*([0-9]+(?:\.[0-9]+)?)\b.*?\bM:\s*(-?[0-9]+(?:\.[0-9]+)?)")

_BAND_EDGES_HZ = np.geomspace(80.0, 7600.0, 17)


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def analyze_silences_and_lufs_ffmpeg(
    mp3_path: Path | str,
    *,
    noise_db: float = -35.0,
    min_silence_s: float = 0.25,
    duration: float = 0.0,
    include_lufs: bool = True,
) -> tuple[list[Interval], np.ndarray, np.ndarray]:
    """Run a fast FFmpeg pass extracting silencedetect gaps and optional 100ms ebur128 M-LUFS."""
    path = Path(mp3_path)
    if not path.exists():
        raise FileNotFoundError(path)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install with: brew install ffmpeg")

    af = f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_s:.2f}"
    if include_lufs:
        af = f"{af},ebur128=framelog=info"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-vn",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )

    silences: list[Interval] = []
    pending_sil_start: float | None = None
    ebur_times: list[float] = []
    ebur_lufs: list[float] = []
    tail_lines: list[str] = []

    assert proc.stderr is not None
    for line in proc.stderr:
        if len(tail_lines) >= 30:
            tail_lines.pop(0)
        tail_lines.append(line.rstrip("\n"))

        m_ebur = _EBUR_FRAME_RE.search(line)
        if m_ebur:
            try:
                t_val = float(m_ebur.group(1))
                m_val = float(m_ebur.group(2))
            except ValueError:
                pass
            else:
                ebur_times.append(t_val)
                ebur_lufs.append(m_val)
            continue

        m_ss = _SILENCE_START_RE.search(line)
        if m_ss:
            try:
                pending_sil_start = float(m_ss.group(1))
            except ValueError:
                pass
            continue

        m_se = _SILENCE_END_RE.search(line)
        if m_se:
            try:
                end_t = float(m_se.group(1))
            except ValueError:
                continue
            start_t = pending_sil_start if pending_sil_start is not None else max(0.0, end_t - min_silence_s)
            pending_sil_start = None
            if end_t > start_t:
                silences.append(Interval(start_t, end_t))

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"ffmpeg silencedetect/ebur128 failed ({rc}): " + "\n".join(tail_lines[-10:])
        )

    if pending_sil_start is not None and duration > pending_sil_start:
        silences.append(Interval(pending_sil_start, duration))

    return (
        silences,
        np.asarray(ebur_times, dtype=np.float64),
        np.asarray(ebur_lufs, dtype=np.float32),
    )


def detect_silences_ffmpeg(
    mp3_path: Path | str,
    *,
    noise_db: float = -35.0,
    min_duration: float = 0.25,
    duration: float = 0.0,
) -> list[Interval]:
    """Return silence intervals via FFmpeg silencedetect."""
    silences, _, _ = analyze_silences_and_lufs_ffmpeg(
        mp3_path,
        noise_db=noise_db,
        min_silence_s=min_duration,
        duration=duration,
    )
    return silences


def _segment_spectrum_and_rms(
    samples: np.ndarray,
    *,
    sr: int = 16000,
    n_fft: int = 1024,
    hop: int = 512,
    window: np.ndarray,
    band_masks: list[np.ndarray],
) -> tuple[float, np.ndarray | None]:
    """Return (rms_dbfs, normalized_zero_mean_log_spectrum_16d)."""
    if len(samples) == 0:
        return -90.0, None
    rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    if rms < 1e-6:
        return rms_db, None

    if len(samples) < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: len(samples)] = samples
        frames = padded[None, :]
    else:
        n_frames = 1 + (len(samples) - n_fft) // hop
        starts = np.arange(n_frames) * hop
        idx = starts[:, None] + np.arange(n_fft)[None, :]
        frames = samples[idx]

    windowed = frames * window[None, :]
    power = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    mean_power = power.mean(axis=0)
    band_vals = np.array(
        [float(mean_power[mask].mean()) if np.any(mask) else 0.0 for mask in band_masks],
        dtype=np.float32,
    )
    log_spec = np.log(band_vals + 1e-9)
    log_spec = log_spec - float(log_spec.mean())
    norm = float(np.linalg.norm(log_spec))
    if norm <= 1e-8:
        return rms_db, None
    return rms_db, (log_spec / norm).astype(np.float32)


def extract_spectral_and_energy_features(
    mp3_path: Path | str,
    segments: list[Segment],
    *,
    sr: int = 16000,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Stream mono 16kHz PCM once to compute per-segment RMS dB, energy delta, and spectral shift."""
    n = len(segments)
    if n == 0:
        return [], [], []

    path = Path(mp3_path)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install with: brew install ffmpeg")

    n_fft = 1024
    hop = 512
    hann = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    band_masks = [
        (freqs >= _BAND_EDGES_HZ[b]) & (freqs < _BAND_EDGES_HZ[b + 1])
        for b in range(len(_BAND_EDGES_HZ) - 1)
    ]

    order = sorted(range(n), key=lambda idx: (segments[idx].start, segments[idx].end))
    rms_list: list[float | None] = [None] * n
    spec_vecs: list[np.ndarray | None] = [None] * n

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    buf = np.empty(0, dtype=np.float32)
    buf_start_sample = 0
    chunk_bytes = sr * 4 * 8  # 8 seconds of mono f32le PCM (~512 KB)
    cursor = 0
    eof = False

    try:
        while cursor < n:
            seg_idx = order[cursor]
            seg = segments[seg_idx]
            s_samp = max(0, int(round(seg.start * sr)))
            e_samp = max(s_samp + 1, int(round(seg.end * sr)))

            while not eof and (buf_start_sample + len(buf)) < e_samp:
                raw = proc.stdout.read(chunk_bytes)
                if not raw:
                    eof = True
                    break
                usable = len(raw) - (len(raw) % 4)
                if usable > 0:
                    chunk = np.frombuffer(raw[:usable], dtype=np.float32)
                    buf = np.concatenate((buf, chunk)) if len(buf) else chunk.copy()

            buf_end_sample = buf_start_sample + len(buf)
            if s_samp < buf_end_sample:
                rel_s = max(0, s_samp - buf_start_sample)
                rel_e = min(len(buf), e_samp - buf_start_sample)
                if rel_e > rel_s:
                    rms_db, vec = _segment_spectrum_and_rms(
                        buf[rel_s:rel_e],
                        sr=sr,
                        n_fft=n_fft,
                        hop=hop,
                        window=hann,
                        band_masks=band_masks,
                    )
                    rms_list[seg_idx] = rms_db
                    spec_vecs[seg_idx] = vec
            cursor += 1

            # Drop samples strictly before the earliest remaining segment start.
            if cursor < n:
                next_start = max(0, int(round(segments[order[cursor]].start * sr)))
                trim = next_start - buf_start_sample
                if trim > sr * 4:
                    keep_from = min(trim, len(buf))
                    buf = buf[keep_from:].copy()
                    buf_start_sample += keep_from
    finally:
        if proc.stdout:
            proc.stdout.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            err = stderr_bytes.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(f"ffmpeg PCM decode failed ({rc}): {err}")

    energy_delta: list[float | None] = [None] * n
    raw_cos_dist: list[float | None] = [None] * n

    for i in range(n):
        if i == 0:
            energy_delta[i] = 0.0 if rms_list[i] is not None else None
            continue
        if rms_list[i] is not None and rms_list[i - 1] is not None:
            energy_delta[i] = float(rms_list[i] - rms_list[i - 1])
        cur_vec = spec_vecs[i]
        if cur_vec is not None:
            prev_vecs = [spec_vecs[j] for j in range(max(0, i - 3), i) if spec_vecs[j] is not None]
            if prev_vecs:
                mean_prev = np.mean(np.stack(prev_vecs, axis=0), axis=0)
                pnorm = float(np.linalg.norm(mean_prev))
                if pnorm > 1e-8:
                    mean_prev = mean_prev / pnorm
                    cos_sim = float(np.clip(np.dot(cur_vec, mean_prev), -1.0, 1.0))
                    raw_cos_dist[i] = 1.0 - cos_sim

    valid_dists = [d for d in raw_cos_dist if d is not None]
    spectral_shift: list[float | None] = [None] * n
    if len(valid_dists) >= 3:
        arr = np.asarray(valid_dists, dtype=np.float64)
        mu = float(arr.mean())
        sigma = max(float(arr.std()), 1e-4)
        for i, d in enumerate(raw_cos_dist):
            if d is not None:
                spectral_shift[i] = (d - mu) / sigma
    elif valid_dists:
        for i, d in enumerate(raw_cos_dist):
            if d is not None:
                spectral_shift[i] = d * 3.0

    return rms_list, energy_delta, spectral_shift


def _adjacent_silences(
    seg: Segment,
    silences: list[Interval],
    *,
    tolerance: float = 0.35,
) -> tuple[float, float]:
    """Return (pre_silence_s, post_silence_s) immediately adjacent to seg."""
    pre = 0.0
    post = 0.0
    for g in silences:
        # Silence ended right around seg.start (or overlapped slightly into seg.start).
        if g.start <= seg.start + tolerance and abs(g.end - seg.start) <= tolerance:
            pre = max(pre, g.duration)
        elif g.end <= seg.start and (seg.start - g.end) <= tolerance:
            pre = max(pre, g.duration)
        # Silence started right around seg.end.
        if abs(g.start - seg.end) <= tolerance and g.end >= seg.end - tolerance:
            post = max(post, g.duration)
        elif g.start >= seg.end and (g.start - seg.end) <= tolerance:
            post = max(post, g.duration)
    return pre, post


def annotate_audio_cues(
    mp3_path: Path | str,
    transcript: Transcript,
    *,
    noise_db: float = -35.0,
    min_silence_s: float = 0.25,
) -> Transcript:
    """Populate acoustic cues on all segments of `transcript` in-place and return it."""
    path = Path(mp3_path)
    t0 = time.monotonic()

    silences, ebur_times, ebur_m = analyze_silences_and_lufs_ffmpeg(
        path,
        noise_db=noise_db,
        min_silence_s=min_silence_s,
        duration=transcript.duration,
    )
    transcript.silence_gaps = silences

    valid_ep_lufs = ebur_m[ebur_m > -70.0] if len(ebur_m) else np.empty(0, dtype=np.float32)
    ep_median_lufs: float | None = (
        float(np.median(valid_ep_lufs)) if len(valid_ep_lufs) else None
    )
    transcript.episode_median_lufs = ep_median_lufs

    rms_list, energy_delta, spectral_shift = extract_spectral_and_energy_features(
        path, transcript.segments
    )

    for idx, seg in enumerate(transcript.segments):
        if len(ebur_times):
            mask = (ebur_times >= seg.start) & (ebur_times <= seg.end + 0.15)
            vals = ebur_m[mask]
            active = vals[vals > -70.0]
            if len(active):
                seg.lufs = float(np.median(active))
            else:
                mid = 0.5 * (seg.start + seg.end)
                nearest_idx = int(np.argmin(np.abs(ebur_times - mid)))
                if ebur_m[nearest_idx] > -70.0:
                    seg.lufs = float(ebur_m[nearest_idx])
                elif len(vals):
                    seg.lufs = float(np.median(vals))
            if seg.lufs is not None and ep_median_lufs is not None:
                seg.lufs_delta = seg.lufs - ep_median_lufs

        pre_s, post_s = _adjacent_silences(seg, silences)
        seg.pre_silence_s = pre_s
        seg.post_silence_s = post_s
        seg.rms_db = rms_list[idx]
        seg.energy_delta_db = energy_delta[idx]
        seg.spectral_shift = spectral_shift[idx]

    transcript.cues_seconds = time.monotonic() - t0
    logger.info(
        "Audio cues extracted in %.2fs (%d silences, median LUFS=%s)",
        transcript.cues_seconds,
        len(silences),
        f"{ep_median_lufs:.1f}" if ep_median_lufs is not None else "n/a",
    )
    return transcript


def annotate_silences_only(
    mp3_path: Path | str,
    transcript: Transcript,
    *,
    noise_db: float = -35.0,
    min_silence_s: float = 0.25,
) -> Transcript:
    """Fast cue pass: extract only FFmpeg silence gaps for gap markers & boundary snapping."""
    path = Path(mp3_path)
    t0 = time.monotonic()
    silences, _, _ = analyze_silences_and_lufs_ffmpeg(
        path,
        noise_db=noise_db,
        min_silence_s=min_silence_s,
        duration=transcript.duration,
        include_lufs=False,
    )
    transcript.silence_gaps = silences
    for seg in transcript.segments:
        pre_s, post_s = _adjacent_silences(seg, silences)
        seg.pre_silence_s = pre_s
        seg.post_silence_s = post_s
    transcript.cues_seconds = time.monotonic() - t0
    logger.info(
        "Silence gaps extracted in %.2fs (%d silences)",
        transcript.cues_seconds,
        len(silences),
    )
    return transcript


def format_segment_line(
    seg: Segment,
    *,
    segment_scores: dict[int, float] | None = None,
    lufs_delta_threshold: float = 1.5,
) -> str:
    """Format one cue-annotated transcript line in a token-compact layout."""
    meta = [f"S{seg.id:04d} {_fmt_ts(seg.start)}"]
    if seg.lufs is not None:
        if seg.lufs_delta is None:
            meta.append(f"LUFS:{seg.lufs:.1f}")
        elif abs(seg.lufs_delta) >= lufs_delta_threshold:
            meta.append(f"LUFS:{seg.lufs:.1f}({seg.lufs_delta:+.1f}dB)")
    if seg.pre_silence_s >= 0.30:
        meta.append(f"pre_sil:{seg.pre_silence_s:.1f}s")
    if seg.post_silence_s >= 0.30:
        meta.append(f"post_sil:{seg.post_silence_s:.1f}s")
    if seg.energy_delta_db is not None and abs(seg.energy_delta_db) >= 3.0:
        meta.append(f"dE:{seg.energy_delta_db:+.1f}dB")
    if seg.spectral_shift is not None and seg.spectral_shift >= 1.5:
        meta.append("shift:HIGH")
    if segment_scores is not None and seg.id in segment_scores:
        meta.append(f"p_ad:{segment_scores[seg.id]:.2f}")
    return f"[{' '.join(meta)}] {seg.text}"


def format_annotated_transcript(
    transcript: Transcript,
    *,
    seg_slice: tuple[int, int] | None = None,
    include_legend: bool = True,
    segment_scores: dict[int, float] | None = None,
) -> str:
    """Format segments into a compact cue-annotated transcript with segment IDs."""
    segs = transcript.segments
    if seg_slice is not None:
        lo, hi = seg_slice
        segs = segs[max(0, lo) : min(len(segs), hi)]

    lines: list[str] = []
    if include_legend:
        ep_lufs = (
            f"{transcript.episode_median_lufs:.1f} LUFS"
            if transcript.episode_median_lufs is not None
            else "n/a"
        )
        lines.append(
            f"# Episode duration: {_fmt_ts(transcript.duration)} | Median loudness: {ep_lufs} | "
            f"Segments: {len(transcript.segments)}"
        )
        lines.append(
            "# Format: [S#### HH:MM:SS <cues>] text "
            "(notable cues only: LUFS:<val>(<delta>dB) if |delta|>=1.5dB, pre_sil/post_sil>=0.3s, dE>=3dB, shift:HIGH)"
        )
        lines.append("")

    for seg in segs:
        lines.append(format_segment_line(seg, segment_scores=segment_scores))

    return "\n".join(lines)


def format_bare_transcript(
    transcript: Transcript,
    *,
    seg_slice: tuple[int, int] | None = None,
    gap_threshold_s: float = 1.5,
) -> str:
    """Format segments as ultra-compact `id: text` lines plus `[gap Xs]` markers for big pauses."""
    segs = transcript.segments
    if seg_slice is not None:
        lo, hi = seg_slice
        segs = segs[max(0, lo) : min(len(segs), hi)]

    lines: list[str] = []
    prev_end: float | None = None
    for seg in segs:
        inter_gap = (seg.start - prev_end) if prev_end is not None else 0.0
        big_gap = max(inter_gap, float(seg.pre_silence_s or 0.0))
        if big_gap >= gap_threshold_s:
            lines.append(f"[gap {big_gap:.1f}s]")
        lines.append(f"{seg.id}: {seg.text}")
        prev_end = seg.end

    return "\n".join(lines)
