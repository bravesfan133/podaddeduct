from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import feedparser
import httpx

from .config import settings
from .cut import cut_and_normalize, find_ffmpeg, measure_loudnorm_stats
from .decode import probe_duration
from .detectors import (
    AdSpan,
    DetectionContext,
    DetectionReport,
    Transcript,
    canonical_backend_name,
    create_detector,
)
from .download import complete_marker_for, download_file
from .intervals import Interval, merge_intervals
from .transcribe import (
    DEFAULT_MLX_WHISPER_MODEL,
    DEFAULT_PARAKEET_MODEL,
    DEFAULT_STT_ENGINE,
    STT_ENGINES,
    load_or_build_annotated_transcript,
    resolve_stt_model,
)

logger = logging.getLogger("podaddeduct.benchmark")

_APPLE_ID_RE = re.compile(r"/id(\d+)")


def _fmt_hms(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _slugify(text: str, fallback: str = "episode") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:72] or fallback


def parse_apple_podcasts_url(url: str) -> tuple[str, str | None]:
    """Extract (podcast_id, episode_id) from an Apple Podcasts URL."""
    parsed = urlparse(url)
    if "podcasts.apple.com" not in (parsed.netloc or "").lower():
        raise ValueError(f"Not an Apple Podcasts URL: {url}")
    m = _APPLE_ID_RE.search(parsed.path)
    if not m:
        raise ValueError(f"Could not find podcast id in Apple Podcasts URL: {url}")
    podcast_id = m.group(1)
    qs = parse_qs(parsed.query)
    episode_ids = qs.get("i") or []
    episode_id = episode_ids[0].strip() if episode_ids and episode_ids[0].strip() else None
    return podcast_id, episode_id


def resolve_apple_podcasts_episode(url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """Resolve an Apple Podcasts episode (or show) URL to its audio enclosure URL and title."""
    podcast_id, episode_id = parse_apple_podcasts_url(url)
    lookup_url = "https://itunes.apple.com/lookup"
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": settings.user_agent},
    ) as client:
        resp = client.get(
            lookup_url,
            params={"id": podcast_id, "entity": "podcastEpisode", "limit": 200},
        )
        resp.raise_for_status()
        data = resp.json()

        results = data.get("results") or []
        show_info: dict[str, Any] = {}
        ep_info: dict[str, Any] | None = None
        for row in results:
            if row.get("wrapperType") == "track" and not show_info:
                show_info = row
            elif row.get("wrapperType") == "podcastEpisode":
                if episode_id is None and ep_info is None:
                    ep_info = row
                elif episode_id is not None and str(row.get("trackId")) == str(episode_id):
                    ep_info = row
                    break

        feed_url = str(
            (ep_info or {}).get("feedUrl") or show_info.get("feedUrl") or ""
        ).strip()
        podcast_title = str(
            show_info.get("collectionName")
            or show_info.get("trackName")
            or (ep_info or {}).get("collectionName")
            or f"podcast-{podcast_id}"
        )

        if ep_info and ep_info.get("episodeUrl"):
            return {
                "podcast_id": podcast_id,
                "episode_id": str(ep_info.get("trackId") or episode_id or ""),
                "podcast_title": podcast_title,
                "episode_title": str(ep_info.get("trackName") or "Episode"),
                "audio_url": str(ep_info["episodeUrl"]),
                "feed_url": feed_url,
            }

        # Fallback: inspect upstream RSS feed if episode isn't in top-200 iTunes lookup.
        if feed_url:
            rss_resp = client.get(feed_url)
            rss_resp.raise_for_status()
            parsed = feedparser.parse(rss_resp.content)
            for entry in parsed.entries:
                enc_url = None
                for enc in getattr(entry, "enclosures", None) or []:
                    enc_url = enc.get("href") or enc.get("url")
                    if enc_url:
                        break
                if not enc_url:
                    continue
                if episode_id is None:
                    return {
                        "podcast_id": podcast_id,
                        "episode_id": "",
                        "podcast_title": podcast_title,
                        "episode_title": str(getattr(entry, "title", None) or "Episode"),
                        "audio_url": str(enc_url),
                        "feed_url": feed_url,
                    }
                guid = str(getattr(entry, "id", "") or "")
                link = str(getattr(entry, "link", "") or "")
                if episode_id in guid or episode_id in link:
                    return {
                        "podcast_id": podcast_id,
                        "episode_id": episode_id,
                        "podcast_title": podcast_title,
                        "episode_title": str(getattr(entry, "title", None) or "Episode"),
                        "audio_url": str(enc_url),
                        "feed_url": feed_url,
                    }

    raise RuntimeError(
        f"Could not resolve audio enclosure URL for Apple Podcasts link: {url}"
    )


def resolve_audio_target(
    target: str,
    *,
    audio_dir: Path,
) -> tuple[Path, str, dict[str, Any]]:
    """Resolve a local path, direct audio URL, or Apple Podcasts URL to a local audio file."""
    raw = (target or "").strip()
    local = Path(raw).expanduser()
    if local.exists():
        return local.resolve(), local.stem, {"source": "local", "title": local.stem}

    if not raw.lower().startswith(("http://", "https://")):
        raise FileNotFoundError(f"Audio target not found: {target}")

    audio_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any]
    if "podcasts.apple.com" in urlparse(raw).netloc.lower():
        meta = resolve_apple_podcasts_episode(raw)
        audio_url = meta["audio_url"]
        title = f"{meta.get('podcast_title', '')} - {meta.get('episode_title', '')}".strip(" -")
        ep_suffix = meta.get("episode_id") or hashlib.sha1(audio_url.encode()).hexdigest()[:10]
        slug = _slugify(f"{meta.get('episode_title', 'episode')}-{ep_suffix}")
    else:
        audio_url = raw
        url_path = Path(urlparse(raw).path)
        title = url_path.stem or "episode"
        slug = _slugify(f"{title}-{hashlib.sha1(raw.encode()).hexdigest()[:8]}")
        meta = {"source": "url", "audio_url": audio_url, "episode_title": title}

    ext = Path(urlparse(audio_url).path).suffix.lower()
    if ext not in {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus"}:
        ext = ".mp3"
    dest = audio_dir / f"{slug}{ext}"

    if dest.exists() and complete_marker_for(dest).exists():
        logger.info("Using cached downloaded audio %s", dest)
        return dest, slug, {**meta, "title": title}

    logger.info("Downloading %s -> %s", audio_url, dest)
    asyncio.run(download_file(audio_url, dest))
    return dest, slug, {**meta, "title": title}


def interval_overlap_metrics(
    spans_a: list[AdSpan],
    spans_b: list[AdSpan],
) -> dict[str, float]:
    """Compute intersection, union, and IoU between two span sets."""
    ints_a = merge_intervals([s.to_interval() for s in spans_a if s.duration > 0], gap=0.0)
    ints_b = merge_intervals([s.to_interval() for s in spans_b if s.duration > 0], gap=0.0)
    dur_a = sum(i.duration for i in ints_a)
    dur_b = sum(i.duration for i in ints_b)
    if dur_a == 0.0 and dur_b == 0.0:
        return {"overlap_s": 0.0, "union_s": 0.0, "iou": 1.0}

    overlap = 0.0
    ia, ib = 0, 0
    while ia < len(ints_a) and ib < len(ints_b):
        a, b = ints_a[ia], ints_b[ib]
        lo = max(a.start, b.start)
        hi = min(a.end, b.end)
        if hi > lo:
            overlap += hi - lo
        if a.end <= b.end:
            ia += 1
        else:
            ib += 1

    union = max(0.0, dur_a + dur_b - overlap)
    iou = (overlap / union) if union > 0 else 0.0
    return {
        "overlap_s": round(overlap, 3),
        "union_s": round(union, 3),
        "iou": round(iou, 4),
    }


def _find_disagreements(
    reports: list[DetectionReport],
    *,
    transcript: Transcript | None,
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Find spans where one successful backend disagrees with another."""
    ok_reports = [r for r in reports if not r.error]
    if len(ok_reports) < 2:
        return []

    disagreements: list[dict[str, Any]] = []
    for r in ok_reports:
        for idx, sp in enumerate(r.spans):
            missing_in: list[str] = []
            low_iou_with: list[str] = []
            for other in ok_reports:
                if other.backend == r.backend:
                    continue
                best_iou = 0.0
                for osp in other.spans:
                    inter = max(0.0, min(sp.end, osp.end) - max(sp.start, osp.start))
                    if inter > 0:
                        uni = max(sp.end, osp.end) - min(sp.start, osp.start)
                        best_iou = max(best_iou, inter / uni if uni > 0 else 0.0)
                if best_iou == 0.0:
                    missing_in.append(other.backend)
                elif best_iou < iou_threshold:
                    low_iou_with.append(f"{other.backend} (IoU={best_iou:.0%})")
            if missing_in or low_iou_with:
                snippet = (
                    transcript.text_for_span(sp.start, sp.end, context_segments=1)
                    if transcript is not None
                    else ""
                )
                disagreements.append(
                    {
                        "backend": r.backend,
                        "span_index": idx + 1,
                        "start": sp.start,
                        "end": sp.end,
                        "duration": sp.duration,
                        "confidence": sp.confidence,
                        "reason": sp.reason,
                        "missing_in": missing_in,
                        "low_iou_with": low_iou_with,
                        "transcript": snippet,
                    }
                )
    return disagreements


def run_benchmark(
    audio_path: Path | str,
    *,
    backends: list[str],
    stt_engine: str = DEFAULT_STT_ENGINE,
    whisper_model: str | None = None,
    adtagger_whisper_model: str = "small.en",
    adtagger_strip: str = "sponsor",
    thinking_level: str = "LOW",
    service_tier: str = "flex",
    prompt_format: str = "bare",
    lightweight_cues: bool = False,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    adstrip_bin: str | Path | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run requested backends on `audio_path` and assemble structured comparison data."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(path)

    resolved_model = resolve_stt_model(stt_engine, whisper_model)

    canon_backends: list[str] = []
    for b in backends:
        c = canonical_backend_name(b)
        if c not in canon_backends:
            canon_backends.append(c)

    # Run `decisions` before `decisions+hydrogen` so the hybrid detector reuses B's report.
    if "decisions" in canon_backends and "decisions+hydrogen" in canon_backends:
        canon_backends.remove("decisions+hydrogen")
        canon_backends.append("decisions+hydrogen")

    duration = probe_duration(path)
    ctx = DetectionContext(
        cache_dir=cache_dir or (settings.data_dir / "bench_cache"),
        use_cache=use_cache,
        stt_engine=stt_engine,
        whisper_model=resolved_model,
    )

    needs_transcript = any(
        b in {"decisions", "hydrogen", "decisions+hydrogen"} or b.startswith("llm:")
        for b in canon_backends
    )
    use_lightweight = bool(
        (lightweight_cues or prompt_format == "bare")
        and "decisions" not in canon_backends
        and "decisions+hydrogen" not in canon_backends
    )
    if needs_transcript:
        ctx.transcript = load_or_build_annotated_transcript(
            path,
            engine=stt_engine,
            model=resolved_model,
            cache_dir=ctx.cache_dir,
            use_cache=use_cache,
            lightweight_cues=use_lightweight,
        )
        if duration <= 0:
            duration = ctx.transcript.duration

    reports: list[DetectionReport] = []
    for bname in canon_backends:
        kwargs: dict[str, Any] = {}
        if bname == "adtagger":
            kwargs = {
                "adstrip_bin": adstrip_bin,
                "strip": adtagger_strip,
                "whisper_model": adtagger_whisper_model,
            }
        elif bname == "decisions":
            kwargs = {
                "api_key": api_key,
                "stt_engine": stt_engine,
                "whisper_model": resolved_model,
            }
        elif bname == "hydrogen" or bname.startswith("llm:"):
            kwargs = {
                "api_key": api_key,
                "stt_engine": stt_engine,
                "whisper_model": resolved_model,
                "thinking_level": thinking_level,
                "service_tier": service_tier,
                "prompt_format": prompt_format,
                "lightweight_cues": use_lightweight,
            }
        elif bname == "decisions+hydrogen":
            kwargs = {
                "api_key": api_key,
                "stt_engine": stt_engine,
                "whisper_model": resolved_model,
                "thinking_level": thinking_level,
                "service_tier": service_tier,
                "prompt_format": prompt_format,
            }

        detector = create_detector(bname, **kwargs)
        try:
            rep = detector.detect_with_report(path, context=ctx)
        except Exception as exc:
            logger.exception("Backend %s failed", bname)
            rep = DetectionReport(
                backend=bname,
                spans=[],
                runtime_seconds=0.0,
                error=str(exc),
            )
        reports.append(rep)

    ok_reports = [r for r in reports if not r.error]
    agreement: dict[str, dict[str, dict[str, float]]] = {}
    for ra in ok_reports:
        agreement[ra.backend] = {}
        for rb in ok_reports:
            agreement[ra.backend][rb.backend] = interval_overlap_metrics(ra.spans, rb.spans)

    disagreements = _find_disagreements(reports, transcript=ctx.transcript)

    return {
        "audio_path": str(path),
        "duration": duration,
        "transcript": ctx.transcript,
        "reports": reports,
        "agreement": agreement,
        "disagreements": disagreements,
    }


_BACKEND_DISPLAY_ORDER = ("adtagger", "decisions", "hydrogen", "decisions+hydrogen")


def load_reports_from_json(report_path: Path | str) -> list[DetectionReport]:
    """Load successful DetectionReport entries from a previously saved report.json."""
    path = Path(report_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[DetectionReport] = []
    for item in data.get("reports") or []:
        if not isinstance(item, dict):
            continue
        rep = DetectionReport.from_dict(item)
        if rep.backend and not rep.error:
            out.append(rep)
    return out


def merge_benchmark_reports(
    bench: dict[str, Any],
    extra_reports: list[DetectionReport],
) -> dict[str, Any]:
    """Merge non-overlapping saved reports into `bench` and recompute agreement/disagreements."""
    existing_by_name = {r.backend: r for r in bench["reports"]}
    for rep in extra_reports:
        if rep.backend not in existing_by_name:
            existing_by_name[rep.backend] = rep

    ordered_names = [b for b in _BACKEND_DISPLAY_ORDER if b in existing_by_name]
    for b in existing_by_name:
        if b not in ordered_names:
            ordered_names.append(b)

    reports = [existing_by_name[b] for b in ordered_names]
    ok_reports = [r for r in reports if not r.error]
    agreement: dict[str, dict[str, dict[str, float]]] = {}
    for ra in ok_reports:
        agreement[ra.backend] = {}
        for rb in ok_reports:
            agreement[ra.backend][rb.backend] = interval_overlap_metrics(ra.spans, rb.spans)

    disagreements = _find_disagreements(reports, transcript=bench.get("transcript"))
    return {
        **bench,
        "reports": reports,
        "agreement": agreement,
        "disagreements": disagreements,
    }


def build_comparison_markdown(
    bench: dict[str, Any],
    *,
    title: str | None = None,
    cut_results: list[dict[str, Any]] | None = None,
) -> str:
    """Format a readable side-by-side benchmark comparison report in Markdown."""
    duration = float(bench.get("duration") or 0.0)
    transcript: Transcript | None = bench.get("transcript")
    reports: list[DetectionReport] = bench["reports"]
    agreement: dict[str, dict[str, dict[str, float]]] = bench.get("agreement") or {}
    disagreements: list[dict[str, Any]] = bench.get("disagreements") or []

    lines: list[str] = []
    ep_title = title or Path(bench["audio_path"]).name
    lines.append(f"# Podcast Ad-Detection Benchmark: {ep_title}")
    lines.append("")
    lines.append(f"- **Audio:** `{bench['audio_path']}`")
    lines.append(f"- **Duration:** `{_fmt_hms(duration)}` ({duration:.1f}s)")
    if transcript is not None:
        med = (
            f"{transcript.episode_median_lufs:.1f} LUFS"
            if transcript.episode_median_lufs is not None
            else "n/a"
        )
        lines.append(
            f"- **Shared Transcript (`{transcript.model}`):** {len(transcript.segments)} segments, "
            f"{len(transcript.silence_gaps)} silence gaps, median loudness `{med}` "
            f"(transcribe {transcript.transcribe_seconds:.1f}s + cues {transcript.cues_seconds:.1f}s)"
        )
    lines.append("")

    # Summary comparison table.
    lines.append("## Side-by-Side Summary")
    lines.append("")
    lines.append(
        "| Backend | Model | Spans | Ad Time | % Cut | Runtime | Inference | Tokens (In / Out) | Est. Cost | Status |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in reports:
        if r.error:
            lines.append(
                f"| `{r.backend}` | `{r.model or '-'}` | - | - | - | - | - | - | - | ERROR: {r.error[:120]} |"
            )
            continue
        ad_s = r.total_ad_seconds
        pct = (100.0 * ad_s / duration) if duration > 0 else 0.0
        tok = f"{r.input_tokens:,} / {r.output_tokens:,}" if (r.input_tokens or r.output_tokens) else "0 / 0"
        lines.append(
            f"| `{r.backend}` | `{r.model}` | {len(r.spans)} | `{_fmt_hms(ad_s)}` ({ad_s:.1f}s) "
            f"| {pct:.1f}% | {r.runtime_seconds:.1f}s | {r.inference_seconds:.1f}s "
            f"| {tok} | ${r.estimated_cost_usd:.5f} | OK |"
        )
    lines.append("")

    # Pairwise IoU agreement matrix.
    if len(agreement) >= 2:
        lines.append("## Pairwise Agreement (IoU % / Overlap)")
        lines.append("")
        names = list(agreement.keys())
        lines.append("| Backend | " + " | ".join(f"`{n}`" for n in names) + " |")
        lines.append("|---|" + "|".join("---:" for _ in names) + "|")
        for a in names:
            cells = []
            for b in names:
                m = agreement[a][b]
                cells.append(f"{m['iou'] * 100:.0f}% ({m['overlap_s']:.0f}s)")
            lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Detailed spans + cut transcripts per backend.
    for r in reports:
        lines.append(f"## Backend: `{r.backend}`")
        lines.append("")
        if r.error:
            lines.append(f"> Failed: `{r.error}`")
            lines.append("")
            continue
        if not r.spans:
            lines.append("_No ad spans detected._")
            lines.append("")
        else:
            lines.append("| # | Start - End | Dur | Conf | Type | Sponsor / Reason |")
            lines.append("|---:|---|---:|---:|---|---|")
            for idx, sp in enumerate(r.spans, start=1):
                label = sp.sponsor or sp.reason or "-"
                if sp.borderline:
                    label = f"[borderline] {label}"
                if sp.tie_broken_by:
                    label = f"[tie-broken] {label}"
                lines.append(
                    f"| {idx} | `{_fmt_hms(sp.start)} - {_fmt_hms(sp.end)}` "
                    f"| {sp.duration:.1f}s | {sp.confidence:.2f} | `{sp.ad_type}` | {label} |"
                )
            lines.append("")

            if transcript is not None:
                lines.append(f"### Cut Transcripts (`{r.backend}`)")
                lines.append("")
                for idx, sp in enumerate(r.spans, start=1):
                    lines.append(
                        f"**Span {idx}: `{_fmt_hms(sp.start)} - {_fmt_hms(sp.end)}` ({sp.duration:.1f}s, conf={sp.confidence:.2f})**"
                    )
                    snippet = transcript.text_for_span(sp.start, sp.end, context_segments=1)
                    lines.append("```text")
                    lines.append(snippet or "(no overlapping transcript text)")
                    lines.append("```")
                    lines.append("")

        if r.candidates:
            lines.append(f"### Near-Miss / Candidate Stretches (`{r.backend}`)")
            lines.append("")
            for cand in r.candidates:
                lines.append(
                    f"- `{_fmt_hms(cand.start)} - {_fmt_hms(cand.end)}` ({cand.duration:.1f}s, conf={cand.confidence:.2f}): {cand.reason}"
                )
            lines.append("")

    # Disagreement QA section.
    if disagreements:
        lines.append("## Disagreements Between Backends (QA Focus)")
        lines.append("")
        for d in disagreements:
            notes = []
            if d["missing_in"]:
                notes.append("missed by: " + ", ".join(d["missing_in"]))
            if d["low_iou_with"]:
                notes.append("partial overlap: " + ", ".join(d["low_iou_with"]))
            lines.append(
                f"- **`{d['backend']}` #{d['span_index']} `{_fmt_hms(d['start'])} - {_fmt_hms(d['end'])}` "
                f"({d['duration']:.1f}s, conf={d['confidence']:.2f})** — {'; '.join(notes)}"
            )
            if d["transcript"]:
                lines.append("```text")
                lines.append(d["transcript"])
                lines.append("```")
        lines.append("")

    if cut_results:
        lines.append("## Cut & Loudnorm Output Files")
        lines.append("")
        lines.append("| Backend | Output Path | Duration | Size | Post-Cut LUFS |")
        lines.append("|---|---|---:|---:|---:|")
        for cr in cut_results:
            lufs = f"{cr['measured_lufs']:.1f} LUFS" if cr.get("measured_lufs") is not None else "n/a"
            lines.append(
                f"| `{cr['backend']}` | `{cr['output_path']}` | `{_fmt_hms(cr['duration'])}` "
                f"| {cr['size_mb']:.1f} MB | {lufs} |"
            )
        lines.append("")

    return "\n".join(lines)


def build_comparison_json(
    bench: dict[str, Any],
    *,
    title: str | None = None,
    cut_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    transcript: Transcript | None = bench.get("transcript")
    return {
        "title": title or Path(bench["audio_path"]).name,
        "audio_path": bench["audio_path"],
        "duration": round(float(bench.get("duration") or 0.0), 3),
        "transcript_summary": (
            {
                "model": transcript.model,
                "segments": len(transcript.segments),
                "silence_gaps": len(transcript.silence_gaps),
                "episode_median_lufs": transcript.episode_median_lufs,
                "transcribe_seconds": round(transcript.transcribe_seconds, 3),
                "cues_seconds": round(transcript.cues_seconds, 3),
            }
            if transcript is not None
            else None
        ),
        "reports": [r.to_dict() for r in bench["reports"]],
        "agreement": bench.get("agreement") or {},
        "disagreements": bench.get("disagreements") or [],
        "cut_results": cut_results or [],
    }


_EBUR128_SUMMARY_I_RE = re.compile(
    r"Integrated loudness:\s*\n\s*I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS"
)


def _measure_file_lufs(path: Path, duration: float = 0.0) -> float | None:
    """Measure integrated EBU R128 loudness (LUFS) quickly via FFmpeg ebur128."""
    import subprocess

    try:
        ffmpeg = find_ffmpeg()
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostats",
                "-vn",
                "-i",
                str(path),
                "-af",
                "ebur128",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        m = _EBUR128_SUMMARY_I_RE.search(proc.stderr or "")
        if m:
            return float(m.group(1))
        dur = duration if duration > 0 else probe_duration(path)
        if dur <= 0:
            return None
        stats = measure_loudnorm_stats(
            ffmpeg,
            path,
            [Interval(0.0, dur)],
            crossfade_ms=0.0,
            duration=dur,
        )
        if stats is not None:
            return stats["input_i"]
    except Exception as exc:
        logger.warning("Could not measure post-cut LUFS for %s: %s", path, exc)
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podaddeduct-bench",
        description="Benchmark podcast ad-detection backends side-by-side on local or Apple Podcasts audio.",
    )
    parser.add_argument(
        "target",
        help="Path to local MP3/audio file, direct audio URL, or Apple Podcasts episode URL.",
    )
    parser.add_argument(
        "--backends",
        default="a,b,c,bc",
        help="Comma-separated backends to run: a (adtagger), b (decisions), c (hydrogen), bc (decisions+hydrogen). Default: a,b,c,bc",
    )
    parser.add_argument(
        "--stt-engine",
        default=DEFAULT_STT_ENGINE,
        choices=list(STT_ENGINES),
        help=(
            f"Local Apple Silicon STT engine for Backends B/C. Default: {DEFAULT_STT_ENGINE} "
            f"(~10x faster than mlx-whisper)."
        ),
    )
    parser.add_argument(
        "--stt-model",
        "--whisper-model",
        dest="stt_model",
        default=None,
        help=(
            f"STT model ID for Backends B/C. Defaults to {DEFAULT_PARAKEET_MODEL} for parakeet "
            f"or {DEFAULT_MLX_WHISPER_MODEL} for mlx-whisper."
        ),
    )
    parser.add_argument(
        "--adtagger-whisper-model",
        default="small.en",
        help="Whisper model passed to Backend A (`adstrip --whisper-model`). Default: small.en",
    )
    parser.add_argument(
        "--adtagger-strip",
        default="sponsor",
        help="Types to cut for Backend A (`adstrip --strip`). Default: sponsor",
    )
    parser.add_argument(
        "--thinking-level",
        default="LOW",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"],
        help="Gemini LLM thinking level. Default: LOW",
    )
    parser.add_argument(
        "--service-tier",
        default="flex",
        choices=["flex", "standard"],
        help="Gemini API service tier (flex = 50%% discount). Default: flex",
    )
    parser.add_argument(
        "--prompt-format",
        default="bare",
        choices=["bare", "cues"],
        help="Transcript format sent to LLM detector: bare (`id: text` + gap markers, ~54%% fewer tokens) or cues. Default: bare",
    )
    parser.add_argument(
        "--lightweight-cues",
        action="store_true",
        help="Skip ebur128+FFT acoustic extraction and extract FFmpeg silences only (auto-enabled with --prompt-format bare unless decisions is run).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Re-run mlx-whisper + acoustic cues instead of reusing cached transcript JSON.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for cached annotated transcripts (default: data/bench_cache).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory for downloaded episode MP3s (default: data/bench_audio).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for report.md, report.json, and cleaned MP3s (default: bench_results/<slug>).",
    )
    parser.add_argument(
        "--cut",
        action="store_true",
        help="Cut and loudness-normalize the audio after detection.",
    )
    parser.add_argument(
        "--cut-backend",
        default=None,
        help="Backend whose spans to cut (`a`, `b`, `c`, `bc`, or `all`). Defaults to `bc` if run, else first successful backend.",
    )
    parser.add_argument(
        "--crossfade-ms",
        type=float,
        default=150.0,
        help="Crossfade duration in ms at cut splice points. Default: 150.0",
    )
    parser.add_argument(
        "--no-loudnorm",
        action="store_true",
        help="Disable FFmpeg EBU R128 loudness normalization when cutting.",
    )
    parser.add_argument(
        "--loudnorm-mode",
        default="two-pass",
        choices=["two-pass", "single-pass"],
        help="FFmpeg loudnorm mode when cutting: two-pass (linear, default) or single-pass (faster dynamic).",
    )
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=-16.0,
        help="Target integrated loudness (LUFS) for loudnorm. Default: -16.0",
    )
    parser.add_argument(
        "--bitrate",
        default="128k",
        help="Output MP3 bitrate when cutting. Default: 128k",
    )
    parser.add_argument(
        "--merge-report",
        type=Path,
        default=None,
        help="Optional existing report.json whose non-overridden successful backends (e.g. adtagger baseline) will be merged into this report.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Write only report.json (skip writing report.md).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    audio_dir = args.audio_dir or (settings.data_dir / "bench_audio")
    cache_dir = args.cache_dir or (settings.data_dir / "bench_cache")

    audio_path, slug, meta = resolve_audio_target(args.target, audio_dir=audio_dir)
    out_dir = args.output_dir or (Path("bench_results") / slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend_list = [b.strip() for b in args.backends.split(",") if b.strip()]
    bench = run_benchmark(
        audio_path,
        backends=backend_list,
        stt_engine=args.stt_engine,
        whisper_model=args.stt_model,
        adtagger_whisper_model=args.adtagger_whisper_model,
        adtagger_strip=args.adtagger_strip,
        thinking_level=args.thinking_level,
        service_tier=args.service_tier,
        prompt_format=args.prompt_format,
        lightweight_cues=args.lightweight_cues,
        cache_dir=cache_dir,
        use_cache=not args.no_cache,
    )
    if args.merge_report is not None:
        bench = merge_benchmark_reports(bench, load_reports_from_json(args.merge_report))

    cut_results: list[dict[str, Any]] = []
    if args.cut:
        ok_reports = [r for r in bench["reports"] if not r.error]
        if not ok_reports:
            logger.error("No backend succeeded; skipping --cut")
        else:
            if args.cut_backend and args.cut_backend.strip().lower() == "all":
                to_cut = ok_reports
            elif args.cut_backend:
                raw_cut = args.cut_backend.strip()
                to_cut = [r for r in ok_reports if r.backend.lower() == raw_cut.lower()]
                if not to_cut:
                    try:
                        want_name = canonical_backend_name(raw_cut)
                    except ValueError:
                        want_name = raw_cut
                    to_cut = [r for r in ok_reports if r.backend == want_name]
                    if not to_cut and want_name.startswith("llm:"):
                        det_label = create_detector(want_name, thinking_level=args.thinking_level).name
                        to_cut = [r for r in ok_reports if r.backend == det_label]
                if not to_cut:
                    logger.warning(
                        "Requested --cut-backend '%s' did not succeed; skipping cut.",
                        raw_cut,
                    )
            else:
                preferred = next(
                    (r for r in ok_reports if r.backend == "decisions+hydrogen"),
                    ok_reports[0],
                )
                to_cut = [preferred]

            for rep in to_cut:
                safe_backend = re.sub(r"[^a-zA-Z0-9._-]+", "_", rep.backend.replace("+", "_")).strip("_") or "clean"
                dest = out_dir / f"{slug}.{safe_backend}.clean.mp3"
                cut_and_normalize(
                    audio_path,
                    [s.to_interval() for s in rep.spans],
                    dest,
                    duration=float(bench.get("duration") or 0.0),
                    crossfade_ms=args.crossfade_ms,
                    loudnorm=not args.no_loudnorm,
                    loudnorm_mode=args.loudnorm_mode,
                    target_i=args.target_lufs,
                    bitrate=args.bitrate,
                )
                out_dur = probe_duration(dest)
                size_mb = dest.stat().st_size / (1024.0 * 1024.0)
                measured_lufs = _measure_file_lufs(dest, out_dur)
                cut_results.append(
                    {
                        "backend": rep.backend,
                        "output_path": str(dest),
                        "duration": round(out_dur, 3),
                        "size_mb": round(size_mb, 2),
                        "measured_lufs": round(measured_lufs, 2) if measured_lufs is not None else None,
                    }
                )

    title = meta.get("title") or slug
    json_payload = build_comparison_json(bench, title=title, cut_results=cut_results)
    json_out = out_dir / "report.json"
    json_out.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_text = build_comparison_markdown(bench, title=title, cut_results=cut_results)
    if not args.json_only:
        md_out = out_dir / "report.md"
        md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report: {json_out}")
    if not args.json_only:
        print(f"Saved Markdown report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
