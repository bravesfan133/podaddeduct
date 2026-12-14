from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
from collections import deque
from pathlib import Path

from . import db
from .config import settings
from .cut import all_clean_paths_for, clean_path_for, cut_and_normalize
from .decode import load_mono_pcm, probe_duration
from .detectors import DetectionContext, GeminiHydrogenDetector, escalate_suspicious_windows
from .download import complete_marker_for, download_file
from .intervals import Interval
from .seed import (
    effective_min_ad_seconds,
    evaluate_cut_guards,
    filter_max_duration,
    filter_min_duration,
)
from .stt import transcript_path_for
from .transcribe import load_or_build_annotated_transcript
from .webhook import notify_episode_error, notify_episode_ready

logger = logging.getLogger("podaddeduct.process")

# In-memory view of what the single worker is doing right now, for
# logs/health/episode-page. Shape:
# {"episode_id": int, "stage": str, "started_at": float, "detail": str,
#  "done": int | None, "total": int | None}
_current: dict | None = None

# Rolling ring of recently cleaned episodes for the status card.
_recent_completed: deque[dict] = deque(maxlen=5)

_STAGE_LABELS = {
    "queued": "Waiting",
    "downloading": "Downloading",
    "encoding": "Preparing audio",
    "waiting_groq": "Waiting on Groq",
    "transcribing": "Transcribing (Parakeet)",
    "detecting": "Detecting ads (Gemini)",
    "cutting": "Cutting & normalizing",
    "finishing": "Finishing",
}


def _job_start(episode_id: int) -> None:
    global _current
    _current = {"episode_id": episode_id, "stage": "queued", "started_at": time.monotonic(), "detail": "",
                "done": None, "total": None}


def _job_stage(stage: str, detail: str = "") -> None:
    if _current is not None:
        _current["stage"] = stage
        _current["detail"] = detail
        _current["started_at"] = time.monotonic()
        # Keep progress counters only for stages that report fine-grained progress.
        if stage not in ("detecting", "downloading", "encoding", "waiting_groq"):
            _current["done"] = None
            _current["total"] = None


def _job_elapsed() -> float:
    if not _current:
        return 0.0
    return max(0.0, time.monotonic() - _current["started_at"])


def _job_progress(done: int, total: int) -> None:
    """Record fine-grained progress (e.g. ad-detection chunk i of n)."""
    if _current is not None:
        _current["done"] = done
        _current["total"] = total
        _current["detail"] = f"{done}/{total}"


def _job_done(episode_id: int) -> None:
    global _current
    if _current and _current.get("episode_id") == episode_id:
        _current = None


def _record_completed(episode_id: int) -> None:
    """Push a cleaned episode onto the recent-completions ring."""
    ep = db.get_episode(episode_id)
    if not ep or ep.status not in {"ready", "manual"}:
        return
    feed = db.get_feed(ep.feed_id)
    ranges = db.get_ad_ranges(ep)
    saved = round(sum(max(0.0, r["end"] - r["start"]) for r in ranges), 1) if ranges else 0.0
    _recent_completed.appendleft(
        {
            "episode_id": ep.id,
            "title": ep.title or f"Episode {ep.id}",
            "feed_title": (feed.title or feed.slug) if feed else "",
            "feed_slug": feed.slug if feed else "",
            "ads": len(ranges),
            "saved_seconds": saved,
            "completed_at": time.time(),
        }
    )


def describe_job(job: dict | None = None) -> str:
    """One plain line for the episode page, e.g. 'Downloading… 45/210 MB'."""
    job = job if job is not None else _current
    if not job:
        return ""
    stage = job.get("stage") or ""
    detail = job.get("detail") or ""
    if stage == "queued":
        return "Waiting in line…"
    if stage == "downloading":
        return f"Downloading… {detail}" if detail else "Downloading…"
    if stage == "encoding":
        return f"Preparing audio… {detail}".rstrip() if detail else "Preparing audio…"
    if stage == "waiting_groq":
        return f"Waiting on Groq… {detail}".rstrip() if detail else "Waiting on Groq…"
    if stage == "transcribing":
        return f"Transcribing with Parakeet… {detail}".rstrip() if detail else "Transcribing with Parakeet…"
    if stage == "detecting":
        return "Detecting ads with Gemini…"
    if stage == "cutting":
        return "Cutting & normalizing MP3…"
    if stage == "finishing":
        return "Almost done…"
    return "Working…"


def stage_label(stage: str | None) -> str:
    """Short badge text for the status card."""
    if not stage:
        return ""
    return _STAGE_LABELS.get(stage, "Working")


def queue_position(episode_id: int) -> int | None:
    """1-based position among waiting jobs, or None if not queued."""
    q = _queue
    if q is None:
        return None
    try:
        waiting = sorted(q._queue)
    except Exception:
        return None
    for i, (_, _, eid) in enumerate(waiting):
        if eid == episode_id:
            return i + 1
    return None


def _waiting_ids() -> list[int]:
    q = _queue
    if q is None:
        return []
    try:
        return [eid for _, _, eid in sorted(q._queue)]
    except Exception:
        return []


def _episode_meta(episode_id: int) -> dict:
    ep = db.get_episode(episode_id)
    if not ep:
        return {
            "episode_id": episode_id,
            "title": f"Episode {episode_id}",
            "feed_title": "",
            "feed_slug": "",
            "feed_id": None,
        }
    feed = db.get_feed(ep.feed_id)
    return {
        "episode_id": ep.id,
        "title": ep.title or f"Episode {ep.id}",
        "feed_title": (feed.title or feed.slug) if feed else "",
        "feed_slug": feed.slug if feed else "",
        "feed_id": ep.feed_id,
        "status": ep.status,
    }


def _progress_fields(job: dict) -> tuple[int | None, float | None]:
    """Return (percent 0-100, eta_s) from done/total + elapsed."""
    done = job.get("done")
    total = job.get("total")
    elapsed = float(job.get("elapsed") or 0)
    percent: int | None = None
    eta_s: float | None = None
    if isinstance(done, (int, float)) and isinstance(total, (int, float)) and total > 0:
        percent = max(0, min(100, int(round(100.0 * float(done) / float(total)))))
        if done > 0 and done < total and elapsed > 0:
            eta_s = round(elapsed * (float(total) - float(done)) / float(done), 1)
    return percent, eta_s


def worker_state() -> dict:
    """Snapshot for /api/health: current job (with elapsed) + waiting ids."""
    waiting = _waiting_ids()
    current = None
    if _current:
        current = {**_current, "elapsed": round(_job_elapsed(), 1)}
    return {"current": current, "queued": waiting, "alive": _worker_started}


def get_queue_details() -> dict:
    """Rich queue snapshot for the live status card (/api/queue)."""
    waiting = _waiting_ids()
    current_out = None
    if _current:
        eid = int(_current["episode_id"])
        meta = _episode_meta(eid)
        elapsed = round(_job_elapsed(), 1)
        job = {**_current, "elapsed": elapsed}
        percent, eta_s = _progress_fields(job)
        stage = job.get("stage") or ""
        current_out = {
            **meta,
            "stage": stage,
            "stage_label": stage_label(stage),
            "job_text": describe_job(job),
            "detail": job.get("detail") or "",
            "done": job.get("done"),
            "total": job.get("total"),
            "percent": percent,
            "elapsed_s": elapsed,
            "eta_s": eta_s,
        }
    queued_out = []
    for i, eid in enumerate(waiting):
        meta = _episode_meta(eid)
        queued_out.append({**meta, "position": i + 1})
    active = current_out is not None or bool(queued_out)
    return {
        "active": active,
        "queue_depth": len(queued_out),
        "current": current_out,
        "queued": queued_out,
        "recent": list(_recent_completed),
        "alive": _worker_started,
    }

_queue: asyncio.PriorityQueue[tuple[int, int, int]] | None = None
_worker_started = False
_seq = 0
# Dedup: episode ids already queued or being processed. Prevents podcast-app
# refresh storms from flooding the worker.
_queued: set[int] = set()

# Priority levels: a tap in the player jumps ahead of background jobs.
PRIO_TAPPED = 0
PRIO_BACKGROUND = 1

# Keep on-demand requested episodes safe from immediate keep-last janitor eviction.
_ONDEMAND_GRACE_SECONDS = 6 * 3600.0
_ondemand_until: dict[tuple[str, int], float] = {}


def mark_ondemand(episode_id: int) -> None:
    _ondemand_until[(str(settings.db_path), int(episode_id))] = time.monotonic() + _ONDEMAND_GRACE_SECONDS


def clear_ondemand(episode_id: int | None = None) -> None:
    if episode_id is None:
        _ondemand_until.clear()
    else:
        _ondemand_until.pop((str(settings.db_path), int(episode_id)), None)


def active_episode_ids() -> set[int]:
    """Episode IDs currently executing or waiting in the worker queue."""
    ids = set(_queued)
    if _current and _current.get("episode_id") is not None:
        ids.add(int(_current["episode_id"]))
    return ids


def protected_episode_ids() -> set[int]:
    """Episode IDs the janitor must not evict (active + recent on-demand requests)."""
    now = time.monotonic()
    cur_db = str(settings.db_path)
    expired = [k for k, until in _ondemand_until.items() if until <= now]
    for k in expired:
        _ondemand_until.pop(k, None)
    ondemand = {eid for (db_key, eid) in _ondemand_until if db_key == cur_db}
    return active_episode_ids() | ondemand


def get_queue() -> asyncio.PriorityQueue[tuple[int, int, int]]:
    global _queue
    if _queue is None:
        _queue = asyncio.PriorityQueue()
    return _queue


async def ensure_worker() -> None:
    global _worker_started
    if _worker_started:
        return
    _worker_started = True
    asyncio.create_task(_worker_loop())


def queue_depth() -> int:
    q = _queue
    return q.qsize() if q else 0


async def enqueue_episode(episode_id: int, *, reseed: bool = False, priority: bool = False) -> bool:
    """Queue an episode unless already queued/working. Returns True if queued.

    priority=True puts a player tap ahead of background jobs.
    """
    global _seq
    if priority:
        mark_ondemand(episode_id)
    if reseed:
        clear_for_redetect(episode_id, clear_transcript=False)
    else:
        ep = db.get_episode(episode_id)
        if not ep:
            return False
        if ep.status == "working":
            return False
        if episode_id in _queued:
            return False
    await ensure_worker()
    _queued.add(episode_id)
    _seq += 1
    await get_queue().put((PRIO_TAPPED if priority else PRIO_BACKGROUND, _seq, episode_id))
    return True


def friendly_error(err: str | None) -> str:
    """One plain sentence for the episode page. Raw traceback stays in logs/DB."""
    text = (err or "").lower()
    if not text.strip():
        return ""
    if "transcription tool not found" in text or "transcription script missing" in text:
        return "Transcription isn't set up — check Settings → Server."
    if "stt failed" in text or "faster_whisper" in text or "whisper" in text or "groq" in text:
        return "Speech-to-text failed — check Groq key / server logs, then hit Prepare to retry."
    # Coverage / max-span refusal must win over the generic "ad detection" match.
    if ("not cutting" in text or "original kept" in text) and (
        "marked" in text or "would leave" in text or "unsafe" in text or "%" in text
    ):
        return "Ad marks looked unsafe (would wipe most of the episode) — original kept. Fix by hand or Re-check."
    if "gemini" in text and ("key" in text or "401" in text or "403" in text or "auth" in text or "api key" in text):
        return "Ad detection needs a valid Gemini API key — check Settings → Ad detection."
    if ("503" in text or "unavailable" in text or "high demand" in text) and ("gemini" in text or "genai" in text or "models" in text):
        return "Gemini was temporarily overloaded (503) — hit Prepare to retry shortly."
    if "gemini" in text or "ad detection" in text:
        return "Ad detection failed — check Settings → Ad detection, then hit Prepare to retry."
    if "ffmpeg" in text:
        return "Audio cutting failed — check server logs, then hit Prepare to retry."
    if "no space" in text or "errno 28" in text or "disk" in text:
        return "Server disk is full — free space or lower storage limits in Settings."
    if "download" in text or "enclosure" in text or "connect" in text or "timeout" in text:
        return "Couldn't download the publisher's file — it usually works on retry. Hit Prepare."
    return "Processing failed — check server logs, then hit Prepare to retry."


async def _worker_loop() -> None:
    q = get_queue()
    while True:
        _, _, episode_id = await q.get()
        _job_start(episode_id)
        try:
            await process_episode(episode_id)
        except Exception:
            logger.exception("Failed processing episode %s", episode_id)
            err_tb = traceback.format_exc()[-2000:]
            db.update_episode(episode_id, status="error", error=err_tb)
            try:
                await asyncio.to_thread(notify_episode_error, episode_id, friendly_error(err_tb))
            except Exception:
                logger.exception("episode %s error webhook failed", episode_id)
        finally:
            _job_done(episode_id)
            _queued.discard(episode_id)
            q.task_done()


def audio_path_for(episode_id: int) -> Path:
    return settings.audio_dir / f"{episode_id}.bin"


def _file_size(path: Path | None) -> int:
    if not path:
        return 0
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


async def process_episode(episode_id: int) -> None:
    """Download -> detect ads -> snap -> cut -> serve.

    Fast path: if ad marks were saved before (e.g. file was auto-deleted by
    the cache janitor), just re-download and re-cut — no AI cost.
    """
    ep = db.get_episode(episode_id)
    if not ep:
        return
    has_clean = bool(ep.clean_audio_path and Path(ep.clean_audio_path).exists())
    if ep.status == "manual" and has_clean:
        return
    # Already has a clean file on disk — nothing to do.
    if db.served_audio_path(ep) and has_clean:
        if ep.status != "ready":
            db.update_episode(episode_id, status="ready", error=None)
        return
    # Manual marks with evicted files: fall through to re-cut from saved
    # marks below instead of returning early (would redirect forever).

    t_ep = time.monotonic()
    db.update_episode(episode_id, status="working", error=None)
    audio_path = Path(ep.audio_path) if ep.audio_path else audio_path_for(episode_id)
    if audio_path.exists() and not complete_marker_for(audio_path).exists():
        # Leftover partial from a killed/failed download — never trust it.
        logger.warning("episode %s: dropping incomplete download, re-fetching", episode_id)
        try:
            audio_path.unlink(missing_ok=True)
        except OSError:
            pass
    if not audio_path.exists():
        _job_stage("downloading")
        t0 = time.monotonic()

        def _progress(done: int, total: int) -> None:
            if _current is not None:
                _current["done"] = done
                _current["total"] = total if total else None
                if total:
                    _current["detail"] = f"{done // 1024**2}/{total // 1024**2} MB"
                else:
                    _current["detail"] = f"{done // 1024**2} MB"

        audio_path = await download_file(
            ep.enclosure_url, audio_path_for(episode_id), progress=_progress
        )
        size_mb = audio_path.stat().st_size // 1024**2 if audio_path.exists() else 0
        logger.info("episode %s downloaded %d MB in %.0fs", episode_id, size_mb, time.monotonic() - t0)
        db.update_episode(episode_id, audio_path=str(audio_path))

    fresh_ep = db.get_episode(episode_id) or ep
    saved = db.get_ad_ranges(fresh_ep)
    use_saved = bool(saved and not _queued_reseed(episode_id))
    if use_saved:
        dur = await asyncio.to_thread(probe_duration, audio_path)
        orig_dur = float(db.get_episode_metrics(fresh_ep).get("original_duration_seconds") or 0.0)
        max_ad_end = max((float(r.get("end") or 0.0) for r in saved), default=0.0)
        if (dur > 0 and orig_dur > 0 and abs(dur - orig_dur) > 5.0) or (
            dur > 0 and max_ad_end > dur + 2.0
        ):
            logger.warning(
                "episode %s DAI duration drift (downloaded=%.1fs, original=%.1fs, max_ad_end=%.1fs); re-detecting ads",
                episode_id,
                dur,
                orig_dur,
                max_ad_end,
            )
            use_saved = False
    if use_saved:
        # Re-cut from saved marks (janitor evicted the file earlier).
        _job_stage("cutting")
        t0 = time.monotonic()
        await asyncio.to_thread(_recut_saved, episode_id, audio_path, saved)
        logger.info("episode %s re-cut done in %.0fs", episode_id, time.monotonic() - t0)
    else:
        await asyncio.to_thread(_detect_and_cut, episode_id, audio_path, started_at=t_ep)


def _queued_reseed(episode_id: int) -> bool:
    # reseed() clears ranges before queueing; if ranges are empty we must detect.
    ep = db.get_episode(episode_id)
    if not ep:
        return True
    try:
        data = json.loads(ep.ad_ranges_json or "[]")
    except json.JSONDecodeError:
        return True
    return not (isinstance(data, list) and data)


def _recut_saved(episode_id: int, audio_path: Path, saved: list[dict]) -> None:
    from .chapters import dicts_to_intervals

    logger.info("episode %s re-cutting from %d saved marks (no AI needed)", episode_id, len(saved))
    duration = probe_duration(audio_path)
    if duration <= 0:
        pcm, sr = load_mono_pcm(audio_path)
        duration = len(pcm) / float(sr)
    ads = dicts_to_intervals([{"start": float(r["start"]), "end": float(r["end"])} for r in saved])
    _finalize(episode_id, audio_path, duration, ads)


def _stt_stage_cb(episode_id: int, stage: str, detail: str = "") -> None:
    """Map STT sidecar STAGE lines into live queue / episode status."""
    if stage == "encoding":
        _job_stage("encoding", detail)
        db.update_episode(episode_id, status="working", error="Compressing audio for Groq…")
    elif stage == "waiting_groq":
        _job_stage("waiting_groq", detail)
        db.update_episode(episode_id, status="working", error="Waiting on Groq…")
    elif stage == "done":
        return


def _episode_audio_cut_options(episode_id: int) -> dict:
    """Resolve crossfade and loudnorm settings (per-show override > global)."""
    loudnorm_on = db.runtime_bool("loudnorm_enabled")
    ep = db.get_episode(episode_id)
    if ep is not None:
        feed = db.get_feed(ep.feed_id)
        if feed is not None:
            fs = db.get_feed_settings(feed)
            if "loudnorm" in fs and fs["loudnorm"] is not None:
                loudnorm_on = bool(fs["loudnorm"])
    crossfade_ms = db.runtime_float("crossfade_ms", minimum=0.0, maximum=1000.0)
    if crossfade_ms == 0.0 and not db.runtime_str("crossfade_ms"):
        crossfade_ms = settings.crossfade_ms
    loudnorm_mode = (db.runtime_str("loudnorm_mode") or settings.loudnorm_mode).strip().lower()
    if loudnorm_mode not in {"single-pass", "two-pass"}:
        loudnorm_mode = "single-pass"
    target_lufs = db.runtime_float("target_lufs", minimum=-30.0, maximum=-5.0)
    if target_lufs == 0.0:
        target_lufs = settings.target_lufs
    audio_format = (db.runtime_str("audio_format") or settings.audio_format).strip().lower()
    if audio_format not in {"m4a", "mp3"}:
        audio_format = "m4a"
    audio_bitrate = (db.runtime_str("audio_bitrate") or settings.audio_bitrate).strip().lower()
    if audio_bitrate not in {"48k", "64k", "96k", "128k"}:
        audio_bitrate = settings.audio_bitrate
    return {
        "crossfade_ms": crossfade_ms,
        "loudnorm": loudnorm_on,
        "loudnorm_mode": loudnorm_mode,
        "target_i": target_lufs,
        "audio_format": audio_format,
        "audio_bitrate": audio_bitrate,
    }


def _detect_and_cut(episode_id: int, audio_path: Path, *, started_at: float | None = None) -> None:
    """Primary pipeline: local Parakeet STT + silence gaps -> Gemini Flash-Lite (Flex) -> FFmpeg crossfade & loudnorm."""
    t_all = started_at if started_at is not None else time.monotonic()
    logger.info("episode %s starting detection pipeline", episode_id)
    db.update_episode(episode_id, status="working", error="Probing audio…")

    duration = probe_duration(audio_path)
    if duration <= 0:
        pcm, sr = load_mono_pcm(audio_path)
        duration = len(pcm) / float(sr)

    stt_model = db.runtime_str("stt_model") or settings.stt_model
    gemini_model = db.runtime_str("gemini_model") or settings.gemini_model
    thinking_level = (db.runtime_str("gemini_thinking_level") or settings.gemini_thinking_level).upper()
    service_tier = (db.runtime_str("gemini_service_tier") or settings.gemini_service_tier).lower()
    snap_win = db.runtime_float("silence_snap_window", minimum=0.0)
    min_ad_s = effective_min_ad_seconds()

    # 1) Local Apple Silicon transcription + fast silence detection (cached on disk).
    db.update_episode(episode_id, status="working", error="Transcribing with Parakeet…")
    _job_stage("transcribing")
    transcript = load_or_build_annotated_transcript(
        audio_path,
        engine="parakeet",
        model=stt_model,
        cache_dir=settings.transcripts_dir,
        use_cache=True,
        lightweight_cues=True,
    )
    logger.info(
        "episode %s transcript ready (%d segments, stt=%.1fs, silences=%.1fs)",
        episode_id,
        len(transcript.segments),
        transcript.transcribe_seconds,
        transcript.cues_seconds,
    )

    # 2) Gemini LLM ad-boundary detection (bare compact prompt, Flex tier, no silent fallbacks).
    db.update_episode(episode_id, status="working", error=f"Detecting ads ({gemini_model})…")
    _job_stage("detecting")
    detector = GeminiHydrogenDetector(
        model=gemini_model,
        thinking_level=thinking_level,
        service_tier=service_tier,
        prompt_format="bare",
        lightweight_cues=True,
        min_span_seconds=min_ad_s,
        silence_snap_window=snap_win,
    )
    report = detector.detect_with_report(audio_path, context=DetectionContext(transcript=transcript))

    raw_esc = (db.runtime_str("gemini_escalation_model") or "").strip()
    escalation_model = "" if raw_esc.lower() in {"off", "none", "disabled", "false", "0"} else raw_esc
    if escalation_model and (escalation_model != gemini_model or thinking_level == "MINIMAL"):
        report = escalate_suspicious_windows(
            audio_path,
            transcript,
            report,
            escalation_model=escalation_model,
            service_tier=service_tier,
            min_span_seconds=min_ad_s,
            silence_snap_window=snap_win,
            detector_factory=GeminiHydrogenDetector,
        )

    ads = [sp.to_interval() for sp in report.spans]
    ads = filter_min_duration(ads, min_seconds=min_ad_s)
    ads = filter_max_duration(ads, duration=duration)

    def _best_matching_span(iv: Interval):
        best = None
        best_ov = 0.0
        for sp in report.spans:
            ov = min(iv.end, sp.end) - max(iv.start, sp.start)
            if ov > best_ov:
                best_ov = ov
                best = sp
        return best

    # Preserve rich span metadata + cut transcript snippet for UI QA inspector.
    ad_dicts: list[dict] = []
    for iv in ads:
        sp = _best_matching_span(iv)
        snippet = transcript.text_for_span(iv.start, iv.end, context_segments=0)
        ad_dicts.append(
            {
                "start": round(iv.start, 3),
                "end": round(iv.end, 3),
                "sponsor": sp.sponsor if sp else "",
                "ad_type": sp.ad_type if sp else "ad",
                "confidence": round(sp.confidence, 3) if sp else 1.0,
                "reason": sp.reason if sp else "",
                "snippet": snippet[:5000],
            }
        )

    rep_meta = report.metadata or {}
    actual_tier = str(rep_meta.get("service_tier") or service_tier).lower()
    esc_added = int(rep_meta.get("escalation_added") or 0)
    esc_tag = f" + {rep_meta['escalation_model']}(+{esc_added})" if esc_added and rep_meta.get("escalation_model") else ""
    note = (
        f"Detected via: parakeet-mlx + {gemini_model}{esc_tag} ({actual_tier}/{thinking_level.lower()}) · "
        f"{report.inference_seconds:.1f}s · ${report.estimated_cost_usd:.4f}"
    )
    metrics = {
        "model": gemini_model,
        "service_tier": actual_tier,
        "thinking_level": thinking_level,
        "cost_usd": round(float(report.estimated_cost_usd or 0.0), 6),
        "input_tokens": int(report.input_tokens or 0),
        "output_tokens": int(report.output_tokens or 0),
        "stt_seconds": round(float(transcript.transcribe_seconds or 0.0), 2),
        "cues_seconds": round(float(transcript.cues_seconds or 0.0), 2),
        "llm_seconds": round(float(report.inference_seconds or 0.0), 2),
        "original_duration_seconds": round(float(duration), 2),
    }
    if rep_meta.get("escalation_model"):
        metrics["escalation_model"] = str(rep_meta["escalation_model"])
        metrics["escalation_windows"] = int(rep_meta.get("escalation_windows") or 0)
        metrics["escalation_added"] = esc_added
        metrics["escalation_cost_usd"] = float(rep_meta.get("escalation_cost_usd") or 0.0)
    _finalize(
        episode_id,
        audio_path,
        duration,
        ads,
        ad_dicts=ad_dicts,
        note=note,
        metrics=metrics,
        notify=True,
        started_at=t_all,
    )
    logger.info(
        "episode %s done with %d ad ranges (total %.0fs)",
        episode_id,
        len(ads),
        time.monotonic() - t_all,
    )


def _finalize(
    episode_id: int,
    audio_path: Path,
    duration: float,
    ads: list[Interval],
    *,
    ad_dicts: list[dict] | None = None,
    warning: str | None = None,
    sources: list[str] | None = None,
    note: str | None = None,
    metrics: dict | None = None,
    notify: bool = False,
    started_at: float | None = None,
) -> None:
    from .chapters import intervals_to_dicts

    _job_stage("finishing")
    guard = evaluate_cut_guards(ads, duration)
    if not guard.ok:
        logger.warning("episode %s cut refused: %s", episode_id, guard.reason)
        err_msg = (guard.reason or "Ad marks unsafe — refusing to cut.")[:1500]
        db.update_episode(
            episode_id,
            audio_path=str(audio_path),
            duration_seconds=duration,
            ad_ranges_json=json.dumps(ad_dicts if ad_dicts is not None else intervals_to_dicts(guard.ranges)),
            status="error",
            error=err_msg,
            clean_audio_path=None,
            size_bytes=_file_size(audio_path),
        )
        if notify:
            try:
                notify_episode_error(episode_id, friendly_error(err_msg))
            except Exception:
                logger.exception("episode %s guard-refusal webhook failed", episode_id)
        return

    ads = guard.ranges
    final_dicts = ad_dicts if (ad_dicts is not None and len(ad_dicts) == len(ads)) else intervals_to_dicts(ads)
    cut_opts = _episode_audio_cut_options(episode_id)
    clean_path = clean_path_for(episode_id, cut_opts["audio_format"])

    fields: dict = {
        "audio_path": str(audio_path),
        "duration_seconds": duration,
        "ad_ranges_json": json.dumps(final_dicts),
        "status": "ready",
        "error": None,
    }
    if warning:
        fields["error"] = warning[:1500]
    elif note:
        fields["error"] = note[:1500]
    elif sources:
        fields["error"] = ("Detected via: " + ", ".join(sources))[:1500]

    # Cut ads and/or apply loudness normalization. Never silently fall back to raw audio on failure.
    if ads or cut_opts["loudnorm"]:
        _job_stage("cutting")
        t0 = time.monotonic()
        cut_and_normalize(
            audio_path,
            ads,
            clean_path,
            duration=duration,
            crossfade_ms=cut_opts["crossfade_ms"],
            loudnorm=cut_opts["loudnorm"],
            loudnorm_mode=cut_opts["loudnorm_mode"],
            target_i=cut_opts["target_i"],
            bitrate=cut_opts["audio_bitrate"],
        )
        for p in all_clean_paths_for(episode_id):
            if p != clean_path:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        cut_elapsed = time.monotonic() - t0
        logger.info("episode %s ffmpeg cut_and_normalize done in %.0fs", episode_id, cut_elapsed)
        if metrics is not None:
            metrics["cut_seconds"] = round(cut_elapsed, 2)
        fields["clean_audio_path"] = str(clean_path)
        fields["size_bytes"] = _file_size(clean_path)
        out_dur = probe_duration(clean_path)
        if out_dur > 0:
            fields["duration_seconds"] = out_dur
    else:
        for p in all_clean_paths_for(episode_id):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        fields["clean_audio_path"] = None
        fields["size_bytes"] = _file_size(audio_path)

    if metrics is not None:
        fields["metrics_json"] = json.dumps(metrics)

    # Cache, not archive: drop the big original once the clean file exists.
    if fields.get("clean_audio_path") and db.runtime_bool("delete_original_after_cut"):
        try:
            Path(audio_path).unlink(missing_ok=True)
            complete_marker_for(Path(audio_path)).unlink(missing_ok=True)
            fields["audio_path"] = None
        except OSError:
            pass

    db.update_episode(episode_id, **fields)
    if fields.get("status") in {"ready", "manual"}:
        _record_completed(episode_id)
        if notify:
            try:
                proc_s = (time.monotonic() - started_at) if started_at is not None else None
                cost = float(metrics.get("cost_usd", 0.0)) if metrics is not None else None
                notify_episode_ready(episode_id, processing_seconds=proc_s, cost_usd=cost)
            except Exception:
                logger.exception("episode %s ready webhook failed", episode_id)
            try:
                from .overcast_ping import ping_overcast_for_episode

                ping_overcast_for_episode(episode_id)
            except Exception:
                logger.exception("episode %s overcast ping failed", episode_id)

    try:
        import inspect
        from .retain import run_janitor

        if "exclude_ids" in inspect.signature(run_janitor).parameters:
            run_janitor(exclude_ids={episode_id})
        else:
            run_janitor()
    except Exception:
        logger.exception("janitor failed")


async def apply_manual_ranges(episode_id: int, ad_dicts: list[dict[str, float]]) -> db.Episode:
    """Save hand-edited ad marks and re-cut. Re-downloads original if it was evicted."""
    from .chapters import dicts_to_intervals, intervals_to_dicts

    ep = db.get_episode(episode_id)
    if not ep:
        raise ValueError("Episode not found")
    audio_path = Path(ep.audio_path) if ep.audio_path else audio_path_for(episode_id)
    if audio_path.exists() and not complete_marker_for(audio_path).exists():
        try:
            audio_path.unlink(missing_ok=True)
        except OSError:
            pass
    if not audio_path.exists():
        logger.info("episode %s: re-downloading original for manual cut", episode_id)
        audio_path = await download_file(ep.enclosure_url, audio_path_for(episode_id))
        db.update_episode(episode_id, audio_path=str(audio_path))

    duration = probe_duration(audio_path)
    if duration <= 0:
        pcm, _sr = load_mono_pcm(audio_path)
        duration = len(pcm) / float(_sr)
    ads = dicts_to_intervals(ad_dicts)
    clean_audio_path: str | None = None
    cut_error: str | None = None
    cut_opts = _episode_audio_cut_options(episode_id)
    clean_path = clean_path_for(episode_id, cut_opts["audio_format"])
    if ads or cut_opts["loudnorm"]:
        cut_and_normalize(
            audio_path,
            ads,
            clean_path,
            duration=duration,
            crossfade_ms=cut_opts["crossfade_ms"],
            loudnorm=cut_opts["loudnorm"],
            loudnorm_mode=cut_opts["loudnorm_mode"],
            target_i=cut_opts["target_i"],
            bitrate=cut_opts["audio_bitrate"],
        )
        for p in all_clean_paths_for(episode_id):
            if p != clean_path:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        clean_audio_path = str(clean_path)
        out_dur = probe_duration(clean_path)
        if out_dur > 0:
            duration = out_dur
    else:
        for p in all_clean_paths_for(episode_id):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    # Match the normal pipeline: drop the big original once a clean file exists.
    kept_audio: str | None = str(audio_path)
    if clean_audio_path and db.runtime_bool("delete_original_after_cut"):
        try:
            Path(audio_path).unlink(missing_ok=True)
            complete_marker_for(Path(audio_path)).unlink(missing_ok=True)
            kept_audio = None
        except OSError:
            pass

    db.set_ad_ranges(episode_id, intervals_to_dicts(ads), status="manual")
    size = _file_size(Path(clean_audio_path) if clean_audio_path else (Path(kept_audio) if kept_audio else None))
    ep = db.update_episode(
        episode_id,
        duration_seconds=duration,
        audio_path=kept_audio,
        clean_audio_path=clean_audio_path,
        size_bytes=size,
        error=cut_error,
    )
    return ep


def clear_for_redetect(episode_id: int, *, clear_transcript: bool = False) -> None:
    for clean in all_clean_paths_for(episode_id):
        try:
            clean.unlink(missing_ok=True)
        except OSError:
            pass
    db.update_episode(
        episode_id,
        status="pending",
        clean_audio_path=None,
        ad_ranges_json="[]",
        error=None,
    )
    if clear_transcript:
        tp = transcript_path_for(episode_id)
        try:
            tp.unlink(missing_ok=True)
        except OSError:
            pass
