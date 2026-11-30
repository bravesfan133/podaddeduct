from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from .config import settings
from .decode import probe_duration, subprocess_env_with_homebrew

logger = logging.getLogger("podaddeduct.transcribe")

DEFAULT_STT_ENGINE = "parakeet"
DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_MLX_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo-q4"
STT_ENGINES = ("parakeet", "mlx-whisper")


def resolve_stt_model(engine: str = DEFAULT_STT_ENGINE, model: str | None = None) -> str:
    """Resolve the default model ID for an STT engine when `model` is omitted."""
    eng = (engine or DEFAULT_STT_ENGINE).strip().lower()
    if eng == "parakeet":
        return (model or "").strip() or DEFAULT_PARAKEET_MODEL
    if eng == "mlx-whisper":
        return (model or "").strip() or DEFAULT_MLX_WHISPER_MODEL
    raise ValueError(f"Unknown STT engine '{engine}'. Choose from: {', '.join(STT_ENGINES)}")


from .detectors.base import Segment, Transcript, Word  # noqa: E402

ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "st.",
    "jr.",
    "sr.",
    "vs.",
    "etc.",
    "inc.",
    "co.",
    "no.",
    "u.s.",
    "u.k.",
    "e.g.",
    "i.e.",
    "a.m.",
    "p.m.",
    "mt.",
    "ft.",
    "approx.",
}

_SENTENCE_END_RE = re.compile(r"[.?!][\"')\]]*$")
_CLAUSE_END_RE = re.compile(r"[,;:—–-][\"')\]]*$")


def is_sentence_end(word: str) -> bool:
    w = (word or "").strip().lower()
    if not w:
        return False
    return bool(_SENTENCE_END_RE.search(w)) and w not in ABBREVIATIONS


def _is_clause_end(word: str) -> bool:
    w = (word or "").strip()
    return bool(w and _CLAUSE_END_RE.search(w))


def _choose_overflow_split_index(
    cur: list[Word],
    *,
    max_segment_s: float,
    min_pause_s: float = 0.12,
) -> int:
    """Pick a flush split index in [1, len(cur)-1] without peeling 1-word segments."""
    n = len(cur)
    if n <= 2:
        return 1

    start_t = float(cur[0].start)
    min_dur = max_segment_s * 0.30
    cand = [i for i in range(n - 1) if (float(cur[i].end) - start_t) >= min_dur]
    if not cand:
        # Fallback if early timestamps are compressed or a single word jumped forward.
        cand = list(range(max(1, n // 3), n - 1)) or [n - 2]

    # 1. Prefer the widest genuine pause gap (>= min_pause_s) in the candidate window.
    best_gap = -1.0
    best_gap_idx = -1
    for i in cand:
        gap = float(cur[i + 1].start) - float(cur[i].end)
        if gap > best_gap + 1e-6 or (abs(gap - best_gap) <= 1e-6 and i > best_gap_idx):
            best_gap = gap
            best_gap_idx = i
    if best_gap >= min_pause_s and best_gap_idx >= 0:
        return best_gap_idx + 1

    # 2. Otherwise prefer a natural clause break (comma/semicolon/dash) fitting <= max_segment_s.
    clause_hits = [
        i
        for i in cand
        if _is_clause_end(cur[i].text) and (float(cur[i].end) - start_t) <= max_segment_s
    ]
    if clause_hits:
        return clause_hits[-1] + 1

    # 3. Otherwise flush the longest prefix still <= max_segment_s (never 1-word peeling).
    fit_hits = [i for i in cand if (float(cur[i].end) - start_t) <= max_segment_s]
    if fit_hits:
        return fit_hits[-1] + 1

    return max(1, n - 1)


def _join_words(words: list[Word]) -> str:
    if not words:
        return ""
    # Whisper word tokens include leading spaces (e.g. " hello", "'s"); synthetic
    # Word lists typically have bare tokens ("hello", "world.").
    if len(words) > 1 and any(w.text[:1].isspace() for w in words[1:]):
        text = "".join(w.text for w in words)
    else:
        text = " ".join(w.text.strip() for w in words if w.text.strip())
    return re.sub(r"\s+", " ", text).strip()


def split_words_to_segments(
    words: list[Word],
    *,
    max_segment_s: float = 15.0,
    pause_split_s: float = 1.2,
) -> list[Segment]:
    """Group word-timestamped tokens into sentence-sized segments.

    Splits on sentence-ending punctuation (ignoring common abbreviations),
    on inter-word pauses >= `pause_split_s` (cleanly isolating ad splices),
    and at the widest internal gap if a run exceeds `max_segment_s`.
    """
    segments: list[Segment] = []
    cur: list[Word] = []

    def flush(upto: int | None = None) -> None:
        nonlocal cur
        if upto is None:
            take, cur = cur, []
        else:
            take, cur = cur[:upto], cur[upto:]
        text = _join_words(take)
        if not text:
            return
        start = max(0.0, float(take[0].start))
        end = max(start + 0.01, float(take[-1].end))
        segments.append(
            Segment(
                id=len(segments),
                start=start,
                end=end,
                text=text,
                words=list(take),
            )
        )

    for word in words:
        if not (word.text or "").strip():
            continue
        if cur and (float(word.start) - float(cur[-1].end)) >= pause_split_s:
            flush()
        cur.append(word)
        if is_sentence_end(word.text):
            flush()
        elif (float(cur[-1].end) - float(cur[0].start)) > max_segment_s and len(cur) > 2:
            split_idx = _choose_overflow_split_index(cur, max_segment_s=max_segment_s)
            flush(split_idx)

    flush()
    return segments


def _segments_from_whisper_result(raw_result: dict[str, Any]) -> list[Segment]:
    """Convert mlx_whisper output dict into sentence-sized Segment objects."""
    raw_segments = raw_result.get("segments") or []
    all_words: list[Word] = []
    fallback_segments: list[Segment] = []

    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        words = seg.get("words") or []
        if words:
            for w in words:
                if not isinstance(w, dict):
                    continue
                txt = str(w.get("word") or w.get("text") or "")
                if not txt.strip():
                    continue
                try:
                    ws = float(w["start"])
                    we = max(ws, float(w["end"]))
                except (KeyError, TypeError, ValueError):
                    continue
                prob = float(w.get("probability", 1.0) or 1.0)
                all_words.append(Word(text=txt, start=ws, end=we, probability=prob))
        else:
            txt = str(seg.get("text") or "").strip()
            if txt:
                ws = float(seg.get("start") or 0.0)
                we = max(ws + 0.01, float(seg.get("end") or ws + 0.01))
                fallback_segments.append(
                    Segment(id=len(fallback_segments), start=ws, end=we, text=txt)
                )

    if all_words:
        return split_words_to_segments(all_words)
    return fallback_segments


def _merge_subword_tokens(tokens: list[Any]) -> list[Word]:
    """Convert parakeet AlignedToken subwords into whole Word objects."""
    words: list[Word] = []
    for tok in tokens:
        txt = str(getattr(tok, "text", "") or "")
        if not txt:
            continue
        start = float(getattr(tok, "start", 0.0) or 0.0)
        end_raw = getattr(tok, "end", 0.0) or (start + float(getattr(tok, "duration", 0.0) or 0.0))
        end = max(start, float(end_raw))
        prob = float(getattr(tok, "confidence", 1.0) or 1.0)
        if not words or txt[:1].isspace():
            words.append(Word(text=txt, start=start, end=end, probability=prob))
        else:
            prev = words[-1]
            words[-1] = Word(
                text=prev.text + txt,
                start=prev.start,
                end=max(prev.end, end),
                probability=min(prev.probability, prob),
            )
    return [w for w in words if w.text.strip()]


def _segments_from_parakeet_result(
    raw_result: Any,
    *,
    max_segment_s: float = 15.0,
) -> list[Segment]:
    """Convert parakeet_mlx AlignedResult into sentence-sized Segment objects."""
    segments: list[Segment] = []
    for sent in getattr(raw_result, "sentences", None) or []:
        text = str(getattr(sent, "text", "") or "").strip()
        if not text:
            continue
        start = max(0.0, float(getattr(sent, "start", 0.0) or 0.0))
        end = max(start + 0.01, float(getattr(sent, "end", start + 0.01) or (start + 0.01)))
        words = _merge_subword_tokens(getattr(sent, "tokens", None) or [])
        if (end - start) > max_segment_s and len(words) > 2:
            sub_segs = split_words_to_segments(words, max_segment_s=max_segment_s)
            for sub in sub_segs:
                segments.append(
                    Segment(
                        id=len(segments),
                        start=sub.start,
                        end=sub.end,
                        text=sub.text,
                        words=sub.words,
                    )
                )
        else:
            segments.append(
                Segment(
                    id=len(segments),
                    start=start,
                    end=end,
                    text=text,
                    words=words,
                )
            )
    return segments


def transcribe_parakeet(
    mp3_path: Path | str,
    *,
    model: str = DEFAULT_PARAKEET_MODEL,
    chunk_duration: float = 120.0,
    overlap_duration: float = 15.0,
) -> Transcript:
    """Transcribe an audio file fast on Apple Silicon GPU via parakeet-mlx."""
    path = Path(mp3_path)
    if not path.exists():
        raise FileNotFoundError(path)

    os.environ["PATH"] = subprocess_env_with_homebrew()["PATH"]

    from parakeet_mlx import from_pretrained

    t0 = time.monotonic()
    asr = from_pretrained(model)
    raw_result = asr.transcribe(
        str(path),
        chunk_duration=chunk_duration,
        overlap_duration=overlap_duration,
    )
    transcribe_s = time.monotonic() - t0

    segments = _segments_from_parakeet_result(raw_result)
    duration = probe_duration(path)
    if duration <= 0 and segments:
        duration = max(s.end for s in segments)

    logger.info(
        "parakeet-mlx (%s) transcribed %d segments in %.1fs for %s",
        model,
        len(segments),
        transcribe_s,
        path.name,
    )
    return Transcript(
        audio_path=str(path),
        duration=float(duration),
        language="en",
        model=model,
        segments=segments,
        transcribe_seconds=transcribe_s,
    )


def transcribe_mlx(
    mp3_path: Path | str,
    *,
    model: str = DEFAULT_MLX_WHISPER_MODEL,
    language: str | None = "en",
    temperature: float | tuple[float, ...] = 0.0,
    verbose: bool | None = False,
) -> Transcript:
    """Transcribe an audio file locally on Apple Silicon GPU via mlx-whisper."""
    path = Path(mp3_path)
    if not path.exists():
        raise FileNotFoundError(path)

    # mlx-whisper shells out to `ffmpeg`; ensure Homebrew binaries are visible.
    os.environ["PATH"] = subprocess_env_with_homebrew()["PATH"]

    import mlx_whisper

    t0 = time.monotonic()
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": model,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "temperature": temperature,
        "verbose": verbose,
    }
    if language:
        kwargs["language"] = language
    raw_result = mlx_whisper.transcribe(str(path), **kwargs)
    transcribe_s = time.monotonic() - t0

    segments = _segments_from_whisper_result(raw_result)
    duration = probe_duration(path)
    if duration <= 0 and segments:
        duration = max(s.end for s in segments)

    detected_lang = str(raw_result.get("language") or language or "en")
    logger.info(
        "mlx-whisper (%s) transcribed %d segments in %.1fs for %s",
        model,
        len(segments),
        transcribe_s,
        path.name,
    )
    return Transcript(
        audio_path=str(path),
        duration=float(duration),
        language=detected_lang,
        model=model,
        segments=segments,
        transcribe_seconds=transcribe_s,
    )


def cache_key_for(mp3_path: Path | str, model: str) -> str:
    """Stable content+model cache key using file size, mtime, and edge byte hashes."""
    path = Path(mp3_path)
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{st.st_mtime_ns}:{model}".encode("utf-8"))
    chunk = 65536
    with path.open("rb") as fh:
        h.update(fh.read(chunk))
        if st.st_size > chunk:
            fh.seek(max(0, st.st_size - chunk))
            h.update(fh.read(chunk))
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", path.stem)[:40] or "audio"
    return f"{stem}.{h.hexdigest()[:16]}"


def load_or_build_annotated_transcript(
    mp3_path: Path | str,
    *,
    engine: str = DEFAULT_STT_ENGINE,
    model: str | None = None,
    language: str | None = "en",
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    lightweight_cues: bool = False,
) -> Transcript:
    """Load cached annotated Transcript or run local Apple Silicon STT + FFmpeg audio cues."""
    from .audio_cues import annotate_audio_cues, annotate_silences_only

    path = Path(mp3_path)
    if not path.exists():
        raise FileNotFoundError(path)

    eng = (engine or DEFAULT_STT_ENGINE).strip().lower()
    resolved_model = resolve_stt_model(eng, model)
    cdir = Path(cache_dir) if cache_dir is not None else (settings.data_dir / "bench_cache")
    cache_file = cdir / f"{cache_key_for(path, f'{eng}:{resolved_model}')}.json"

    if use_cache and cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached = Transcript.from_dict(data)
            if cached.segments:
                logger.info("Loaded cached annotated transcript %s", cache_file)
                return cached
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt transcript cache %s: %s", cache_file, exc)

    if eng == "parakeet":
        transcript = transcribe_parakeet(path, model=resolved_model)
    else:
        transcript = transcribe_mlx(path, model=resolved_model, language=language)
    if lightweight_cues:
        transcript = annotate_silences_only(path, transcript)
    else:
        transcript = annotate_audio_cues(path, transcript)

    if use_cache:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(cache_file)
        logger.info("Cached annotated transcript -> %s", cache_file)

    return transcript
