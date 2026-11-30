from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ..decode import subprocess_env_with_homebrew
from .base import AdSpan, DetectionContext, DetectionReport, Detector

logger = logging.getLogger("podaddeduct.detectors.adtagger")

_STRIP_TYPE_MAP = {
    "sponsor": "sponsor_ad",
    "promo": "house_promo",
    "membership": "membership_pitch",
    "boilerplate": "boilerplate",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_adstrip_bin(explicit: str | Path | None = None) -> str | None:
    """Find the `adstrip` CLI binary across explicit arg, env, repo venvs, and PATH."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = (os.environ.get("ADSTRIP_BIN") or "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    root = _repo_root()
    candidates.append(root / ".venv-adtagger" / "bin" / "adstrip")
    candidates.append(root / ".venv" / "bin" / "adstrip")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    return shutil.which("adstrip")


class PodcastAdTaggerDetector(Detector):
    """Backend A: Baseline integration with Q726kbXuN/podcast-ad-tagger (`adstrip`)."""

    name = "adtagger"

    def __init__(
        self,
        *,
        adstrip_bin: str | Path | None = None,
        strip: str = "sponsor",
        whisper_model: str = "small.en",
        whisper_device: str = "auto",
        embed_model: str | Path | None = None,
        timeout_seconds: float = 1800.0,
    ) -> None:
        self.adstrip_bin = adstrip_bin
        self.strip = strip
        self.whisper_model = whisper_model
        self.whisper_device = whisper_device
        self.embed_model = embed_model
        self.timeout_seconds = timeout_seconds

        want: set[str] = set()
        for part in (strip or "sponsor").split(","):
            key = part.strip().lower()
            if not key:
                continue
            if key in _STRIP_TYPE_MAP:
                want.add(_STRIP_TYPE_MAP[key])
            elif key in _STRIP_TYPE_MAP.values():
                want.add(key)
            else:
                raise ValueError(
                    f"Unknown strip type '{key}'; choose from {', '.join(_STRIP_TYPE_MAP)}"
                )
        self.want_types = want or {"sponsor_ad"}

    def find_ad_spans(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> list[AdSpan]:
        return self.detect_with_report(mp3_path, context=context).spans

    def detect_with_report(
        self,
        mp3_path: Path | str,
        *,
        context: DetectionContext | None = None,
    ) -> DetectionReport:
        path = Path(mp3_path)
        if not path.exists():
            raise FileNotFoundError(path)

        adstrip = resolve_adstrip_bin(self.adstrip_bin)
        if not adstrip:
            raise RuntimeError(
                "adstrip binary not found. Run ./scripts/setup_adtagger.sh to install podcast-ad-tagger."
            )

        t0 = time.monotonic()
        env = subprocess_env_with_homebrew()
        vendor_model_dir = _repo_root() / ".vendor" / "podcast-ad-tagger" / "model"
        if vendor_model_dir.is_dir() and "PODCAST_AD_TAGGER_MODEL_DIR" not in env:
            env["PODCAST_AD_TAGGER_MODEL_DIR"] = str(vendor_model_dir)

        with tempfile.TemporaryDirectory(prefix="adstrip_") as td:
            json_path = Path(td) / "spans.json"
            cmd = [
                adstrip,
                str(path),
                "--find-only",
                "--json",
                str(json_path),
                "--strip",
                self.strip,
                "--whisper-model",
                self.whisper_model,
                "--whisper-device",
                self.whisper_device,
            ]
            if self.embed_model:
                cmd.extend(["--embed-model", str(self.embed_model)])

            logger.info("Running Backend A (adstrip): %s", " ".join(cmd))
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=self.timeout_seconds,
                check=False,
            )
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1500:]
                raise RuntimeError(f"adstrip exited with {proc.returncode}: {err_tail}")
            if not json_path.exists():
                raise RuntimeError("adstrip completed without writing --json output")
            payload = json.loads(json_path.read_text(encoding="utf-8"))

        spans: list[AdSpan] = []
        kept_spans: list[dict] = []
        for item in payload.get("spans") or []:
            if not isinstance(item, dict):
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or 0.0)
            if end <= start:
                continue
            ad_type = str(item.get("type") or "sponsor_ad")
            prob = float(item.get("p", 1.0))
            if ad_type in self.want_types:
                spans.append(
                    AdSpan(
                        start=round(start, 3),
                        end=round(end, 3),
                        confidence=max(0.0, min(1.0, prob)),
                        ad_type=ad_type,
                        reason="podcast-ad-tagger",
                    )
                )
            else:
                kept_spans.append(item)

        candidates: list[AdSpan] = []
        for cand in payload.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            start = float(cand.get("start") or 0.0)
            end = float(cand.get("end") or 0.0)
            if end <= start:
                continue
            candidates.append(
                AdSpan(
                    start=round(start, 3),
                    end=round(end, 3),
                    confidence=max(0.0, min(1.0, float(cand.get("p", 0.25)))),
                    ad_type="sponsor_ad",
                    reason="adstrip near-miss candidate",
                    borderline=True,
                )
            )

        return DetectionReport(
            backend=self.name,
            spans=spans,
            runtime_seconds=dt,
            inference_seconds=dt,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            model=f"adstrip (whisper={self.whisper_model})",
            candidates=candidates,
            metadata={
                "duration": payload.get("duration"),
                "segments": payload.get("segments"),
                "kept_spans": kept_spans,
            },
        )
