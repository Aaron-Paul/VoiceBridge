"""Pre-fetch Faster-Whisper and NLLB-200 weights into the models volume.

Invoked on first boot (and by `docker compose run --rm app python scripts/download_models.py`
when you want to warm a demo machine). Safe to re-run — HF cache dedupes.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from server.app.config import get_settings

log = logging.getLogger("download_models")


def fetch_whisper(settings) -> None:
    from faster_whisper import WhisperModel

    from server.app.asr import resolve_whisper_model

    model_id = resolve_whisper_model(settings.asr_model)
    log.info("fetching Faster-Whisper: %s (resolved=%s)", settings.asr_model, model_id)
    WhisperModel(
        model_id,
        device="cpu",                 # download-only; CPU avoids CUDA at script time
        compute_type="int8",
        download_root=str(settings.models_dir / "whisper"),
    )


def fetch_nllb(settings) -> None:
    from huggingface_hub import snapshot_download

    repo = f"facebook/{settings.mt_model}"
    log.info("fetching MT: %s", repo)
    snapshot_download(
        repo_id=repo,
        cache_dir=str(settings.models_dir / "hf"),
    )

    # Convert to CTranslate2 format if not already present.
    out = settings.models_dir / "nllb_ct2"
    if out.exists():
        log.info("CT2 model already converted at %s", out)
        return
    try:
        from ctranslate2.converters import TransformersConverter

        log.info("converting NLLB → CTranslate2 at %s", out)
        TransformersConverter(repo).convert(str(out), quantization="int8_float16")
    except Exception as exc:  # noqa: BLE001
        log.warning("CT2 conversion skipped (%s); runtime will fall back to HF path", exc)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    Path(settings.models_dir).mkdir(parents=True, exist_ok=True)
    fetch_whisper(settings)
    fetch_nllb(settings)
    log.info("done. models cached under %s", settings.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
