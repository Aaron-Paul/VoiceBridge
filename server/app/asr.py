"""Faster-Whisper streaming wrapper.

Faster-Whisper is not truly streaming — it transcribes a segment at a time.
We call it on each finalised VAD segment and also, optionally, on an open
segment's growing buffer to emit interim hypotheses.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .config import Settings

log = logging.getLogger(__name__)


@dataclass
class ASRResult:
    text: str
    language: str | None
    latency_ms: float
    interim: bool


# Faster-Whisper's built-in shortcut list predates the turbo release and
# doesn't recognise "large-v3-turbo". The weights do exist on HF, but only
# under community CT2 repos. Map the spec-friendly key to one of those.
WHISPER_MODEL_ALIASES: dict[str, str] = {
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
}


def resolve_whisper_model(name: str) -> str:
    return WHISPER_MODEL_ALIASES.get(name, name)


class WhisperASR:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = self._load()

    def _load(self):
        from faster_whisper import WhisperModel

        compute_type = self.settings.asr_compute_type
        if self.settings.device == "cpu" and compute_type == "float16":
            compute_type = "int8"  # float16 on CPU is unsupported

        model_id = resolve_whisper_model(self.settings.asr_model)
        log.info(
            "loading ASR model=%s (resolved=%s) device=%s compute_type=%s",
            self.settings.asr_model, model_id, self.settings.device, compute_type,
        )
        return WhisperModel(
            model_id,
            device=self.settings.device,
            compute_type=compute_type,
            download_root=str(self.settings.models_dir / "whisper"),
        )

    def transcribe(
        self,
        pcm_f32: np.ndarray,
        language: str | None = None,
        interim: bool = False,
    ) -> ASRResult:
        t0 = time.perf_counter()
        # Beam of 1 on interim frames to keep latency flat; configured beam on finals.
        beam = 1 if interim else self.settings.beam_size
        segments, info = self._model.transcribe(
            pcm_f32,
            language=language,
            beam_size=beam,
            vad_filter=False,          # VAD is already upstream
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return ASRResult(
            text=text,
            language=info.language if info else language,
            latency_ms=(time.perf_counter() - t0) * 1000,
            interim=interim,
        )
