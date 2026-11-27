"""Azure OpenAI batch-transcription ASR adapter.

Same public shape as `WhisperASR` (`.transcribe(pcm, language, interim) -> ASRResult`)
so `pipeline.Session` can hold either one without a type switch. REST-batch
path: one HTTP POST per finalised VAD segment. Interim ASR is intentionally a
no-op here — resending the growing buffer every ~600 ms burns tokens for
revision work the final will do anyway.

Errors from Azure (auth, rate limit, transient 5xx) are logged and swallowed
into an empty `ASRResult`. The pipeline keeps accepting audio and simply
produces no caption for the failed segment; next segment retries cleanly.
"""
from __future__ import annotations

import io
import logging
import time

import numpy as np

from .asr import ASRResult
from .config import Settings

log = logging.getLogger(__name__)


class AzureOpenAITranscribeASR:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # Lazy-import keeps pytest happy in environments that don't have the
        # `openai` wheel installed yet (local-mode CI).
        from openai import AzureOpenAI

        # Prefer Entra ID token when provided (some enterprise resources set
        # `disableLocalAuth=true` and reject API keys with 403). Fall back to
        # api_key for the common / public case.
        auth_kwargs: dict[str, str] = {}
        if settings.azure_openai_ad_token:
            auth_kwargs["azure_ad_token"] = settings.azure_openai_ad_token
            auth_mode = "entra-id"
        else:
            auth_kwargs["api_key"] = settings.azure_openai_api_key or ""
            auth_mode = "api-key"

        self._client = AzureOpenAI(
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
            **auth_kwargs,
        )
        self._deployment = settings.azure_asr_deployment
        log.info(
            "azure ASR ready endpoint=%s deployment=%s api_version=%s auth=%s",
            settings.azure_openai_endpoint,
            self._deployment,
            settings.azure_openai_api_version,
            auth_mode,
        )

    def transcribe(
        self,
        pcm_f32: np.ndarray,
        language: str | None = None,
        interim: bool = False,
    ) -> ASRResult:
        t0 = time.perf_counter()

        # REST-batch mode: interim captions are unsupported by design.
        # Session._emit_interim already short-circuits when `supports_interim_asr`
        # is False; this guard is a belt + braces for direct callers.
        if interim:
            return ASRResult(text="", language=language, latency_ms=0.0, interim=True)

        if pcm_f32.size == 0:
            return ASRResult(text="", language=language, latency_ms=0.0, interim=False)

        wav_bytes = self._pcm_to_wav_bytes(pcm_f32, self.settings.sample_rate)

        try:
            resp = self._client.audio.transcriptions.create(
                file=("seg.wav", wav_bytes, "audio/wav"),
                model=self._deployment,
                language=language or None,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("azure transcribe failed: %s", exc)
            return ASRResult(text="", language=language, latency_ms=0.0, interim=False)

        text = getattr(resp, "text", "") or ""
        detected = getattr(resp, "language", None) or language
        return ASRResult(
            text=text.strip(),
            language=detected,
            latency_ms=(time.perf_counter() - t0) * 1000,
            interim=False,
        )

    @staticmethod
    def _pcm_to_wav_bytes(pcm_f32: np.ndarray, sample_rate: int) -> bytes:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, pcm_f32, sample_rate, subtype="PCM_16", format="WAV")
        return buf.getvalue()
