"""Per-session orchestration: audio frames → VAD → ASR → MT → caption frames.

A Session owns one VAD state. ASR and MT models are shared across sessions
(expensive to load; thread-safe-enough at hackathon scale).

Caption framing: each VAD segment gets a stable id. We emit an interim frame
every ~INTERIM_EVERY input frames while the segment is still open, then a
final frame when VAD closes it. The client keys on `id`, so the final
overwrites the interim in place without flicker.

reconfigure(): a mid-session config change buffers the new src/tgt lang pair
and applies it after the current segment finalises. This keeps the open
hypothesis coherent (no mid-sentence language switch).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from .asr import WhisperASR
from .config import Settings
from .mt import NLLBTranslator
from .schemas import CaptionFrame
from .vad import SileroVAD, VADConfig

log = logging.getLogger(__name__)

Emit = Callable[[CaptionFrame], Awaitable[None]]


def _device_label(settings: Settings) -> str:
    if settings.mode == "azure":
        return f"azure:{settings.azure_asr_deployment}"
    return "cuda:0" if settings.device == "cuda" else settings.device


@dataclass
class PipelineMetrics:
    started_at: float = field(default_factory=time.time)
    segments: int = 0
    dropped: int = 0
    asr_latencies_ms: list[float] = field(default_factory=list)
    mt_latencies_ms: list[float] = field(default_factory=list)

    def record_asr(self, ms: float) -> None:
        self._push(self.asr_latencies_ms, ms)

    def record_mt(self, ms: float) -> None:
        self._push(self.mt_latencies_ms, ms)

    @staticmethod
    def _push(buf: list[float], ms: float) -> None:
        buf.append(ms)
        if len(buf) > 500:
            del buf[: len(buf) - 500]


class Session:
    def __init__(
        self,
        settings: Settings,
        asr: WhisperASR,
        mt: NLLBTranslator,
        emit: Emit,
        metrics: PipelineMetrics,
        src_lang: str | None,
        tgt_lang: str,
    ) -> None:
        self.settings = settings
        self.asr = asr
        self.mt = mt
        self.emit = emit
        self.metrics = metrics
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self._device = _device_label(settings)
        # Azure REST batch mode has no useful interim ASR path (one HTTP POST
        # per growing buffer would burn tokens on revisions the final will do
        # anyway). Local mode keeps the ~600 ms interim cadence.
        self._supports_interim_asr = settings.mode != "azure"
        self.vad = SileroVAD(VADConfig(
            sample_rate=settings.sample_rate,
            frame_ms=settings.frame_ms,
        ))
        self._open_id: str | None = None
        self._open_pcm: list[np.ndarray] = []
        self._frames_since_interim = 0
        # ~600 ms of interim cadence; at 20 ms frames → 30.
        self._interim_every = max(1, 600 // max(1, settings.frame_ms))
        self._pending_cfg: tuple[str | None, str] | None = None
        self._lock = asyncio.Lock()

    def reconfigure(self, src_lang: str | None, tgt_lang: str) -> None:
        """Buffer a new lang pair. Applied after the current segment closes."""
        self._pending_cfg = (src_lang, tgt_lang)
        log.info("session reconfigure queued src=%s tgt=%s", src_lang, tgt_lang)

    def _maybe_apply_pending(self) -> None:
        if self._pending_cfg is None:
            return
        self.src_lang, self.tgt_lang = self._pending_cfg
        self._pending_cfg = None
        log.info("session reconfigure applied src=%s tgt=%s", self.src_lang, self.tgt_lang)

    async def push_pcm(self, frame_f32: np.ndarray) -> None:
        if frame_f32.size == 0:
            self.metrics.dropped += 1
            return

        if self._open_id is None:
            self._open_id = uuid.uuid4().hex[:8]
        self._open_pcm.append(frame_f32)
        self._frames_since_interim += 1

        completed = self.vad.push(frame_f32)

        if self._frames_since_interim >= self._interim_every and not completed:
            self._frames_since_interim = 0
            await self._emit_interim()

        for seg in completed:
            await self._emit_final(seg.pcm, seg.t_start, seg.t_end)
            self._open_id = None
            self._open_pcm.clear()
            self._frames_since_interim = 0
            self._maybe_apply_pending()

    async def _emit_interim(self) -> None:
        if not self._supports_interim_asr:
            return
        if not self._open_pcm or self._open_id is None:
            return
        pcm = np.concatenate(self._open_pcm)
        async with self._lock:
            res = await asyncio.to_thread(
                self.asr.transcribe, pcm, self.src_lang, True,
            )
        self.metrics.record_asr(res.latency_ms)
        if not res.text:
            return

        # wait-k streaming MT on the partial transcript. Falls back to
        # None when the hypothesis is shorter than k content tokens —
        # the client keeps whatever target it last had for this id.
        tgt_text: str | None = None
        mt_res = await asyncio.to_thread(
            self.mt.translate_streaming,
            res.text, res.language or "en", self.tgt_lang, self.settings.wait_k,
        )
        self.metrics.record_mt(mt_res.latency_ms)
        if mt_res.text:
            tgt_text = mt_res.text

        await self.emit(CaptionFrame(
            id=self._open_id,
            state="interim",
            src_lang=res.language,
            tgt_lang=self.tgt_lang,
            src_text=res.text,
            tgt_text=tgt_text,
            t_start=0.0,
            t_end=0.0,
            device=self._device,
        ))

    async def _emit_final(self, pcm: np.ndarray, t_start: float, t_end: float) -> None:
        seg_id = self._open_id or uuid.uuid4().hex[:8]
        async with self._lock:
            asr_res = await asyncio.to_thread(
                self.asr.transcribe, pcm, self.src_lang, False,
            )
        self.metrics.record_asr(asr_res.latency_ms)

        tgt_text: str | None = None
        if asr_res.text:
            mt_res = await asyncio.to_thread(
                self.mt.translate, asr_res.text, asr_res.language or "en", self.tgt_lang,
            )
            self.metrics.record_mt(mt_res.latency_ms)
            tgt_text = mt_res.text

        self.metrics.segments += 1
        await self.emit(CaptionFrame(
            id=seg_id,
            state="final",
            src_lang=asr_res.language,
            tgt_lang=self.tgt_lang,
            src_text=asr_res.text,
            tgt_text=tgt_text,
            t_start=t_start,
            t_end=t_end,
            device=self._device,
        ))
