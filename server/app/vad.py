"""Silero VAD wrapper + segment boundary logic.

Transport layer gives us 20 ms frames (320 samples @ 16 kHz).
Silero at 16 kHz requires fixed 512-sample windows (= 32 ms), so we buffer
incoming frames and call Silero only when we have a full window. Speech
state updates at 32 ms resolution; segment timing still anchors to the
20 ms input clock so timestamps are consistent with the transport.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


SILERO_WINDOW = 512          # samples at 16 kHz; fixed by Silero


@dataclass
class VADConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    speech_threshold: float = 0.5
    hangover_ms: int = 400          # trailing silence before closing a segment
    min_segment_ms: int = 300       # drop blips shorter than this
    max_segment_ms: int = 12000     # force-flush very long utterances


@dataclass
class _Open:
    started_frame: int
    audio: list[np.ndarray] = field(default_factory=list)
    silence_frames: int = 0


@dataclass
class Segment:
    pcm: np.ndarray      # float32 in [-1, 1], concatenated input frames
    t_start: float
    t_end: float


class SileroVAD:
    """Yields completed speech Segments as 20 ms frames arrive."""

    def __init__(self, cfg: VADConfig | None = None):
        self.cfg = cfg or VADConfig()
        self.frame_samples = int(self.cfg.sample_rate * self.cfg.frame_ms / 1000)
        self._frame_idx = 0
        self._open: _Open | None = None
        self._window_buf = np.empty(0, dtype=np.float32)
        self._last_prob = 0.0
        # Lazy import so test harness can stub without silero-vad installed.
        from silero_vad import load_silero_vad  # type: ignore

        self._model = load_silero_vad(onnx=True)

    def _probe(self, frame_f32: np.ndarray) -> float:
        """Append one input frame to the window buffer; run Silero when full.
        Returns the most recent speech probability (held between windows)."""
        import torch

        self._window_buf = np.concatenate((self._window_buf, frame_f32))
        while self._window_buf.shape[0] >= SILERO_WINDOW:
            chunk = self._window_buf[:SILERO_WINDOW]
            self._window_buf = self._window_buf[SILERO_WINDOW:]
            with torch.inference_mode():
                t = torch.from_numpy(chunk.copy())
                self._last_prob = float(self._model(t, self.cfg.sample_rate).item())
        return self._last_prob

    def push(self, frame_f32: np.ndarray) -> list[Segment]:
        out: list[Segment] = []
        if frame_f32.shape[0] != self.frame_samples:
            return out  # drop malformed frame

        is_speech = self._probe(frame_f32) >= self.cfg.speech_threshold
        hangover_frames = self.cfg.hangover_ms // self.cfg.frame_ms
        max_frames = self.cfg.max_segment_ms // self.cfg.frame_ms

        if self._open is None and is_speech:
            self._open = _Open(started_frame=self._frame_idx)
            log.info("seg open at %.2fs", self._frame_idx * self.cfg.frame_ms / 1000)

        if self._open is not None:
            self._open.audio.append(frame_f32)
            self._open.silence_frames = 0 if is_speech else self._open.silence_frames + 1
            length = len(self._open.audio)
            if self._open.silence_frames >= hangover_frames or length >= max_frames:
                dur_s = len(self._open.audio) * self.cfg.frame_ms / 1000
                reason = "hangover" if self._open.silence_frames >= hangover_frames else "maxlen"
                log.info("seg close at %.2fs (dur %.2fs, %s)",
                         (self._frame_idx + 1) * self.cfg.frame_ms / 1000,
                         dur_s, reason)
                seg = self._finalise(self._open)
                self._open = None
                if seg is not None:
                    out.append(seg)

        self._frame_idx += 1
        return out

    def _finalise(self, op: _Open) -> Segment | None:
        total_ms = len(op.audio) * self.cfg.frame_ms
        if total_ms < self.cfg.min_segment_ms:
            return None
        pcm = np.concatenate(op.audio)
        return Segment(
            pcm=pcm,
            t_start=op.started_frame * self.cfg.frame_ms / 1000,
            t_end=(op.started_frame + len(op.audio)) * self.cfg.frame_ms / 1000,
        )
