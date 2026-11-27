from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# Client → server

class ConfigMessage(BaseModel):
    """Sent on connect and whenever the user switches a language picker.
    A second ConfigMessage mid-session calls Session.reconfigure(); the
    change applies to the next VAD segment, not the open one."""
    type: Literal["config"] = "config"
    src_lang: str | None = None     # None = Whisper autodetect; otherwise ISO-639-1
    tgt_lang: str = "eng_Latn"      # FLORES code


# Server → client

class CaptionFrame(BaseModel):
    """One subtitle segment. Client keys on `id`; later frames with the same id
    overwrite earlier ones. `state="final"` locks the frame."""
    type: Literal["caption"] = "caption"
    id: str
    state: Literal["interim", "final"]
    src_lang: str | None = None
    tgt_lang: str
    src_text: str
    tgt_text: str | None = None
    t_start: float
    t_end: float
    device: str


class StatusFrame(BaseModel):
    type: Literal["status"] = "status"
    message: str
    level: Literal["info", "warn", "error"] = "info"


class MetricsSnapshot(BaseModel):
    uptime_s: float
    segments_total: int
    segments_per_min: float
    asr_latency_ms_p50: float = 0.0
    asr_latency_ms_p95: float = 0.0
    mt_latency_ms_p50: float = 0.0
    mt_latency_ms_p95: float = 0.0
    dropped_frames: int = 0
    device: str
    asr_model: str
    mt_model: str
    premium_enabled: bool = Field(default=False)
