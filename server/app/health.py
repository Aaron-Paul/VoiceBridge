from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from .config import get_settings
from .schemas import MetricsSnapshot

router = APIRouter()


def _p(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


@router.get("/health")
def health(request: Request) -> Response:
    ok = getattr(request.app.state, "models_ready", False)
    if not ok:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return JSONResponse(status_code=200, content={"status": "ok"})


@router.get("/metrics")
def metrics(request: Request) -> MetricsSnapshot:
    s = get_settings()
    m = getattr(request.app.state, "metrics", None)
    now = time.time()
    uptime = (now - m.started_at) if m else 0.0
    per_min = (m.segments / uptime * 60.0) if (m and uptime > 0) else 0.0
    return MetricsSnapshot(
        uptime_s=uptime,
        segments_total=m.segments if m else 0,
        segments_per_min=per_min,
        asr_latency_ms_p50=_p(m.asr_latencies_ms, 0.5) if m else 0.0,
        asr_latency_ms_p95=_p(m.asr_latencies_ms, 0.95) if m else 0.0,
        mt_latency_ms_p50=_p(m.mt_latencies_ms, 0.5) if m else 0.0,
        mt_latency_ms_p95=_p(m.mt_latencies_ms, 0.95) if m else 0.0,
        dropped_frames=m.dropped if m else 0,
        device=s.device,
        asr_model=s.asr_model,
        mt_model=s.mt_model,
        premium_enabled=s.premium_enabled,
    )
