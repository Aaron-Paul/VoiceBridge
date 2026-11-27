from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .asr import WhisperASR
from .config import get_settings
from .health import router as health_router
from .mt import NLLBTranslator
from .pipeline import PipelineMetrics, Session
from .schemas import CaptionFrame, StatusFrame

CLIENT_DIR = Path(__file__).resolve().parents[2] / "client"
log = logging.getLogger("voicebridge")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    app.state.settings = settings
    app.state.metrics = PipelineMetrics()

    if settings.mode == "azure":
        # Azure path: cheap constructors, no model download, no asyncio.to_thread.
        from .azure_asr import AzureOpenAITranscribeASR
        from .azure_mt import AzureOpenAIChatTranslator

        log.info("initialising Azure clients (endpoint=%s)…", settings.azure_openai_endpoint)
        app.state.asr = AzureOpenAITranscribeASR(settings)
        app.state.mt = AzureOpenAIChatTranslator(settings)
        asr_label = f"azure/{settings.azure_asr_deployment}"
        mt_label = f"azure/{settings.azure_mt_deployment}"
        device_label = f"azure:{settings.azure_asr_deployment}"
    else:
        log.info("loading local models (device=%s)…", settings.device)
        app.state.asr = await asyncio.to_thread(WhisperASR, settings)
        app.state.mt = await asyncio.to_thread(NLLBTranslator, settings)
        asr_label = settings.asr_model
        mt_label = settings.mt_model
        device_label = "cuda:0" if settings.device == "cuda" else settings.device

    app.state.models_ready = True
    log.info(
        "VoiceBridge ready on http://localhost:8000 (mode=%s, device=%s, ASR=%s, MT=%s)",
        settings.mode, device_label, asr_label, mt_label,
    )
    yield


app = FastAPI(title="VoiceBridge", lifespan=lifespan)
app.include_router(health_router)

if CLIENT_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(CLIENT_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(CLIENT_DIR / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    settings = ws.app.state.settings
    asr: WhisperASR = ws.app.state.asr
    mt: NLLBTranslator = ws.app.state.mt
    metrics: PipelineMetrics = ws.app.state.metrics

    frame_samples = settings.sample_rate * settings.frame_ms // 1000
    frames_this_window = 0
    last_log = time.time()

    async def send_caption(f: CaptionFrame) -> None:
        await ws.send_text(f.model_dump_json())

    session: Session | None = None
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text"):
                payload = json.loads(msg["text"])
                if payload.get("type") == "config":
                    src = payload.get("src_lang")
                    tgt = payload.get("tgt_lang", "eng_Latn")
                    if session is None:
                        session = Session(
                            settings=settings,
                            asr=asr,
                            mt=mt,
                            emit=send_caption,
                            metrics=metrics,
                            src_lang=src,
                            tgt_lang=tgt,
                        )
                        await ws.send_text(StatusFrame(message="ready").model_dump_json())
                        log.info("session open src=%s tgt=%s", src, tgt)
                    else:
                        session.reconfigure(src, tgt)
                        await ws.send_text(
                            StatusFrame(message=f"reconfigured src={src} tgt={tgt}").model_dump_json()
                        )

            elif msg.get("bytes") and session is not None:
                pcm16 = np.frombuffer(msg["bytes"], dtype=np.int16)
                pcm_f32 = pcm16.astype(np.float32) / 32768.0
                for i in range(0, pcm_f32.shape[0] - frame_samples + 1, frame_samples):
                    await session.push_pcm(pcm_f32[i : i + frame_samples])
                    frames_this_window += 1

                now = time.time()
                if now - last_log >= 2.0:
                    rate = frames_this_window / (now - last_log)
                    log.info("frames: %.1f/s", rate)
                    frames_this_window = 0
                    last_log = now
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        log.exception("ws error: %s", exc)
        try:
            await ws.send_text(StatusFrame(message=str(exc), level="error").model_dump_json())
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass
        log.info("session closed")
