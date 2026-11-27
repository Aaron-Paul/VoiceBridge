# Architecture (one-pager)

## Flow

```
Browser mic
  │  ScriptProcessor → Float32 PCM @ device rate (usually 48 kHz)
  │  Linear-resample → Int16 PCM @ 16 kHz, flushed every 100 ms
  ▼
WebSocket /ws   (binary frames = audio; text frames = control)
  ▼
server/app/main.py
  ├─ "start" JSON → open a Session
  ├─ binary → session.push_pcm() in 30 ms frames
  └─ "stop" JSON → drop Session
  ▼
server/app/pipeline.py  (Session)
  ├─ Silero VAD closes speech segments (~400 ms hangover)
  ├─ Interim ASR every ~600 ms on the open buffer (beam=1)
  └─ Final ASR + NLLB-200 translation on segment close
  ▼
CaptionFrame JSON  (id, state, src_text, tgt_text, src_lang, tgt_lang, t_start, t_end, device)
  ▼
Browser caption renderer
  └─ Keys on `id`; later frames overwrite earlier in place
     → interim text is replaced by final text with no flicker
```

## Why a cascade (ASR → MT), not end-to-end

- Fits the 8 GB VRAM budget (Whisper ~4 GB + NLLB ~0.8 GB).
- Lets us swap either leg independently (Whisper ↔ Moonshine/Parakeet; NLLB ↔ Opus-MT).
- Stable text IDs make the interim/final dance clean — hard to express in a single E2E model.

## Why vanilla JS, not React

- No bundler step → 1-file-change loops, tiny Docker image, no `npm install` for a judge.
- Zero framework knowledge required to understand the client.

## Latency budget (T1, RTX A2000 8 GB, CUDA)

| Stage | Target p50 |
|---|---|
| Mic → server | ~100 ms (flush interval) |
| VAD + framing | ~30 ms |
| ASR (segment) | ~400 ms |
| MT (sentence) | ~250 ms |
| Server → client | ~20 ms |
| **End-to-end** | **~800–1000 ms** |

Interim captions appear sooner (~500 ms after onset) and are overwritten by the final.

## Files and responsibilities

- `main.py` — FastAPI app, lifespan loads models once, WS endpoint per session.
- `pipeline.py` — Session owns VAD state, orchestrates ASR + MT, emits CaptionFrames.
- `vad.py` — Silero VAD wrapper + segment boundary logic (hangover, min/max length).
- `asr.py` — Faster-Whisper wrapper; configurable device + compute type.
- `mt.py` — NLLB-200 via CTranslate2 + Whisper→NLLB language-code mapping.
- `schemas.py` — Pydantic models for every frame on the wire.
- `config.py` — env-driven settings; `premium_enabled` is the one feature flag.
- `health.py` — `/health` (ready?) and `/metrics` (JSON counters, p50/p95 latencies).
