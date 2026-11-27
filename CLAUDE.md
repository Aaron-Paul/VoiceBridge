# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

VoiceBridge is a hackathon build: a 100% local, zero-key, zero-cost live voice-to-text + translation subtitle web app. Browser mic → WebSocket → Silero VAD → Faster-Whisper ASR → NLLB-200 MT → WebSocket → browser subtitle renderer. Everything runs on the user's machine.

## Hard rules (submission spec — breaking any of these disqualifies the build)

1. **Public repo starts with one command.** `docker compose up` must open a working app at `http://localhost:8000`. Do not add install steps a judge has to run first.
2. **No secret keys required to start.** `.env.example` holds only tuning knobs (`DEVICE`, `MT_MODEL`, `BEAM_SIZE`, `WAIT_K`). Any feature that would need a key must render a visible "key not set" disabled state, never crash or block boot.
3. **≥300 lines of hand-written code.** Budget is ~870 LOC of original glue (wrappers, caption framing, client). Library calls and config files don't count. Don't replace original code with a thin call to someone else's starter.
4. Demo is a ≤3 min YouTube video; pitch is a PDF whose *text* is judged.

## Target hardware (T1)

NVIDIA RTX A2000 8 GB Laptop GPU, i7-12800H, 32 GB RAM. Everything is sized to fit 8 GB VRAM — Faster-Whisper large-v3-turbo (~4 GB) + NLLB-200 distilled 600M (~0.8 GB). Target p50 latency ~1 s. A CPU fallback (`docker-compose.cpu.yml`, Faster-Whisper medium INT8) exists so judges without an NVIDIA GPU can still boot the app.

## Commands

```bash
# GPU (default)
docker compose up

# CPU fallback — for judges without NVIDIA GPU
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up

# Pre-download models to the shared volume (runs automatically on first boot; this is for warming CI/demo machines)
docker compose run --rm app python scripts/download_models.py

# Tests (smoke test over a short WAV)
docker compose run --rm app pytest server/tests -q

# Single test (by node id or by keyword)
docker compose run --rm app pytest server/tests/test_pipeline.py::test_wav_roundtrip -q
docker compose run --rm app pytest -k reconfigure -q

# Local dev without Docker — optional, for fast iteration only.
# CI and the demo path are always Docker. Assumes CUDA toolkit + ffmpeg + Python 3.11 on host.
pip install -e .
uvicorn server.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Models cache to the `models:` named volume so the ~3 GB first-run download persists across `up/down` cycles.

## WebSocket protocol

```
client → server (text JSON, on connect and on every picker change):
  {"type": "config", "src_lang": "en" | null, "tgt_lang": "eng_Latn"}

client → server (binary):
  raw Int16 PCM @ 16 kHz mono; frame boundary = 20 ms (320 samples).
  Clients may batch; the server slices to 20 ms boundaries before VAD.

server → client (text JSON, CaptionFrame):
  {
    "type": "caption",
    "id": "ab12cd34",
    "state": "interim" | "final",
    "src_lang": "en",
    "tgt_lang": "hin_Deva",
    "src_text": "...",
    "tgt_text": "..." | null,
    "t_start": 12.3,
    "t_end": 14.1,
    "device": "cuda:0" | "cpu"
  }
```

Mid-session `config` messages call `Session.reconfigure()`; the new lang pair is buffered and applied after the current segment finalises (never mid-sentence).

## Architecture

Single-process FastAPI app. One WebSocket per browser session at `ws://localhost:8000/ws`.

```
Browser mic (PCM frames, 16 kHz mono)
   │
   ▼
server/app/main.py          FastAPI + WebSocket endpoint; also serves client/ as static files
   │
   ▼
server/app/pipeline.py      Orchestrates per-session audio → VAD → ASR → MT → caption framing
   │        │        │
   │        │        └────► server/app/mt.py       NLLB-200 (CTranslate2) with lang-code mapping
   │        └─────────────► server/app/asr.py      Faster-Whisper streaming wrapper
   └──────────────────────► server/app/vad.py      Silero VAD segment boundary logic
                                │
                                ▼
                            server/app/schemas.py  Pydantic caption-frame models (interim/final + stable IDs)
```

**Caption framing is the heart of the original code.** Each segment gets a stable ID; interim frames are overwritten by later interim frames and finally by a final frame with the same ID. The client keys on ID, not position, so late corrections don't flicker.

Audio arrives in 20 ms frames (320 samples @ 16 kHz) but Silero VAD requires 512-sample (32 ms) windows. `vad.py` buffers inputs and runs Silero at its native window size; segment timestamps stay anchored to the 20 ms input clock so they match the transport.

`DEVICE=cuda` is displayed as `cuda:0` in both the startup banner and every `CaptionFrame.device` field. The `_device_label()` helper in `server/app/pipeline.py` and `server/app/main.py` does this mapping — deliberate, so the wire protocol gives the client a device identifier it can show verbatim. Don't "simplify" it back to raw `cuda`.

**Config lives in `server/app/config.py`**, env-driven. `health.py` exposes `/health` (model-load check) and `/metrics` (JSON counters — latency p50/p95, segments/min, dropped frames). Stdout logs only; no Prometheus.

## Deliberate scope cuts — do NOT add these back without a reason

These were considered and cut to fit a weekend build. If a future change tries to reintroduce one, challenge it:

- Opus-MT router alongside NLLB — V2 polish, not hackathon-critical. (The MT layer is still structured so a single-file swap to Opus-MT is possible; that's the resilience story, not an immediate feature.)
- React / Vite / any frontend build step — vanilla HTML+JS keeps the Docker image small and the judge path short.
- Prometheus / Grafana — stdout + `/metrics` JSON is enough.
- SeamlessStreaming end-to-end — needs 12 GB VRAM, won't fit A2000.
- Tauri / desktop packaging — Docker is the deliverable.
- Multi-user / Redis / session persistence — single session per container is the demo scope.

## No-API-key contract (visible compliance)

There is one "Premium translation" toggle in the UI that would use an LLM provider if a key were set. Default is unset → renders disabled with text "Premium translation unavailable (no API key set)". This is intentional (~15 LOC) to demonstrate we understood the rule. Do not remove it and do not make it required.

## LOC budget

~1,190 LOC of original code across `server/` + `client/` + `scripts/`, well above the 300 floor. Keep original glue original — don't paste large chunks from upstream examples.

## Dual-mode (local vs azure)

Two shipped paths, selected by the `MODE` env var:

- `MODE=local` (default) — Faster-Whisper + NLLB-200 CT2, everything on device, no keys. This is the judge path and the submission-compliant one.
- `MODE=azure` — Azure OpenAI deployments: `gpt-4o-transcribe-diarize` for ASR, `gpt-4.1-mini` for MT. Requires `AZURE_OPENAI_ENDPOINT` + one of (`AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_AD_TOKEN`). The token path is for resources with `disableLocalAuth=true` (enterprise-locked keys); fetch it on the host with `az account get-access-token --resource https://cognitiveservices.azure.com --query accessToken -o tsv`. Entra ID tokens live ~1 hour; `docker compose restart` refreshes. Intentionally accepts credentials because this path only exists to work around networks that block `huggingface.co` — dev / alt-demo path, not the shipped default.

The two paths share one `Session` because the pipeline is polymorphic over the ASR / MT objects — `server/app/pipeline.py` only calls `.transcribe(...)` and `.translate(...)` / `.translate_streaming(...)`. The factory in `server/app/main.py:lifespan` picks the implementation at boot based on `settings.mode`.

Behavioural differences in `MODE=azure`:
- No interim ASR captions (REST-batch re-POSTing a growing buffer would burn tokens on revision work the final will redo). `Session._emit_interim` short-circuits when `settings.mode == "azure"`.
- `CaptionFrame.device` reads `azure:<deployment>` (e.g. `azure:gpt-4o-transcribe-diarize`) so the client surfaces it verbatim.
- VAD still runs locally — it's how we decide when to fire the REST call.

Reserved for a follow-up commit: `AZURE_ASR_STREAMING=1` opens a WS realtime connection to `gpt-realtime`. The env var is wired through now; the client is not.

Hard-rule compliance check: default `MODE=local` still obeys "no secret keys required to start" — the Azure block in `.env.example` is commented out and `.env` is gitignored. `docker compose up` on a vanilla checkout boots in local mode.

## Build workflow

Work is sequenced in 8 steps: scaffold → audio capture → VAD → ASR → MT → UI polish → CPU fallback → README/tag. Each step ends with a conventional commit (`feat:` / `fix:` / `chore:`). Re-enter plan mode only if a step reveals a design question not covered here or in the plan file.

**Progress so far:** Steps 1–5 complete. Audio frames/sec logging is in `main.py`; VAD boundary logs (`seg open … / seg close …`) are in `vad.py`; ASR fires interim and final via `pipeline.Session`; MT is wait-k streaming on interim (`mt.NLLBTranslator.translate_streaming`, k = `settings.wait_k`, default 3) and full re-translate on final. Remaining: Step 6 (UI polish — most already covered in step 1), Step 7 (end-to-end CPU fallback run), Step 8 (README polish + `git tag v0.1.0`).

## Spec deviations (intentional, document on sight)

- **Model fetch:** spec parenthetical says "convert NLLB at Docker build time"; we fetch at first run via `scripts/download_models.py` and cache in the `models:` volume. Keeps image ~500 MB vs ~6 GB; `docker build` stays snappy; subsequent `docker compose up` is instant.
- **Smoke-test fixture:** spec calls for a bundled short WAV; `test_wav_roundtrip` synthesizes a 1 s 16 kHz tone with numpy and writes it to tmp. Avoids committing a binary blob, keeps the test deterministic, costs nothing at runtime.
- **Azure mode exists:** see the "Dual-mode" section above. Intentionally accepts API keys when `MODE=azure`, which deviates from "no keys to start." The deviation is scoped to an alternate code path; the default still obeys the rule, so judges running `docker compose up` on a vanilla checkout hit the local, key-free path.
- **Dev-only corp-CA bundle:** on a dev machine behind a TLS-inspecting proxy (Zscaler/Netskope/etc.), pip and huggingface_hub fail with `CERTIFICATE_VERIFY_FAILED` because the fresh Ubuntu container doesn't trust the proxy's root CA. Workaround: dump the Windows trust store to `ca-bundle.pem` (gitignored) with the PowerShell one-liner below, then `docker compose up --build`. The Dockerfile detects the file and merges it into the system trust store. On machines without a proxy (judges, CI, GitHub Actions), the file is absent, the merge is skipped, and the build proceeds normally.
  ```powershell
  $seen=@{}; $lines=New-Object System.Collections.Generic.List[string];
  'Cert:\LocalMachine\Root','Cert:\LocalMachine\CA','Cert:\CurrentUser\Root','Cert:\CurrentUser\CA' |
    ForEach-Object { Get-ChildItem $_ -EA SilentlyContinue } |
    ForEach-Object {
      if (-not $seen.ContainsKey($_.Thumbprint)) {
        $seen[$_.Thumbprint]=$true
        $lines.Add('-----BEGIN CERTIFICATE-----')
        $lines.Add([Convert]::ToBase64String($_.RawData,'InsertLineBreaks'))
        $lines.Add('-----END CERTIFICATE-----')
      }
    };
  $lines | Out-File ca-bundle.pem -Encoding ASCII
  ```

## Judge experience target

Under 5 minutes from `git clone` to seeing captions on the judge's own voice on a first-run GPU machine (download-bound). Startup banner must read e.g. `VoiceBridge ready on http://localhost:8000 (device=cuda:0, ASR=large-v3-turbo, MT=nllb-200-600M)` so the judge sees life in logs before opening the browser.
