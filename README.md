# VoiceBridge

Live voice-to-text and translation subtitles, running entirely on your own machine. No cloud, no API keys, no per-minute cost. Open-weight models, CUDA-accelerated, ~1 second latency on a laptop RTX GPU.

## One-command start

```bash
docker compose up
```

Then open http://localhost:8000.

First boot downloads ~3 GB of model weights into a named Docker volume (`models:`). Subsequent starts are fast.

### No NVIDIA GPU?

A CPU fallback (Faster-Whisper medium INT8, higher latency) ships as an override:

```bash
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up
```

## What it does

- Captures microphone audio in the browser.
- Streams PCM frames to a FastAPI WebSocket.
- Server-side Silero VAD segments speech.
- Faster-Whisper (`large-v3-turbo`, 99 languages) transcribes each segment, emitting interim + final frames.
- NLLB-200 distilled 600M translates the final transcript into the user's target language.
- Interim frames are overwritten in place by stable ID, so late corrections don't flicker.

## Hardware

Designed for and tested on: NVIDIA RTX A2000 8 GB Laptop GPU, i7-12800H, 32 GB RAM. Anything with ≥8 GB VRAM and a modern CUDA driver should work.

## Licensing of bundled models

| Model | License | Note |
|---|---|---|
| Faster-Whisper (CTranslate2 runtime) | MIT | — |
| OpenAI Whisper weights (`large-v3-turbo`) | MIT | — |
| NLLB-200 distilled 600M | CC-BY-NC | Non-commercial. For commercial use, swap `MT_MODEL=opus-mt` (Apache-2.0); single-file change in `server/app/mt.py`. |
| Silero VAD | MIT | — |

## WebSocket protocol (`/ws`)

Client → Server (text JSON, on connect and whenever a picker changes):
```json
{"type": "config", "src_lang": "en", "tgt_lang": "hin_Deva"}
```
`src_lang` is ISO-639-1 or `null` for Whisper autodetect. `tgt_lang` is a FLORES code.

Client → Server (binary): raw Int16 PCM @ 16 kHz mono, 20 ms per frame.

Server → Client (text JSON, CaptionFrame):
```json
{
  "type": "caption",
  "id": "ab12cd34",
  "state": "interim",
  "src_lang": "en",
  "tgt_lang": "hin_Deva",
  "src_text": "open weight models...",
  "tgt_text": null,
  "t_start": 12.3,
  "t_end": 14.1,
  "device": "cuda:0"
}
```
A frame with `state: "final"` locks the segment. Later frames with the same `id` overwrite in place — the client keys on `id`, so late corrections do not flicker. Mid-session language changes apply to the *next* VAD segment, not the open one.

## Supported languages

Any-to-any across `{en, hi, es, fr, de, zh, ar, ta}`. The MT layer carries more FLORES codes internally; add to the UI pickers in `client/index.html` to expose them.

## Keys / environment

None required. `.env.example` lists optional tuning knobs. The UI shows one "Premium translation" toggle that is disabled unless a provider key is set — this is on purpose, so the core path never depends on anything external.

## Run against Azure (optional, dev workaround)

On networks that block `huggingface.co` (corporate DLP, air-gapped sites), there is a parallel `MODE=azure` path that uses Azure OpenAI deployments instead of local models — `gpt-4o-transcribe-diarize` for ASR, `gpt-4.1-mini` for MT. This path accepts API keys and is intentionally *not* the default; judges still see the local, key-free path. Copy the Azure block from `.env.example` into `.env`, fill the key, then:

```bash
MODE=azure \
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com \
AZURE_OPENAI_API_KEY=<key> \
docker compose up
```

If the resource has `disableLocalAuth=true` (enterprise-locked keys), swap the key for an Entra ID bearer token:

```bash
MODE=azure \
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com \
AZURE_OPENAI_AD_TOKEN=$(az account get-access-token --resource https://cognitiveservices.azure.com --query accessToken -o tsv) \
docker compose up
```

The token lives ~1 hour; `docker compose restart` after `export AZURE_OPENAI_AD_TOKEN=...` refreshes.

Captions are final-only in this mode (no interim ASR — would burn tokens on revision work the final would redo). See the "Dual-mode" section in `CLAUDE.md` for the full breakdown.

## Deviations from the spec

- **Model weights fetch at first run**, not during `docker build`. Image stays ~500 MB; weights (~3 GB) land in the `models:` Docker volume on the first `docker compose up` and are reused on every subsequent start.
- **Smoke-test audio is synthesized at test time** (a 1 s 440 Hz tone) instead of a committed WAV binary. The roundtrip asserts plumbing, not acoustic quality — that's what the browser demo is for.

## Demo

- Video: *(link once uploaded)*
- Live link: *(Cloudflare tunnel, intermittent)*

## License

MIT for original code in this repo. See individual model licenses above.
