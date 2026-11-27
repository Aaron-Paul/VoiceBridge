# 3-minute demo script

Target total: 2:45 (buffer for upload + title card).

## 0:00–0:20 — The hook
- Open on terminal: `git clone … && docker compose up`.
- Cut to logs scrolling. Freeze on the banner line:
  `VoiceBridge ready on http://localhost:8000 (device=cuda:0, ASR=large-v3-turbo, MT=nllb-200-600M)`
- Voiceover: "Thirty seconds, no API key, no account. It's live."

## 0:20–1:00 — English → Spanish, live
- Browser at `localhost:8000`. Select Source: English, Translate to: Spanish.
- Hit Start. Speak one sentence: "Open-weight models can do real-time translation on a laptop."
- Show the interim caption fading in, then being replaced by the final + Spanish line.
- Point at the footer: `device: cuda · ASR p50 ~380ms · MT p50 ~240ms`.

## 1:00–1:40 — Language switch
- Stop. Change source to Hindi (or whatever you can speak). Target: English.
- Speak 2 sentences. Show captions keep up.
- Voiceover: "NLLB-200 gives us 200 languages from one model. No per-language setup."

## 1:40–2:15 — Privacy proof
- Pull up network tab. Point out no outbound requests apart from localhost.
- `/metrics` JSON in another tab — all stats local.
- Toggle the "Premium translation" checkbox: shows disabled with "no API key set".
- Voiceover: "Nothing leaves your machine. The one place a key could plug in is clearly labelled off."

## 2:15–2:45 — Who it's for, and close
- Three lines over a static card:
  1. Regulated teams — finance, legal, healthcare — cross-border calls without cloud.
  2. Journalists and NGOs under restrictive or low-connectivity conditions.
  3. Classrooms with students across languages.
- Close on the README URL and the submission tagline.
