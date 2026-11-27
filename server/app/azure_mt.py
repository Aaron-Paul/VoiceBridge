"""Azure OpenAI chat-completion translator.

Same public shape as `NLLBTranslator` so `pipeline.Session` can hold either.
Translation is one chat-completion call per invocation: a short system prompt
plus a user message naming the source and target languages. `translate()`
handles finals; `translate_streaming()` keeps the wait-k lookahead so interim
MT behaves the same way in both modes.

The local path's FLORES codes (`eng_Latn`, `hin_Deva`, …) come through on the
wire. We map the eight languages the picker surfaces back to human-readable
English names so the prompt reads naturally. Anything outside the map falls
through as the raw FLORES code — Azure LLMs understand both.
"""
from __future__ import annotations

import logging
import time

from .config import Settings
from .mt import MTResult, to_nllb_code

log = logging.getLogger(__name__)


# English display names for the 8 UI languages (plus a few common extras).
# Only used inside the prompt — wire protocol is unchanged.
_NLLB_TO_NAME: dict[str, str] = {
    "eng_Latn": "English",
    "spa_Latn": "Spanish",
    "fra_Latn": "French",
    "deu_Latn": "German",
    "ita_Latn": "Italian",
    "por_Latn": "Portuguese",
    "nld_Latn": "Dutch",
    "rus_Cyrl": "Russian",
    "hin_Deva": "Hindi",
    "ben_Beng": "Bengali",
    "tam_Taml": "Tamil",
    "tel_Telu": "Telugu",
    "mar_Deva": "Marathi",
    "arb_Arab": "Arabic",
    "tur_Latn": "Turkish",
    "jpn_Jpan": "Japanese",
    "kor_Hang": "Korean",
    "zho_Hans": "Chinese (Simplified)",
    "vie_Latn": "Vietnamese",
    "tha_Thai": "Thai",
    "ind_Latn": "Indonesian",
}


def _display_name(code: str) -> str:
    return _NLLB_TO_NAME.get(code, code)


_SYSTEM = (
    "You are a professional translator. Translate the user's text verbatim into "
    "the requested target language. Output ONLY the translation — no quotes, no "
    "explanation, no source text."
)


class AzureOpenAIChatTranslator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        from openai import AzureOpenAI

        # Same auth-choice logic as azure_asr.py — token wins over key.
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
        self._deployment = settings.azure_mt_deployment
        log.info(
            "azure MT ready deployment=%s api_version=%s auth=%s",
            self._deployment, settings.azure_openai_api_version, auth_mode,
        )

    def _translate_text(self, text: str, src_name: str, tgt_name: str) -> str:
        """Single chat-completion call. Returns stripped translation or ''."""
        try:
            resp = self._client.chat.completions.create(
                model=self._deployment,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {
                        "role": "user",
                        "content": f"Translate from {src_name} to {tgt_name}:\n\n{text}",
                    },
                ],
                temperature=0,
                max_tokens=max(64, len(text) * 2),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("azure translate failed: %s", exc)
            return ""
        choice = resp.choices[0].message.content or ""
        return choice.strip()

    def translate(self, text: str, source: str, target: str) -> MTResult:
        t0 = time.perf_counter()
        source_code = to_nllb_code(source, "eng_Latn")
        target_code = to_nllb_code(target, "eng_Latn")
        if source_code == target_code or not text.strip():
            return MTResult(
                text=text, source_lang=source_code, target_lang=target_code,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        out = self._translate_text(
            text, _display_name(source_code), _display_name(target_code),
        )
        return MTResult(
            text=out,
            source_lang=source_code,
            target_lang=target_code,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def translate_streaming(
        self, text: str, source: str, target: str, k: int = 3,
    ) -> MTResult:
        """wait-k on whitespace tokens, same contract as the local path."""
        t0 = time.perf_counter()
        source_code = to_nllb_code(source, "eng_Latn")
        target_code = to_nllb_code(target, "eng_Latn")
        if source_code == target_code:
            return MTResult(
                text=text, source_lang=source_code, target_lang=target_code,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        words = text.split()
        if len(words) <= k:
            return MTResult(
                text="", source_lang=source_code, target_lang=target_code,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        prefix = " ".join(words[:-k])
        out = self._translate_text(
            prefix, _display_name(source_code), _display_name(target_code),
        )
        return MTResult(
            text=out,
            source_lang=source_code,
            target_lang=target_code,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
