"""NLLB-200 distilled 600M translation via CTranslate2.

The MT layer is intentionally isolated so the resilience story holds:
if NLLB's CC-BY-NC becomes a blocker, the body of `translate()` is the
only surface that changes to swap in Opus-MT.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .config import Settings

log = logging.getLogger(__name__)


# Whisper gives ISO-639-1 (e.g. "en", "hi"); NLLB uses BCP-ish codes
# ("eng_Latn", "hin_Deva"). Keep this small and explicit — add on demand.
_WHISPER_TO_NLLB: dict[str, str] = {
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "ar": "arb_Arab",
    "tr": "tur_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "pl": "pol_Latn",
    "cs": "ces_Latn",
    "ro": "ron_Latn",
    "sv": "swe_Latn",
    "fi": "fin_Latn",
    "no": "nob_Latn",
    "da": "dan_Latn",
    "el": "ell_Grek",
    "he": "heb_Hebr",
    "fa": "pes_Arab",
    "ur": "urd_Arab",
    "sw": "swh_Latn",
}


def to_nllb_code(code: str | None, default: str = "eng_Latn") -> str:
    if not code:
        return default
    if "_" in code:
        return code
    return _WHISPER_TO_NLLB.get(code.lower(), default)


@dataclass
class MTResult:
    text: str
    source_lang: str
    target_lang: str
    latency_ms: float


class NLLBTranslator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._tok, self._model = self._load()

    def _load(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        import ctranslate2

        repo = f"facebook/{self.settings.mt_model}"
        ct2_dir = self.settings.models_dir / "nllb_ct2"

        # Tokenizer always loads from the HF snapshot; small files only.
        tok_local = snapshot_download(
            repo_id=repo,
            cache_dir=str(self.settings.models_dir / "hf"),
            allow_patterns=["*.json", "*.model", "*.txt", "spiece.model", "sentencepiece.bpe.model"],
        )
        tok = AutoTokenizer.from_pretrained(tok_local)

        # ctranslate2 needs a converted model. If it isn't on disk, fetch the
        # full HF repo (weights included) and run the converter. First boot
        # pays ~2.5 GB download + ~30 s convert; subsequent boots are instant.
        if not ct2_dir.exists():
            log.info("converting %s → CTranslate2 at %s (first-run)", repo, ct2_dir)
            full_local = snapshot_download(
                repo_id=repo,
                cache_dir=str(self.settings.models_dir / "hf"),
            )
            from ctranslate2.converters import TransformersConverter
            TransformersConverter(full_local).convert(
                str(ct2_dir), quantization="int8_float16",
            )

        log.info(
            "loading MT model=%s device=%s path=%s",
            self.settings.mt_model, self.settings.device, ct2_dir,
        )
        model = ctranslate2.Translator(str(ct2_dir), device=self.settings.device)
        return tok, model

    def translate(self, text: str, source: str, target: str) -> MTResult:
        """Full translate — used on final segments and when target == source."""
        t0 = time.perf_counter()
        source = to_nllb_code(source, "eng_Latn")
        target = to_nllb_code(target, "eng_Latn")
        if source == target or not text.strip():
            return MTResult(text=text, source_lang=source, target_lang=target,
                            latency_ms=(time.perf_counter() - t0) * 1000)

        self._tok.src_lang = source
        tokens = self._tok.convert_ids_to_tokens(self._tok.encode(text))
        results = self._model.translate_batch(
            [tokens],
            target_prefix=[[target]],
            beam_size=self.settings.beam_size,
        )
        out_tokens = results[0].hypotheses[0][1:]  # strip the target prefix
        out_text = self._tok.decode(self._tok.convert_tokens_to_ids(out_tokens),
                                    skip_special_tokens=True)
        return MTResult(
            text=out_text,
            source_lang=source,
            target_lang=target,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def translate_streaming(
        self, text: str, source: str, target: str, k: int = 3,
    ) -> MTResult:
        """wait-k streaming MT for interim hypotheses.

        Translates the source minus its trailing `k` content tokens — the
        model gets k tokens of unused lookahead, so the emitted target is
        conservative and unlikely to need large revision on the next
        interim. Returns empty text when there's less than k+1 content to
        emit (nothing stable enough to show yet)."""
        t0 = time.perf_counter()
        source = to_nllb_code(source, "eng_Latn")
        target = to_nllb_code(target, "eng_Latn")
        if source == target:
            return MTResult(text=text, source_lang=source, target_lang=target,
                            latency_ms=(time.perf_counter() - t0) * 1000)
        if not text.strip():
            return MTResult(text="", source_lang=source, target_lang=target,
                            latency_ms=(time.perf_counter() - t0) * 1000)

        self._tok.src_lang = source
        tokens = self._tok.convert_ids_to_tokens(self._tok.encode(text))
        # Strip trailing special tokens (NLLB appends </s>) so we can
        # measure "content tokens" without off-by-one surprises.
        specials = set(self._tok.all_special_tokens)
        while tokens and tokens[-1] in specials:
            tokens.pop()
        # The src_lang token sits at tokens[0]; keep it. Content is tokens[1:].
        content = tokens[1:]
        if len(content) <= k:
            return MTResult(text="", source_lang=source, target_lang=target,
                            latency_ms=(time.perf_counter() - t0) * 1000)
        prefix_tokens = [tokens[0]] + content[:-k] + [self._tok.eos_token]
        results = self._model.translate_batch(
            [prefix_tokens],
            target_prefix=[[target]],
            beam_size=1,   # greedy on interim to keep latency tight
        )
        out_tokens = results[0].hypotheses[0][1:]
        out_text = self._tok.decode(self._tok.convert_tokens_to_ids(out_tokens),
                                    skip_special_tokens=True)
        return MTResult(
            text=out_text,
            source_lang=source,
            target_lang=target,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
