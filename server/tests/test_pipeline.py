"""Smoke tests that don't require real models.

ASR/MT are stubbed so the test suite (and a hackathon judge running
`pytest`) can verify plumbing without downloading 3 GB of weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from server.app.mt import to_nllb_code
from server.app.pipeline import PipelineMetrics, Session
from server.app.schemas import CaptionFrame


@dataclass
class _FakeASR:
    def transcribe(self, pcm, language=None, interim=False):
        from server.app.asr import ASRResult
        return ASRResult(
            text="hello world" if pcm.shape[0] > 1600 else "",
            language="en",
            latency_ms=1.0,
            interim=interim,
        )


@dataclass
class _FakeMT:
    def translate(self, text, source, target):
        from server.app.mt import MTResult
        return MTResult(text=f"[{target}] {text}", source_lang=source,
                        target_lang=target, latency_ms=1.0)

    def translate_streaming(self, text, source, target, k=3):
        """Stub mirrors the real wait-k shape: empty when text is shorter
        than roughly k words, otherwise translate the all-but-last-k prefix."""
        from server.app.mt import MTResult
        words = text.split()
        if len(words) <= k:
            return MTResult(text="", source_lang=source, target_lang=target,
                            latency_ms=1.0)
        prefix = " ".join(words[:-k])
        return MTResult(text=f"[{target} partial] {prefix}",
                        source_lang=source, target_lang=target, latency_ms=1.0)


class _FakeVAD:
    def __init__(self, close_after: int):
        self.close_after = close_after
        self.n = 0

    def push(self, frame):
        from server.app.vad import Segment
        self.n += 1
        if self.n >= self.close_after:
            self.n = 0
            return [Segment(pcm=np.zeros(16000, dtype=np.float32), t_start=0.0, t_end=1.0)]
        return []


def _settings_stub():
    from server.app.config import Settings
    return Settings(DEVICE="cpu")  # type: ignore[call-arg]


def _settings_stub_azure():
    from server.app.config import Settings
    return Settings(  # type: ignore[call-arg]
        MODE="azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_API_KEY="dummy-test-key",
    )


def test_lang_code_mapping() -> None:
    assert to_nllb_code("en") == "eng_Latn"
    assert to_nllb_code("hi") == "hin_Deva"
    assert to_nllb_code("ta") == "tam_Taml"
    assert to_nllb_code("ar") == "arb_Arab"
    assert to_nllb_code("zh") == "zho_Hans"
    assert to_nllb_code("eng_Latn") == "eng_Latn"
    assert to_nllb_code(None, default="spa_Latn") == "spa_Latn"
    assert to_nllb_code("zz", default="eng_Latn") == "eng_Latn"


@pytest.mark.asyncio
async def test_session_emits_final_frame_on_vad_close() -> None:
    received: list[CaptionFrame] = []

    async def emit(f: CaptionFrame) -> None:
        received.append(f)

    session = Session(
        settings=_settings_stub(),
        asr=_FakeASR(),         # type: ignore[arg-type]
        mt=_FakeMT(),           # type: ignore[arg-type]
        emit=emit,
        metrics=PipelineMetrics(),
        src_lang=None,
        tgt_lang="spa_Latn",
    )
    session.vad = _FakeVAD(close_after=5)  # type: ignore[assignment]

    frame = np.zeros(320, dtype=np.float32)  # 20 ms @ 16 kHz
    for _ in range(6):
        await session.push_pcm(frame)

    finals = [f for f in received if f.state == "final"]
    assert finals, "expected at least one final caption frame"
    assert finals[0].tgt_text and finals[0].tgt_text.startswith("[spa_Latn]")
    assert finals[0].src_lang == "en"
    assert finals[0].device == "cpu"


@pytest.mark.asyncio
async def test_reconfigure_applies_on_next_segment() -> None:
    received: list[CaptionFrame] = []

    async def emit(f: CaptionFrame) -> None:
        received.append(f)

    session = Session(
        settings=_settings_stub(),
        asr=_FakeASR(),         # type: ignore[arg-type]
        mt=_FakeMT(),           # type: ignore[arg-type]
        emit=emit,
        metrics=PipelineMetrics(),
        src_lang=None,
        tgt_lang="spa_Latn",
    )
    session.vad = _FakeVAD(close_after=3)  # type: ignore[assignment]
    frame = np.zeros(320, dtype=np.float32)

    for _ in range(3):
        await session.push_pcm(frame)
    # Mid-session switch
    session.reconfigure(src_lang=None, tgt_lang="hin_Deva")
    assert session.tgt_lang == "spa_Latn", "pending config must not apply mid-segment"

    for _ in range(3):
        await session.push_pcm(frame)
    assert session.tgt_lang == "hin_Deva", "pending config must apply after next final"

    finals = [f for f in received if f.state == "final"]
    assert len(finals) >= 2
    assert finals[0].tgt_lang == "spa_Latn"
    # Next segment uses the new target lang
    for _ in range(3):
        await session.push_pcm(frame)
    finals = [f for f in received if f.state == "final"]
    assert finals[-1].tgt_lang == "hin_Deva"


@pytest.mark.asyncio
async def test_interim_frame_carries_waitk_translation() -> None:
    """Interim CaptionFrames should include a wait-k translation when the
    partial transcript has more than k content tokens."""

    @dataclass
    class _LongASR:
        def transcribe(self, pcm, language=None, interim=False):
            from server.app.asr import ASRResult
            return ASRResult(
                text="the quick brown fox jumps over the lazy dog today",
                language="en", latency_ms=1.0, interim=interim,
            )

    received: list[CaptionFrame] = []

    async def emit(f: CaptionFrame) -> None:
        received.append(f)

    session = Session(
        settings=_settings_stub(),
        asr=_LongASR(),         # type: ignore[arg-type]
        mt=_FakeMT(),           # type: ignore[arg-type]
        emit=emit,
        metrics=PipelineMetrics(),
        src_lang=None,
        tgt_lang="spa_Latn",
    )
    session.vad = _FakeVAD(close_after=1000)  # effectively never close  # type: ignore[assignment]

    frame = np.zeros(320, dtype=np.float32)
    for _ in range(session._interim_every + 1):
        await session.push_pcm(frame)

    interims = [f for f in received if f.state == "interim"]
    assert interims, "expected at least one interim frame"
    assert interims[0].src_text.startswith("the quick brown fox")
    assert interims[0].tgt_text and "partial" in interims[0].tgt_text
    # Wait-k lookahead: last 3 source words must not be in the interim target.
    assert "today" not in (interims[0].tgt_text or "")


@pytest.mark.asyncio
async def test_session_azure_mode_skips_interim() -> None:
    """In azure mode the Session must not fire interim ASR, because REST-batch
    per growing buffer burns tokens on revision work the final will redo."""

    @dataclass
    class _LongASR:
        def transcribe(self, pcm, language=None, interim=False):
            from server.app.asr import ASRResult
            return ASRResult(
                text="the quick brown fox jumps over the lazy dog today",
                language="en", latency_ms=1.0, interim=interim,
            )

    received: list[CaptionFrame] = []

    async def emit(f: CaptionFrame) -> None:
        received.append(f)

    session = Session(
        settings=_settings_stub_azure(),
        asr=_LongASR(),         # type: ignore[arg-type]
        mt=_FakeMT(),           # type: ignore[arg-type]
        emit=emit,
        metrics=PipelineMetrics(),
        src_lang=None,
        tgt_lang="spa_Latn",
    )
    # VAD never closes — give the interim timer plenty of room to fire if it would.
    session.vad = _FakeVAD(close_after=1000)  # type: ignore[assignment]

    frame = np.zeros(320, dtype=np.float32)
    for _ in range(session._interim_every + 5):
        await session.push_pcm(frame)

    interims = [f for f in received if f.state == "interim"]
    assert not interims, f"azure mode must not emit interim frames, got {len(interims)}"
    # And the device label should mark the azure deployment, not cuda/cpu.
    assert session._device.startswith("azure:"), session._device


def test_config_azure_requires_credentials() -> None:
    """MODE=azure must fail fast when endpoint is missing, and must fail
    when both AZURE_OPENAI_API_KEY and AZURE_OPENAI_AD_TOKEN are missing.
    Supplying just one of the two auth values is enough."""
    from pydantic import ValidationError
    from server.app.config import Settings

    with pytest.raises(ValidationError) as exc_info:
        Settings(MODE="azure")  # type: ignore[call-arg]
    assert "AZURE_OPENAI_ENDPOINT" in str(exc_info.value)

    # Endpoint set, but neither key nor token.
    with pytest.raises(ValidationError) as exc_info:
        Settings(  # type: ignore[call-arg]
            MODE="azure",
            AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        )
    msg = str(exc_info.value)
    assert "AZURE_OPENAI_API_KEY" in msg
    assert "AZURE_OPENAI_AD_TOKEN" in msg

    # Just a token is enough — no key needed.
    Settings(  # type: ignore[call-arg]
        MODE="azure",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
        AZURE_OPENAI_AD_TOKEN="fake-token",
    )


@pytest.mark.asyncio
async def test_wav_roundtrip(tmp_path) -> None:
    """Synthesize a 1 s 16 kHz PCM tone, push it through a Session, assert captions."""
    import soundfile as sf

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav_path = tmp_path / "tone.wav"
    sf.write(str(wav_path), tone, sr, subtype="PCM_16")
    pcm, read_sr = sf.read(str(wav_path), dtype="float32")
    assert read_sr == sr

    received: list[CaptionFrame] = []

    async def emit(f: CaptionFrame) -> None:
        received.append(f)

    session = Session(
        settings=_settings_stub(),
        asr=_FakeASR(),         # type: ignore[arg-type]
        mt=_FakeMT(),           # type: ignore[arg-type]
        emit=emit,
        metrics=PipelineMetrics(),
        src_lang=None,
        tgt_lang="eng_Latn",
    )
    # Short-circuit VAD so the synthesised tone produces a segment deterministically.
    session.vad = _FakeVAD(close_after=10)  # type: ignore[assignment]

    frame_samples = 320  # 20 ms @ 16 kHz
    for i in range(0, pcm.shape[0] - frame_samples + 1, frame_samples):
        await session.push_pcm(pcm[i : i + frame_samples])

    finals = [f for f in received if f.state == "final"]
    assert finals, "pipeline did not emit any final caption for the WAV input"
    assert all(f.device == "cpu" for f in finals)
