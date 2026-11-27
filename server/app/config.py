from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Dual-mode toggle. "local" = Faster-Whisper + NLLB CT2 (default, hard-rule
    # compliant). "azure" = Azure OpenAI deployments (dev workaround + alt demo
    # path for networks where huggingface.co is blocked). See CLAUDE.md.
    mode: Literal["local", "azure"] = Field(default="local", alias="MODE")

    device: Literal["cuda", "cpu"] = Field(default="cuda", alias="DEVICE")
    asr_model: str = Field(default="large-v3-turbo", alias="ASR_MODEL")
    asr_compute_type: str = Field(default="float16", alias="ASR_COMPUTE_TYPE")
    mt_model: str = Field(default="nllb-200-distilled-600M", alias="MT_MODEL")

    beam_size: int = Field(default=1, alias="BEAM_SIZE")
    wait_k: int = Field(default=3, alias="WAIT_K")

    models_dir: Path = Field(default=Path("/models"), alias="MODELS_DIR")
    log_level: str = Field(default="info", alias="LOG_LEVEL")

    # --- Azure mode (only read when mode == "azure") ---
    azure_openai_endpoint: str | None = Field(default=None, alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_key: str | None = Field(default=None, alias="AZURE_OPENAI_API_KEY")
    # Entra ID (Azure AD) bearer token — used instead of api_key when the
    # resource has `disableLocalAuth` set (common in enterprise). Fetch on the
    # host with `az account get-access-token --resource
    # https://cognitiveservices.azure.com --query accessToken -o tsv`. Token
    # lives ~1 hour; restart the container to refresh.
    azure_openai_ad_token: str | None = Field(default=None, alias="AZURE_OPENAI_AD_TOKEN")
    azure_openai_api_version: str = Field(default="2024-10-21", alias="AZURE_OPENAI_API_VERSION")
    azure_asr_deployment: str = Field(default="gpt-4o-transcribe-diarize", alias="AZURE_ASR_DEPLOYMENT")
    # Deployment *name*, not the model id. On most Azure OpenAI setups the
    # deployment is named after the model (e.g. "gpt-4.1-mini"); if yours
    # uses a custom suffix, override via AZURE_MT_DEPLOYMENT.
    azure_mt_deployment: str = Field(default="gpt-4.1-mini", alias="AZURE_MT_DEPLOYMENT")
    # Reserved for the follow-up WebSocket realtime variant. False (REST batch)
    # is the current shipped behaviour; True will be honored once the WS client
    # is added in azure_asr.py.
    azure_asr_streaming: bool = Field(default=False, alias="AZURE_ASR_STREAMING")

    # Optional premium path. Default unset — UI shows disabled state.
    premium_provider: str | None = Field(default=None, alias="PREMIUM_PROVIDER")
    premium_api_key: str | None = Field(default=None, alias="PREMIUM_API_KEY")

    sample_rate: int = 16000
    frame_ms: int = 20

    @property
    def premium_enabled(self) -> bool:
        return bool(self.premium_provider and self.premium_api_key)

    @model_validator(mode="after")
    def _check_azure_credentials(self) -> "Settings":
        if self.mode == "azure":
            if not self.azure_openai_endpoint:
                raise ValueError(
                    "MODE=azure requires AZURE_OPENAI_ENDPOINT to be set"
                )
            if not (self.azure_openai_api_key or self.azure_openai_ad_token):
                raise ValueError(
                    "MODE=azure requires one of AZURE_OPENAI_API_KEY or "
                    "AZURE_OPENAI_AD_TOKEN to be set"
                )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
