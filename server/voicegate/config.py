from __future__ import annotations

import secrets
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PolishMode = Literal["segment", "final", "off"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOICEGATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8765
    log_level: str = "INFO"
    default_asr_provider: str = "sherpa"

    # Auth & CORS
    api_keys: str = ""
    static_token: str = ""
    token_secret: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    token_ttl_seconds: int = 300
    cors_origins: str = "*"

    # Provider 1: Local Sherpa-ONNX (CPU Streaming)
    sherpa_enabled: bool = True
    models_dir: Path = Path("./models")
    auto_download_models: bool = True
    model_mirror_url: str = ""
    sherpa_num_threads: int = 2
    sherpa_enable_punct: bool = True
    sherpa_asr_model: str = "sherpa-onnx-streaming-paraformer-bilingual-zh-en"
    sherpa_punct_model: str = "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8"
    sherpa_rule1_silence: float = 2.0
    sherpa_rule2_silence: float = 0.9
    sherpa_rule3_max_length: float = 25.0

    # Provider 2: Alibaba Cloud DashScope (Paraformer Realtime)
    dashscope_api_key: str = ""
    dashscope_model: str = "paraformer-realtime-v2"
    dashscope_ws_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
    dashscope_workspace: str = ""

    # Provider 3: OpenAI-Compatible Audio Transcriptions
    openai_asr_base_url: str = ""
    openai_asr_api_key: str = ""
    openai_asr_model: str = "FunAudioLLM/SenseVoiceSmall"

    # Polish Layer (OpenAI-Compatible LLM + Rule Fallback)
    polish_base_url: str = "https://api.openai.com/v1"
    polish_api_key: str = ""
    polish_model: str = "gpt-4o-mini"
    polish_timeout_seconds: float = 8.0
    default_polish_mode: PolishMode = "segment"

    @field_validator("token_secret", mode="before")
    @classmethod
    def _ensure_token_secret(cls, value: str | None) -> str:
        if not value or not value.strip():
            return secrets.token_urlsafe(32)
        return value.strip()

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def cors_origin_list(self) -> list[str]:
        items = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return items or ["*"]

    @property
    def auth_required(self) -> bool:
        return bool(self.api_key_set or self.static_token.strip())
