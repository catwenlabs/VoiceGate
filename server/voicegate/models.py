from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PolishMode = Literal["segment", "final", "off"]
ProviderState = Literal["ready", "loading", "unconfigured", "error"]


class ProviderInfo(BaseModel):
    name: str
    kind: Literal["asr", "polish"]
    label: str
    streaming: bool
    local: bool
    state: ProviderState
    detail: str = ""


class HealthResponse(BaseModel):
    status: Literal["ready", "loading", "degraded"]
    version: str
    default_asr_provider: str
    auth_mode: Literal["open", "token"]
    providers: list[ProviderInfo]


class ProvidersResponse(BaseModel):
    default_asr_provider: str
    asr: list[ProviderInfo]
    polish: list[ProviderInfo]


class TokenIssueRequest(BaseModel):
    ttl_seconds: int | None = Field(default=None, ge=10, le=3600)
    subject: str = Field(default="client", max_length=64)
    allowed_provider: str | None = Field(default=None, max_length=64)


class TokenIssueResponse(BaseModel):
    token: str
    expires_at: int
    ttl_seconds: int


class PolishRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    context: str = Field(default="", max_length=1000)
    history: list[str] = Field(default_factory=list, max_length=6)


class PolishResponse(BaseModel):
    text: str
    raw_text: str
    provider: str
    changed: bool


class SessionStartConfig(BaseModel):
    provider: str | None = None
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    language: str = Field(default="zh", max_length=16)
    polish_mode: PolishMode | None = None
    live_clean: bool = True
    context: str = Field(default="", max_length=1000)


class SegmentRecord(BaseModel):
    segment_id: str
    raw_text: str
    text: str
    polished: bool = False
