from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from voicegate.models import ProviderInfo, ProviderState


@dataclass(frozen=True)
class AsrSessionConfig:
    sample_rate: int = 16000
    language: str = "zh"
    context: str = ""


@dataclass(frozen=True)
class AsrEvent:
    """Unified ASR event emitted by any streaming or chunked AsrSession."""

    type: Literal["interim", "final", "error"]
    text: str
    segment_id: str | None = None
    detail: str = ""


class AsrSession(ABC):
    """Per-connection streaming recognition session."""

    @abstractmethod
    async def start(self) -> None:
        """Initialize upstream stream or local recognizer state."""

    @abstractmethod
    async def feed_pcm(self, pcm16: bytes) -> None:
        """Feed raw mono 16-bit signed little-endian PCM bytes."""

    @abstractmethod
    async def finish(self) -> None:
        """Signal end-of-audio so final tokens can flush."""

    @abstractmethod
    def events(self) -> AsyncIterator[AsrEvent]:
        """Yield AsrEvent items until session terminates."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources immediately (idempotent)."""


class AsrProvider(ABC):
    """Pluggable ASR provider contract.

    Implement this class and register it in ProviderRegistry to add any local
    or cloud ASR engine (Sherpa-ONNX, FunASR, DashScope, Volcengine, Deepgram, etc.).
    """

    name: str
    label: str
    streaming: bool = True
    local: bool = False

    def __init__(self) -> None:
        self._state: ProviderState = "unconfigured"
        self._detail: str = ""

    @property
    def state(self) -> ProviderState:
        return self._state

    @property
    def detail(self) -> str:
        return self._detail

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name=self.name,
            kind="asr",
            label=self.label,
            streaming=self.streaming,
            local=self.local,
            state=self._state,
            detail=self._detail,
        )

    async def startup(self) -> None:  # noqa: B027
        """Optional async warm-up / model download hook called on app lifespan startup."""

    async def shutdown(self) -> None:  # noqa: B027
        """Optional cleanup hook called on app shutdown."""

    @abstractmethod
    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        """Create a new streaming session for a single WebSocket client."""


class PolishProvider(ABC):
    """Pluggable transcript cleaner / filler-word remover contract."""

    name: str
    label: str
    local: bool = False

    def __init__(self) -> None:
        self._state: ProviderState = "ready"
        self._detail: str = ""

    @property
    def state(self) -> ProviderState:
        return self._state

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name=self.name,
            kind="polish",
            label=self.label,
            streaming=False,
            local=self.local,
            state=self._state,
            detail=self._detail,
        )

    @abstractmethod
    async def polish(
        self,
        text: str,
        *,
        context: str = "",
        history: list[str] | None = None,
    ) -> str:
        """Return cleaned text with filler words removed and domain terms fixed."""


class ProviderRegistry:
    """Central registry for pluggable ASR and Polish providers."""

    def __init__(self, default_asr: str) -> None:
        self._default_asr = default_asr
        self._asr: dict[str, AsrProvider] = {}
        self._polish: dict[str, PolishProvider] = {}

    @property
    def default_asr_name(self) -> str:
        return self._default_asr

    def register_asr(self, provider: AsrProvider) -> None:
        self._asr[provider.name] = provider

    def register_polish(self, provider: PolishProvider) -> None:
        self._polish[provider.name] = provider

    def get_asr(self, name: str | None = None) -> AsrProvider:
        key = (name or self._default_asr).strip()
        if key not in self._asr:
            available = ", ".join(sorted(self._asr.keys())) or "none"
            raise KeyError(f"Unknown ASR provider '{key}'. Registered: {available}")
        return self._asr[key]

    def get_best_polish(self) -> PolishProvider:
        for name in ("openai_compatible", "rule_only"):
            provider = self._polish.get(name)
            if provider and provider.state == "ready":
                return provider
        if self._polish:
            return next(iter(self._polish.values()))
        raise RuntimeError("No polish provider registered.")

    def list_asr_info(self) -> list[ProviderInfo]:
        return [p.info() for p in self._asr.values()]

    def list_polish_info(self) -> list[ProviderInfo]:
        return [p.info() for p in self._polish.values()]

    def all_providers_info(self) -> list[ProviderInfo]:
        return self.list_asr_info() + self.list_polish_info()

    async def startup_all(self) -> None:
        for provider in self._asr.values():
            await provider.startup()

    async def shutdown_all(self) -> None:
        for provider in self._asr.values():
            await provider.shutdown()
