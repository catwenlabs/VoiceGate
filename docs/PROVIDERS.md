# Extending VoiceGate with New Providers

VoiceGate separates the WebSocket streaming protocol, authentication, and filler-word polishing from the underlying ASR and LLM engines. You can plug in any new speech recognition platform (e.g. Volcengine Doubao, iFlytek, Deepgram, FunASR, Azure Speech) in under 80 lines of Python.

---

## 1. Built-in ASR Providers

| Provider Name | Engine | Mode | Local / Cloud | Config Variables |
| :--- | :--- | :--- | :--- | :--- |
| `sherpa` *(default)* | Sherpa-ONNX Streaming Paraformer + CT-Transformer Punctuation | True Streaming | Local CPU | `VOICEGATE_SHERPA_*` |
| `dashscope` | Alibaba Cloud Bailian `paraformer-realtime-v2` | True Streaming | Cloud WS | `VOICEGATE_DASHSCOPE_API_KEY` |
| `openai_compatible` | Any OpenAI `/audio/transcriptions` API (SiliconFlow SenseVoiceSmall, OpenAI Whisper, Groq, faster-whisper) | VAD Chunked + Interim | Cloud / Local HTTP | `VOICEGATE_OPENAI_ASR_*` |

Switch the default provider via `VOICEGATE_DEFAULT_ASR_PROVIDER`, or let clients pick per-session via the WebSocket `start` frame (`{ "type": "start", "provider": "dashscope" }`).

---

## 2. Adding a New `AsrProvider`

Implement `AsrSession` and `AsrProvider` from `voicegate/providers/base.py`:

```python
from collections.abc import AsyncIterator
import asyncio
from voicegate.config import Settings
from voicegate.providers.base import AsrEvent, AsrProvider, AsrSession, AsrSessionConfig


class MyPlatformSession(AsrSession):
    def __init__(self, api_key: str, config: AsrSessionConfig) -> None:
        self._api_key = api_key
        self._config = config
        self._queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()

    async def start(self) -> None:
        # Open upstream WS / initialize local decoder
        ...

    async def feed_pcm(self, pcm16: bytes) -> None:
        # Forward 16kHz mono signed Int16 PCM bytes
        # Put AsrEvent(type="interim" | "final", text=..., segment_id=...) onto self._queue
        ...

    async def finish(self) -> None:
        # Tell upstream audio ended, wait for final tokens, then push None sentinel
        await self._queue.put(None)

    async def events(self) -> AsyncIterator[AsrEvent]:
        while True:
            ev = await self._queue.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        # Clean up upstream sockets / buffers (must be idempotent)
        await self._queue.put(None)


class MyPlatformProvider(AsrProvider):
    name = "my_platform"
    label = "My Cloud ASR"
    streaming = True
    local = False

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._api_key = getattr(settings, "my_platform_api_key", "")
        if self._api_key:
            self._state = "ready"
            self._detail = "Configured"
        else:
            self._state = "unconfigured"
            self._detail = "Set VOICEGATE_MY_PLATFORM_API_KEY"

    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        if self._state != "ready":
            raise RuntimeError(self._detail)
        return MyPlatformSession(self._api_key, config)
```

Then register your provider in `build_default_registry()` inside `server/voicegate/main.py`:

```python
registry.register_asr(MyPlatformProvider(settings))
```

No client SDK changes or protocol changes are required — `/health`, `/v1/providers`, `/demo`, and `@catwenlabs/voicegate-client` automatically expose the new provider.

---

## 3. Adding a New `PolishProvider`

Implement `PolishProvider.polish(text, *, context="", history=None) -> str` and register it with `registry.register_polish(...)`.
