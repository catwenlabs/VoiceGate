from __future__ import annotations

import asyncio
import io
import logging
import wave
from collections.abc import AsyncIterator

import httpx
import numpy as np

from voicegate.config import Settings
from voicegate.providers.base import AsrEvent, AsrProvider, AsrSession, AsrSessionConfig

logger = logging.getLogger(__name__)


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw mono Int16 PCM bytes into an in-memory WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def compute_rms(pcm16: bytes) -> float:
    if len(pcm16) < 2:
        return 0.0
    arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


class OpenAICompatibleAsrSession(AsrSession):
    """Near-streaming session for any OpenAI-compatible `/audio/transcriptions` endpoint
    (SiliconFlow SenseVoiceSmall, OpenAI Whisper, Groq, faster-whisper-server, etc.).

    Uses lightweight energy-based VAD to segment utterances on natural pauses while
    emitting periodic interim updates during longer speech.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        config: AsrSessionConfig,
        speech_threshold: float = 0.015,
        silence_seconds: float = 0.9,
        max_segment_seconds: float = 15.0,
        interim_interval_seconds: float = 1.8,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._config = config
        self._speech_threshold = speech_threshold
        self._silence_seconds = silence_seconds
        self._max_segment_seconds = max_segment_seconds
        self._interim_interval_seconds = interim_interval_seconds

        self._client = httpx.AsyncClient(timeout=20.0)
        self._queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()
        self._buffer = bytearray()
        self._has_speech = False
        self._silence_dur = 0.0
        self._since_last_interim = 0.0
        self._seg_index = 0
        self._finalized_seg_index = 0
        self._closed = False
        self._pending_tasks: set[asyncio.Task[None]] = set()
        self._last_final_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        return None

    async def feed_pcm(self, pcm16: bytes) -> None:
        if self._closed or not pcm16:
            return
        chunk_seconds = len(pcm16) / (self._config.sample_rate * 2)
        rms = compute_rms(pcm16)

        if rms >= self._speech_threshold:
            self._has_speech = True
            self._silence_dur = 0.0
            self._buffer.extend(pcm16)
            self._since_last_interim += chunk_seconds
        elif self._has_speech:
            self._buffer.extend(pcm16)
            self._silence_dur += chunk_seconds
            self._since_last_interim += chunk_seconds

        buffered_seconds = len(self._buffer) / (self._config.sample_rate * 2)

        # Trigger segment finalization on silence pause or max segment length
        if self._has_speech and (
            self._silence_dur >= self._silence_seconds
            or buffered_seconds >= self._max_segment_seconds
        ):
            audio = bytes(self._buffer)
            self._reset_buffer()
            self._seg_index += 1
            self._finalized_seg_index = self._seg_index
            seg_num = self._seg_index
            seg_id = f"seg_{seg_num}"
            prev_final = self._last_final_task
            self._last_final_task = self._spawn(
                self._transcribe_and_emit(
                    audio, seg_id, seg_num=seg_num, is_final=True, wait_for=prev_final
                )
            )
            return

        # Periodic interim preview while speaking continuously
        if (
            self._has_speech
            and buffered_seconds >= 1.2
            and self._since_last_interim >= self._interim_interval_seconds
        ):
            self._since_last_interim = 0.0
            audio_snapshot = bytes(self._buffer)
            seg_num = self._seg_index + 1
            seg_id = f"seg_{seg_num}"
            self._spawn(
                self._transcribe_and_emit(audio_snapshot, seg_id, seg_num=seg_num, is_final=False)
            )

    async def finish(self) -> None:
        if self._closed:
            return
        if self._has_speech and len(self._buffer) >= int(self._config.sample_rate * 0.25) * 2:
            audio = bytes(self._buffer)
            self._reset_buffer()
            self._seg_index += 1
            self._finalized_seg_index = self._seg_index
            seg_num = self._seg_index
            seg_id = f"seg_{seg_num}"
            prev_final = self._last_final_task
            self._last_final_task = self._spawn(
                self._transcribe_and_emit(
                    audio, seg_id, seg_num=seg_num, is_final=True, wait_for=prev_final
                )
            )

        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

        self._closed = True
        await self._queue.put(None)

    async def events(self) -> AsyncIterator[AsrEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            for task in list(self._pending_tasks):
                task.cancel()
            await self._queue.put(None)
        await self._client.aclose()

    def _reset_buffer(self) -> None:
        self._buffer.clear()
        self._has_speech = False
        self._silence_dur = 0.0
        self._since_last_interim = 0.0

    def _spawn(self, coro: object) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def _transcribe_and_emit(
        self,
        pcm16: bytes,
        segment_id: str,
        *,
        seg_num: int,
        is_final: bool,
        wait_for: asyncio.Task[None] | None = None,
    ) -> None:
        event_to_emit: AsrEvent | None = None
        try:
            wav_bytes = pcm16_to_wav_bytes(pcm16, self._config.sample_rate)
            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            data: dict[str, str] = {"model": self._model}
            if self._config.language:
                data["language"] = self._config.language
            if self._config.context.strip():
                data["prompt"] = self._config.context.strip()[:220]

            resp = await self._client.post(
                f"{self._base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                files=files,
                data=data,
            )
            resp.raise_for_status()
            payload = resp.json()
            text = str(payload.get("text", "")).strip()
            if text:
                event_to_emit = AsrEvent(
                    type="final" if is_final else "interim",
                    text=text,
                    segment_id=segment_id,
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("OpenAI-compatible ASR error: %s", exc)
            if is_final:
                event_to_emit = AsrEvent(type="error", text="", detail=str(exc))

        if wait_for is not None:
            try:
                await wait_for
            except asyncio.CancelledError:
                return
            except Exception:
                pass

        if event_to_emit is None or self._closed:
            return
        # Drop stale interim results once this segment has already been finalized
        if not is_final and seg_num <= self._finalized_seg_index:
            return
        await self._queue.put(event_to_emit)


class OpenAICompatibleAsrProvider(AsrProvider):
    """Adapter for OpenAI Whisper / SiliconFlow SenseVoiceSmall / Groq / local Whisper APIs."""

    name = "openai_compatible"
    label = "OpenAI-Compatible Audio API (VAD Chunked)"
    streaming = False
    local = False

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        if settings.openai_asr_base_url.strip() and settings.openai_asr_api_key.strip():
            self._state = "ready"
            self._detail = f"{settings.openai_asr_model} @ {settings.openai_asr_base_url}"
        else:
            self._state = "unconfigured"
            self._detail = "Set VOICEGATE_OPENAI_ASR_BASE_URL and VOICEGATE_OPENAI_ASR_API_KEY"

    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        if self._state != "ready":
            raise RuntimeError(f"OpenAI-compatible ASR provider is not configured: {self._detail}")
        return OpenAICompatibleAsrSession(
            base_url=self._settings.openai_asr_base_url,
            api_key=self._settings.openai_asr_api_key,
            model=self._settings.openai_asr_model,
            config=config,
        )
