import asyncio
import io
import wave

import numpy as np
import pytest

from voicegate.providers.base import AsrEvent, AsrSessionConfig
from voicegate.providers.openai_compat import (
    OpenAICompatibleAsrSession,
    compute_rms,
    pcm16_to_wav_bytes,
)


def test_pcm16_to_wav_bytes_produces_valid_mono_16k_wav():
    samples = np.zeros(1600, dtype=np.int16)
    wav_data = pcm16_to_wav_bytes(samples.tobytes(), sample_rate=16000)

    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


def test_compute_rms_distinguishes_silence_and_speech():
    silence = np.zeros(1600, dtype=np.int16).tobytes()
    loud = np.full(1600, 10000, dtype=np.int16).tobytes()
    assert compute_rms(silence) == 0.0
    assert compute_rms(loud) > 0.25


@pytest.mark.asyncio
async def test_openai_session_preserves_segment_order_and_drops_stale_interim():
    session = OpenAICompatibleAsrSession(
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="test-model",
        config=AsrSessionConfig(sample_rate=16000, language="zh"),
        silence_seconds=0.3,
        interim_interval_seconds=1.2,
    )

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self._text = text

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"text": self._text}

    calls = 0

    async def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        call_no = calls
        # Call 1 (seg_1 interim) finishes slowly AFTER seg_1 is already finalized
        if call_no == 1:
            await asyncio.sleep(0.12)
            return _FakeResp("stale interim")
        # Call 2 (seg_1 final) finishes slower than Call 3 (seg_2 final)
        if call_no == 2:
            await asyncio.sleep(0.08)
            return _FakeResp("第一句")
        await asyncio.sleep(0.01)
        return _FakeResp("第二句")

    session._client.post = fake_post  # type: ignore[method-assign]

    loud_200ms = np.full(3200, 12000, dtype=np.int16).tobytes()
    silence_200ms = np.zeros(3200, dtype=np.int16).tobytes()

    # Segment 1: 1.4s speech (triggers interim at 1.2s) + 0.4s silence (triggers final)
    for _ in range(7):
        await session.feed_pcm(loud_200ms)
    for _ in range(2):
        await session.feed_pcm(silence_200ms)

    # Segment 2: 0.4s speech + finish()
    for _ in range(2):
        await session.feed_pcm(loud_200ms)
    await session.finish()

    events: list[AsrEvent] = []
    async for ev in session.events():
        events.append(ev)
    await session.close()

    assert [e.type for e in events] == ["final", "final"]
    assert [e.segment_id for e in events] == ["seg_1", "seg_2"]
    assert [e.text for e in events] == ["第一句", "第二句"]
