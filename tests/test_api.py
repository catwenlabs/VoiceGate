from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from voicegate.config import Settings
from voicegate.main import create_app
from voicegate.polish.rules import RuleOnlyPolisher
from voicegate.providers.base import (
    AsrEvent,
    AsrProvider,
    AsrSession,
    AsrSessionConfig,
    PolishProvider,
    ProviderRegistry,
)


class MockStreamingSession(AsrSession):
    def __init__(self) -> None:
        self._queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()
        self._chunks = 0

    async def start(self) -> None:
        return None

    async def feed_pcm(self, pcm16: bytes) -> None:
        self._chunks += 1
        if self._chunks == 1:
            await self._queue.put(
                AsrEvent(type="interim", text="嗯那个宏观经济", segment_id="seg_1")
            )
        elif self._chunks == 2:
            await self._queue.put(
                AsrEvent(
                    type="final",
                    text="嗯，那个宏观经济其实很有趣。",
                    segment_id="seg_1",
                )
            )

    async def finish(self) -> None:
        await self._queue.put(None)

    async def events(self) -> AsyncIterator[AsrEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        await self._queue.put(None)


class MockAsrProvider(AsrProvider):
    name = "mock_asr"
    label = "Mock Streaming ASR"
    streaming = True
    local = True

    def __init__(self) -> None:
        super().__init__()
        self._state = "ready"
        self._detail = "In-memory test provider"

    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        return MockStreamingSession()


class MockLlmPolisher(PolishProvider):
    name = "openai_compatible"
    label = "Mock LLM Polish"
    local = False

    def __init__(self) -> None:
        super().__init__()
        self._state = "ready"

    async def polish(
        self,
        text: str,
        *,
        context: str = "",
        history: list[str] | None = None,
    ) -> str:
        if "宏观" in text:
            return "宏观经济其实很有趣。"
        return text


def _make_test_app(api_keys: str = "") -> TestClient:
    settings = Settings(
        default_asr_provider="mock_asr",
        api_keys=api_keys,
        static_token="",
        token_secret="test-secret-key",
        sherpa_enabled=False,
    )
    reg = ProviderRegistry(default_asr="mock_asr")
    reg.register_asr(MockAsrProvider())
    reg.register_polish(MockLlmPolisher())
    reg.register_polish(RuleOnlyPolisher())
    app = create_app(settings=settings, registry=reg)
    return TestClient(app)


def test_http_health_providers_demo_and_polish():
    with _make_test_app() as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["default_asr_provider"] == "mock_asr"

        p = client.get("/v1/providers")
        assert p.status_code == 200
        assert p.json()["asr"][0]["name"] == "mock_asr"

        d = client.get("/demo")
        assert d.status_code == 200
        assert "VoiceGate" in d.text

        pol = client.post(
            "/v1/polish",
            json={"text": "嗯，那个宏观经济其实很有趣。", "context": "宏观经济学"},
        )
        assert pol.status_code == 200
        assert pol.json()["text"] == "宏观经济其实很有趣。"
        assert pol.json()["changed"] is True


def test_ws_streaming_interim_final_polished_done():
    with _make_test_app() as client:
        with client.websocket_connect("/v1/transcribe") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "provider": "mock_asr",
                    "polish_mode": "segment",
                    "context": "宏观经济学",
                }
            )
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["provider"] == "mock_asr"
            assert ready["polish_provider"] == "openai_compatible"

            ws.send_bytes(b"\x00\x01" * 1600)
            interim = ws.receive_json()
            assert interim["type"] == "interim"
            assert interim["text"] == "那个宏观经济"
            assert interim["raw_text"] == "嗯那个宏观经济"

            ws.send_bytes(b"\x00\x01" * 1600)
            final = ws.receive_json()
            assert final["type"] == "segment_final"
            assert final["segment_id"] == "seg_1"

            ws.send_json({"type": "stop"})

            received = []
            while True:
                msg = ws.receive_json()
                received.append(msg)
                if msg["type"] == "done":
                    break

            types = [m["type"] for m in received]
            assert "segment_polished" in types
            done = received[-1]
            assert done["text"] == "宏观经济其实很有趣。"
            assert done["raw_text"] == "嗯，那个宏观经济其实很有趣。"


def test_token_auth_flow_on_ws():
    with _make_test_app(api_keys="secret-app-key") as client:
        # Missing API key rejected
        bad = client.post("/v1/auth/token")
        assert bad.status_code == 401

        # Valid API key issues short-lived WS token
        ok = client.post(
            "/v1/auth/token",
            headers={"Authorization": "Bearer secret-app-key"},
            json={"subject": "studyos", "ttl_seconds": 120},
        )
        assert ok.status_code == 200
        ws_token = ok.json()["token"]

        with client.websocket_connect(f"/v1/transcribe?token={ws_token}") as ws:
            ws.send_json({"type": "start", "polish_mode": "off"})
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            ws.send_json({"type": "stop"})
            done = ws.receive_json()
            assert done["type"] == "done"


def test_ws_immediate_stop_returns_empty_done():
    with _make_test_app() as client:
        with client.websocket_connect("/v1/transcribe") as ws:
            ws.send_json({"type": "stop"})
            done = ws.receive_json()
            assert done["type"] == "done"
            assert done["text"] == ""
            assert done["segments"] == []
