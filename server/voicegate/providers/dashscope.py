from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import websockets

from voicegate.config import Settings
from voicegate.providers.base import AsrEvent, AsrProvider, AsrSession, AsrSessionConfig

logger = logging.getLogger(__name__)


class DashScopeAsrSession(AsrSession):
    """Streaming session for Alibaba Cloud DashScope paraformer-realtime-v2 duplex WebSocket."""

    def __init__(self, settings: Settings, config: AsrSessionConfig) -> None:
        self._settings = settings
        self._config = config
        self._task_id = uuid.uuid4().hex
        self._ws: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._started_event = asyncio.Event()
        self._start_error: str | None = None
        self._queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()
        self._closed = False
        self._seg_index = 0
        self._last_partial = ""

    async def start(self) -> None:
        headers = {
            "Authorization": f"Bearer {self._settings.dashscope_api_key.strip()}",
        }
        if self._settings.dashscope_workspace.strip():
            headers["X-DashScope-WorkSpace"] = self._settings.dashscope_workspace.strip()

        self._ws = await websockets.connect(
            self._settings.dashscope_ws_url,
            additional_headers=headers,
            max_size=2 * 1024 * 1024,
        )
        self._recv_task = asyncio.create_task(self._recv_loop())

        run_task_msg = {
            "header": {
                "action": "run-task",
                "task_id": self._task_id,
                "streaming": "duplex",
            },
            "payload": {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": self._settings.dashscope_model,
                "parameters": {
                    "format": "pcm",
                    "sample_rate": self._config.sample_rate,
                    "disfluency_removal_enabled": True,
                    "punctuation_prediction_enabled": True,
                },
                "input": {},
            },
        }
        try:
            await self._ws.send(json.dumps(run_task_msg))
            await asyncio.wait_for(self._started_event.wait(), timeout=10.0)
        except Exception:
            await self.close()
            raise

        if self._start_error:
            await self.close()
            raise RuntimeError(self._start_error)

    async def feed_pcm(self, pcm16: bytes) -> None:
        if self._closed or self._ws is None or not pcm16:
            return
        await self._ws.send(pcm16)

    async def finish(self) -> None:
        if self._closed or self._ws is None:
            return
        finish_msg = {
            "header": {
                "action": "finish-task",
                "task_id": self._task_id,
                "streaming": "duplex",
            },
            "payload": {"input": {}},
        }
        try:
            await self._ws.send(json.dumps(finish_msg))
        except Exception:
            await self.close()

    async def events(self) -> AsyncIterator[AsrEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
        await self._queue.put(None)

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                header = msg.get("header", {})
                event_name = header.get("event", "")

                if event_name == "task-started":
                    self._started_event.set()
                elif event_name == "result-generated":
                    sentence = (
                        msg.get("payload", {})
                        .get("output", {})
                        .get("sentence", {})
                    )
                    text = str(sentence.get("text", "")).strip()
                    is_end = bool(sentence.get("sentence_end", False))
                    if is_end and text:
                        self._seg_index += 1
                        self._last_partial = ""
                        await self._queue.put(
                            AsrEvent(
                                type="final",
                                text=text,
                                segment_id=f"seg_{self._seg_index}",
                            )
                        )
                    elif text and text != self._last_partial:
                        self._last_partial = text
                        await self._queue.put(
                            AsrEvent(
                                type="interim",
                                text=text,
                                segment_id=f"seg_{self._seg_index + 1}",
                            )
                        )
                elif event_name == "task-finished":
                    break
                elif event_name == "task-failed":
                    err_msg = header.get("error_message") or "DashScope task failed"
                    if not self._started_event.is_set():
                        self._start_error = err_msg
                        self._started_event.set()
                    else:
                        await self._queue.put(AsrEvent(type="error", text="", detail=err_msg))
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("DashScope receive loop error: %s", exc)
            if not self._started_event.is_set():
                self._start_error = str(exc)
                self._started_event.set()
            else:
                await self._queue.put(AsrEvent(type="error", text="", detail=str(exc)))
        finally:
            self._closed = True
            await self._queue.put(None)


class DashScopeProvider(AsrProvider):
    """Alibaba Cloud Bailian / DashScope Paraformer real-time WebSocket ASR provider."""

    name = "dashscope"
    label = "Alibaba DashScope (Paraformer Realtime)"
    streaming = True
    local = False

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        if settings.dashscope_api_key.strip():
            self._state = "ready"
            self._detail = settings.dashscope_model
        else:
            self._state = "unconfigured"
            self._detail = "Set VOICEGATE_DASHSCOPE_API_KEY to enable"

    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        if self._state != "ready":
            raise RuntimeError(f"DashScope provider is not configured: {self._detail}")
        return DashScopeAsrSession(self._settings, config)
