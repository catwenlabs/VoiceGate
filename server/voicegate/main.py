from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from voicegate import __version__
from voicegate.auth import AuthError, AuthManager
from voicegate.config import Settings
from voicegate.models import (
    HealthResponse,
    PolishRequest,
    PolishResponse,
    ProvidersResponse,
    SegmentRecord,
    SessionStartConfig,
    TokenIssueRequest,
    TokenIssueResponse,
)
from voicegate.polish import OpenAICompatiblePolisher, RuleOnlyPolisher, clean_live_interim
from voicegate.providers.base import AsrSessionConfig, ProviderRegistry
from voicegate.providers.dashscope import DashScopeProvider
from voicegate.providers.openai_compat import OpenAICompatibleAsrProvider
from voicegate.providers.sherpa import SherpaOnnxProvider

logger = logging.getLogger(__name__)
STATIC_DEMO_DIR = Path(__file__).parent / "static" / "demo"


def build_default_registry(settings: Settings) -> ProviderRegistry:
    registry = ProviderRegistry(default_asr=settings.default_asr_provider)
    registry.register_asr(SherpaOnnxProvider(settings))
    registry.register_asr(DashScopeProvider(settings))
    registry.register_asr(OpenAICompatibleAsrProvider(settings))

    registry.register_polish(OpenAICompatiblePolisher(settings))
    registry.register_polish(RuleOnlyPolisher())
    return registry


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def _join_segments(texts: list[str]) -> str:
    """Join Chinese/English segments cleanly without inserting awkward spaces between CJK chars."""
    out = ""
    for part in texts:
        piece = part.strip()
        if not piece:
            continue
        if not out:
            out = piece
            continue
        prev_ascii = out[-1].isascii() and out[-1].isalnum()
        next_ascii = piece[0].isascii() and piece[0].isalnum()
        out = f"{out} {piece}" if (prev_ascii and next_ascii) else f"{out}{piece}"
    return out


def create_app(
    settings: Settings | None = None,
    registry: ProviderRegistry | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    reg = registry or build_default_registry(cfg)
    auth = AuthManager(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await reg.startup_all()
        try:
            yield
        finally:
            await reg.shutdown_all()
            for polisher in reg._polish.values():
                close_fn = getattr(polisher, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res

    app = FastAPI(
        title="VoiceGate",
        version=__version__,
        description="Self-hosted real-time streaming voice-to-clean-text gateway",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=("*" not in cfg.cors_origin_list),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DEMO_DIR.is_dir():
        app.mount("/demo/assets", StaticFiles(directory=str(STATIC_DEMO_DIR)), name="demo-assets")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/demo")

    @app.get("/demo", include_in_schema=False)
    async def demo_page() -> FileResponse:
        index_path = STATIC_DEMO_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Demo UI not found.")
        return FileResponse(index_path)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        asr_infos = reg.list_asr_info()
        default_info = next(
            (p for p in asr_infos if p.name == reg.default_asr_name),
            asr_infos[0] if asr_infos else None,
        )
        if default_info and default_info.state == "ready":
            overall = "ready"
        elif any(p.state == "ready" for p in asr_infos):
            overall = "ready"
        elif any(p.state == "loading" for p in asr_infos):
            overall = "loading"
        else:
            overall = "degraded"

        return HealthResponse(
            status=overall,
            version=__version__,
            default_asr_provider=reg.default_asr_name,
            auth_mode="token" if auth.auth_required else "open",
            providers=reg.all_providers_info(),
        )

    @app.get("/v1/providers", response_model=ProvidersResponse)
    async def list_providers() -> ProvidersResponse:
        return ProvidersResponse(
            default_asr_provider=reg.default_asr_name,
            asr=reg.list_asr_info(),
            polish=reg.list_polish_info(),
        )

    @app.post("/v1/auth/token", response_model=TokenIssueResponse)
    async def issue_token(
        body: TokenIssueRequest | None = None,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> TokenIssueResponse:
        supplied = x_api_key or _extract_bearer(authorization)
        try:
            auth.verify_api_key(supplied)
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        req = body or TokenIssueRequest()
        token, exp, ttl = auth.issue_ws_token(
            subject=req.subject,
            ttl_seconds=req.ttl_seconds,
            allowed_provider=req.allowed_provider,
        )
        return TokenIssueResponse(token=token, expires_at=exp, ttl_seconds=ttl)

    @app.post("/v1/polish", response_model=PolishResponse)
    async def polish_text(
        body: PolishRequest,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> PolishResponse:
        supplied = x_api_key or _extract_bearer(authorization)
        try:
            auth.verify_ws_token(supplied)
        except AuthError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        polisher = reg.get_best_polish()
        polished = await polisher.polish(body.text, context=body.context, history=body.history)
        return PolishResponse(
            text=polished,
            raw_text=body.text,
            provider=polisher.name,
            changed=polished.strip() != body.text.strip(),
        )

    @app.websocket("/v1/transcribe")
    async def transcribe_ws(
        websocket: WebSocket,
        token: str | None = Query(default=None),
    ) -> None:
        origin = websocket.headers.get("origin")
        if not auth.verify_origin(origin):
            await websocket.close(code=4403, reason="Origin not allowed")
            return

        supplied_token = token or _extract_bearer(websocket.headers.get("authorization"))
        try:
            claims = auth.verify_ws_token(supplied_token)
        except AuthError as exc:
            await websocket.close(code=4401, reason=str(exc))
            return

        await websocket.accept()
        session_id = f"vg_{uuid.uuid4().hex[:12]}"
        send_lock = asyncio.Lock()

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        # Wait for optional initial "start" JSON message (or immediately accept binary PCM)
        first_audio: bytes | None = None
        start_cfg = SessionStartConfig()
        try:
            first_msg = await asyncio.wait_for(websocket.receive(), timeout=15.0)
            if first_msg.get("type") == "websocket.disconnect":
                return
            if first_msg.get("text"):
                data = json.loads(first_msg["text"])
                if data.get("type") == "stop":
                    await send_json(
                        {
                            "type": "done",
                            "session_id": session_id,
                            "text": "",
                            "raw_text": "",
                            "segments": [],
                        }
                    )
                    return
                if data.get("type") in (None, "start", "config"):
                    start_cfg = SessionStartConfig.model_validate(
                        {k: v for k, v in data.items() if k != "type"}
                    )
            elif first_msg.get("bytes"):
                first_audio = first_msg["bytes"]
        except TimeoutError:
            await send_json({"type": "error", "message": "Timed out waiting for start frame"})
            await websocket.close(code=4408)
            return
        except WebSocketDisconnect:
            return
        except Exception as exc:
            await send_json({"type": "error", "message": f"Invalid start config: {exc}"})
            await websocket.close(code=4400)
            return

        requested_provider = start_cfg.provider or claims.allowed_provider or reg.default_asr_name
        if claims.allowed_provider and requested_provider != claims.allowed_provider:
            await send_json(
                {
                    "type": "error",
                    "message": f"Token is restricted to provider '{claims.allowed_provider}'",
                }
            )
            await websocket.close(code=4403)
            return

        try:
            asr_provider = reg.get_asr(requested_provider)
            asr_session = asr_provider.create_session(
                AsrSessionConfig(
                    sample_rate=start_cfg.sample_rate,
                    language=start_cfg.language,
                    context=start_cfg.context,
                )
            )
            await asr_session.start()
        except Exception as exc:
            await send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=4503)
            return

        polisher = reg.get_best_polish()
        polish_mode = start_cfg.polish_mode or cfg.default_polish_mode
        current_context = start_cfg.context
        segments: list[SegmentRecord] = []
        segments_by_id: dict[str, SegmentRecord] = {}
        polish_tasks: set[asyncio.Task[None]] = set()
        client_disconnected = False

        await send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "provider": asr_provider.name,
                "polish_provider": polisher.name if polish_mode != "off" else "off",
                "polish_mode": polish_mode,
            }
        )

        async def polish_segment(record: SegmentRecord, history_snapshot: list[str]) -> None:
            try:
                cleaned = await polisher.polish(
                    record.raw_text,
                    context=current_context,
                    history=history_snapshot,
                )
                record.text = cleaned
                record.polished = True
                if not client_disconnected:
                    await send_json(
                        {
                            "type": "segment_polished",
                            "segment_id": record.segment_id,
                            "text": record.text,
                            "raw_text": record.raw_text,
                            "provider": polisher.name,
                        }
                    )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("Async segment polish failed: %s", exc)

        async def pump_events() -> None:
            seg_counter = 0
            async for ev in asr_session.events():
                if client_disconnected:
                    break
                if ev.type == "interim":
                    display = clean_live_interim(ev.text) if start_cfg.live_clean else ev.text
                    await send_json(
                        {
                            "type": "interim",
                            "segment_id": ev.segment_id or f"seg_{seg_counter + 1}",
                            "text": display,
                            "raw_text": ev.text,
                        }
                    )
                elif ev.type == "final":
                    seg_counter += 1
                    seg_id = ev.segment_id or f"seg_{seg_counter}"
                    record = SegmentRecord(
                        segment_id=seg_id,
                        raw_text=ev.text,
                        text=ev.text,
                        polished=False,
                    )
                    segments.append(record)
                    segments_by_id[seg_id] = record
                    await send_json(
                        {
                            "type": "segment_final",
                            "segment_id": seg_id,
                            "text": record.text,
                            "raw_text": record.raw_text,
                        }
                    )
                    if polish_mode == "segment":
                        history_snap = [s.text for s in segments[:-1][-2:]]
                        task = asyncio.create_task(polish_segment(record, history_snap))
                        polish_tasks.add(task)
                        task.add_done_callback(polish_tasks.discard)
                elif ev.type == "error":
                    await send_json(
                        {
                            "type": "error",
                            "message": ev.detail or ev.text or "ASR stream error",
                        }
                    )

        pump_task = asyncio.create_task(pump_events())

        try:
            if first_audio:
                await asr_session.feed_pcm(first_audio)

            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    client_disconnected = True
                    break
                if msg.get("bytes"):
                    await asr_session.feed_pcm(msg["bytes"])
                elif msg.get("text"):
                    ctrl = json.loads(msg["text"])
                    ctrl_type = ctrl.get("type")
                    if ctrl_type == "stop":
                        break
                    elif ctrl_type == "ping":
                        await send_json({"type": "pong"})
                    elif ctrl_type == "config" and "context" in ctrl:
                        current_context = str(ctrl.get("context") or "")

            if not client_disconnected:
                await asr_session.finish()
                await pump_task
                if polish_tasks:
                    await asyncio.gather(*list(polish_tasks), return_exceptions=True)

                raw_full = _join_segments([s.raw_text for s in segments])
                final_full = _join_segments([s.text for s in segments])

                if polish_mode == "final" and raw_full:
                    final_full = await polisher.polish(raw_full, context=current_context)

                await send_json(
                    {
                        "type": "done",
                        "session_id": session_id,
                        "text": final_full,
                        "raw_text": raw_full,
                        "segments": [s.model_dump() for s in segments],
                    }
                )
        except WebSocketDisconnect:
            client_disconnected = True
        except Exception as exc:
            logger.exception("WebSocket session %s error: %s", session_id, exc)
            if not client_disconnected:
                try:
                    await send_json({"type": "error", "message": str(exc)})
                except Exception:
                    pass
        finally:
            await asr_session.close()
            if not pump_task.done():
                pump_task.cancel()
                try:
                    await pump_task
                except asyncio.CancelledError:
                    pass
            for task in list(polish_tasks):
                if not task.done():
                    task.cancel()

    return app


app = create_app()


def run() -> None:
    cfg = Settings()
    uvicorn.run(
        "voicegate.main:app",
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    run()
