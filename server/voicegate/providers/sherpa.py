from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from voicegate.config import Settings
from voicegate.providers.base import AsrEvent, AsrProvider, AsrSession, AsrSessionConfig
from voicegate.providers.sherpa_downloader import (
    ASR_RELEASE_BASE,
    PUNCT_RELEASE_BASE,
    ensure_tarball_model,
)

logger = logging.getLogger(__name__)


def _pick_file(directory: Path, *candidates: str) -> str:
    for name in candidates:
        path = directory / name
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"None of {candidates} found in {directory}")


class SherpaAsrSession(AsrSession):
    def __init__(
        self,
        recognizer: Any,
        punctuation: Any | None,
        config: AsrSessionConfig,
    ) -> None:
        self._recognizer = recognizer
        self._punctuation = punctuation
        self._config = config
        self._stream: Any = None
        self._queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()
        self._last_partial = ""
        self._seg_index = 0
        self._closed = False
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._stream = await asyncio.to_thread(self._recognizer.create_stream)

    async def feed_pcm(self, pcm16: bytes) -> None:
        if self._closed or not pcm16 or self._stream is None:
            return
        async with self._lock:
            if self._closed:
                return
            samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
            events = await asyncio.to_thread(self._decode_chunk, samples, False)
            for ev in events:
                await self._queue.put(ev)

    async def finish(self) -> None:
        if self._closed:
            return
        async with self._lock:
            if self._closed:
                return
            if self._stream is not None:
                # Feed 0.6s trailing silence to flush remaining decoder lookahead
                tail = np.zeros(int(self._config.sample_rate * 0.6), dtype=np.float32)
                events = await asyncio.to_thread(self._decode_chunk, tail, True)
                for ev in events:
                    await self._queue.put(ev)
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
            await self._queue.put(None)

    def _decode_chunk(self, samples: np.ndarray, is_final_flush: bool) -> list[AsrEvent]:
        out: list[AsrEvent] = []
        stream = self._stream
        rec = self._recognizer

        stream.accept_waveform(self._config.sample_rate, samples)
        if is_final_flush:
            stream.input_finished()

        while rec.is_ready(stream):
            rec.decode_stream(stream)

        text = str(rec.get_result(stream)).strip()
        is_ep = rec.is_endpoint(stream)

        if text and text != self._last_partial:
            self._last_partial = text
            out.append(
                AsrEvent(
                    type="interim",
                    text=text,
                    segment_id=f"seg_{self._seg_index + 1}",
                )
            )

        if is_ep or is_final_flush:
            if text:
                self._seg_index += 1
                finalized = self._add_punctuation(text)
                out.append(
                    AsrEvent(
                        type="final",
                        text=finalized,
                        segment_id=f"seg_{self._seg_index}",
                    )
                )
            rec.reset(stream)
            self._last_partial = ""

        return out

    def _add_punctuation(self, text: str) -> str:
        if self._punctuation is None or not text:
            return text
        try:
            return str(self._punctuation.add_punctuation(text)).strip() or text
        except Exception as exc:
            logger.debug("Punctuation skipped due to error: %s", exc)
            return text


class SherpaOnnxProvider(AsrProvider):
    """Local CPU streaming ASR provider backed by sherpa-onnx Paraformer + CT-Transformer punct."""

    name = "sherpa"
    label = "Sherpa-ONNX Local Streaming (CPU)"
    streaming = True
    local = True

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._recognizer: Any = None
        self._punctuation: Any = None
        self._init_task: asyncio.Task[None] | None = None

        if not settings.sherpa_enabled:
            self._state = "unconfigured"
            self._detail = "Disabled via VOICEGATE_SHERPA_ENABLED=false"
        else:
            self._state = "loading"
            self._detail = "Waiting for model initialization"

    async def startup(self) -> None:
        if not self._settings.sherpa_enabled:
            return
        # Load/download models in background so HTTP server & /health come up immediately
        self._init_task = asyncio.create_task(self._load_models_bg())

    async def shutdown(self) -> None:
        if self._init_task and not self._init_task.done():
            self._init_task.cancel()
            try:
                await self._init_task
            except asyncio.CancelledError:
                pass

    async def _load_models_bg(self) -> None:
        self._state = "loading"
        self._detail = f"Preparing {self._settings.sherpa_asr_model}"
        try:
            recognizer, punctuation = await asyncio.to_thread(self._init_sync)
            self._recognizer = recognizer
            self._punctuation = punctuation
            punct_note = " + punctuation" if punctuation is not None else ""
            self._state = "ready"
            self._detail = f"{self._settings.sherpa_asr_model}{punct_note}"
            logger.info("Sherpa-ONNX provider ready (%s)", self._detail)
        except Exception as exc:
            self._state = "error"
            self._detail = str(exc)
            logger.exception("Failed to initialize Sherpa-ONNX provider: %s", exc)

    def _update_detail(self, msg: str) -> None:
        self._detail = msg

    def _init_sync(self) -> tuple[Any, Any | None]:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx package is not installed. Run `pip install sherpa-onnx` "
                "or install with `uv sync --extra sherpa`."
            ) from exc

        asr_dir = ensure_tarball_model(
            models_dir=self._settings.models_dir,
            model_name=self._settings.sherpa_asr_model,
            release_base=ASR_RELEASE_BASE,
            required_files=(
                "tokens.txt",
                "encoder.int8.onnx|encoder.onnx",
                "decoder.int8.onnx|decoder.onnx",
            ),
            auto_download=self._settings.auto_download_models,
            mirror_url=self._settings.model_mirror_url,
            on_progress=self._update_detail,
        )

        self._update_detail(f"Loading ASR model {self._settings.sherpa_asr_model} ...")
        tokens = _pick_file(asr_dir, "tokens.txt")
        encoder = _pick_file(asr_dir, "encoder.int8.onnx", "encoder.onnx")
        decoder = _pick_file(asr_dir, "decoder.int8.onnx", "decoder.onnx")

        recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            num_threads=self._settings.sherpa_num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=self._settings.sherpa_rule1_silence,
            rule2_min_trailing_silence=self._settings.sherpa_rule2_silence,
            rule3_min_utterance_length=self._settings.sherpa_rule3_max_length,
        )

        punctuation = None
        if self._settings.sherpa_enable_punct:
            try:
                punct_dir = ensure_tarball_model(
                    models_dir=self._settings.models_dir,
                    model_name=self._settings.sherpa_punct_model,
                    release_base=PUNCT_RELEASE_BASE,
                    required_files=("model.int8.onnx|model.onnx",),
                    auto_download=self._settings.auto_download_models,
                    mirror_url=self._settings.model_mirror_url,
                    on_progress=self._update_detail,
                )
                self._update_detail(
                    f"Loading punctuation model {self._settings.sherpa_punct_model} ..."
                )
                punct_model = _pick_file(punct_dir, "model.int8.onnx", "model.onnx")
                punct_cfg = sherpa_onnx.OfflinePunctuationConfig(
                    model=sherpa_onnx.OfflinePunctuationModelConfig(
                        ct_transformer=punct_model,
                        num_threads=1,
                        debug=False,
                        provider="cpu",
                    )
                )
                punctuation = sherpa_onnx.OfflinePunctuation(punct_cfg)
            except Exception as exc:
                logger.warning("Punctuation model unavailable (%s); continuing without it.", exc)

        return recognizer, punctuation

    def create_session(self, config: AsrSessionConfig) -> AsrSession:
        if self._state != "ready" or self._recognizer is None:
            raise RuntimeError(
                f"Sherpa-ONNX provider is not ready (state={self._state}): {self._detail}"
            )
        return SherpaAsrSession(self._recognizer, self._punctuation, config)
