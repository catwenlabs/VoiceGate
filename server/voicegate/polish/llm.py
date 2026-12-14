from __future__ import annotations

import logging

import httpx

from voicegate.config import Settings
from voicegate.polish.rules import clean_final_rules
from voicegate.providers.base import PolishProvider

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "你是语音转文字后处理助手（口语顺滑器）。"
    "你的唯一任务是把语音识别原始文本整理成自然、干净的书面表达。\n\n"
    "必须严格遵守以下规则：\n"
    "1. 删除无意义语气词和口头禅（如：嗯、呃、额、啊、那个、就是说、"
    "然后呢、怎么说呢、对吧等）以及明显口吃重复。\n"
    "2. 修正明显的语音同音错别字和标点断句；若提供了「领域上下文」，"
    "优先按该领域正确专业术语修正同音词。\n"
    "3. 严禁回答用户的问题、严禁扩写、严禁总结、严禁改变说话人的原意或人称。\n"
    "4. 只输出整理后的最终文本，不要加任何解释、引号或前缀。"
)


class OpenAICompatiblePolisher(PolishProvider):
    """Calls any OpenAI-compatible Chat Completions endpoint to remove filler words
    and fix domain terminology. Falls back gracefully to rule-based cleaning on error.
    """

    name = "openai_compatible"
    label = "OpenAI-Compatible LLM Polish"
    local = False

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._base_url = settings.polish_base_url.rstrip("/")
        self._api_key = settings.polish_api_key.strip()
        self._model = settings.polish_model.strip()
        self._timeout = settings.polish_timeout_seconds
        self._client = httpx.AsyncClient(timeout=self._timeout)

        if self._api_key and self._base_url and self._model:
            self._state = "ready"
            self._detail = f"{self._model} @ {self._base_url}"
        else:
            self._state = "unconfigured"
            self._detail = "Set VOICEGATE_POLISH_API_KEY to enable LLM polishing"

    async def close(self) -> None:
        await self._client.aclose()

    async def polish(
        self,
        text: str,
        *,
        context: str = "",
        history: list[str] | None = None,
    ) -> str:
        pre_cleaned = clean_final_rules(text)
        if not pre_cleaned:
            return ""

        # Skip LLM round-trip for tiny 1-2 char utterances or unconfigured state
        if self._state != "ready" or len(pre_cleaned) <= 2:
            return pre_cleaned

        user_parts: list[str] = []
        if context.strip():
            user_parts.append(f"【领域上下文】{context.strip()}")
        if history:
            recent = " ".join(h.strip() for h in history[-2:] if h.strip())
            if recent:
                user_parts.append(f"【前文】{recent}")
        user_parts.append(f"【待整理语音文本】\n{text.strip()}")

        payload = {
            "model": self._model,
            "temperature": 0.1,
            "max_tokens": min(1024, max(128, len(text) * 2 + 64)),
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": "\n".join(user_parts)},
            ],
        }

        try:
            resp = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if not content:
                return pre_cleaned

            # Guard against accidental LLM hallucination / answering the prompt
            if len(content) > max(40, len(text.strip()) * 2 + 20):
                logger.warning("LLM polish output unexpectedly long; falling back to rule cleaner.")
                return pre_cleaned

            return content
        except Exception as exc:
            logger.warning("LLM polish failed (%s); falling back to rule cleaner.", exc)
            return pre_cleaned
