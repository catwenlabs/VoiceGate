from __future__ import annotations

import re

from voicegate.providers.base import PolishProvider

# Standalone Chinese vocal hesitations at clause boundaries or repeated
_LEADING_FILLERS_RE = re.compile(
    r"^(?:[嗯呃额啊哦噢唉哎唔呐哈呀哇]+[，,、。.\s]*)+",
)
_MID_FILLERS_RE = re.compile(
    r"(?<=[，,。！？!?\s])(?:(?:嗯+|呃+|额+|啊+|哦+|噢+|唉+|唔+|那个|就是说|然后呢|怎么说呢|嗯那个|呃那个)[，,、\s]+)+",
)
_TRAILING_HESITATION_RE = re.compile(
    r"[，,、\s]*(?:[嗯呃额唔]+)$",
)
# Collapse obvious verbal stutters like "我我我觉得" -> "我觉得" or "这个这个" -> "这个"
_CHAR_STUTTER_RE = re.compile(r"([\u4e00-\u9fff])\1{2,}")
_PHRASE_STUTTER_RE = re.compile(
    r"(那个|这个|就是|然后|其实|但是|所以|因为|如果|可以|觉得|应该)(?:[，,、\s]*\1)+"
)
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
# Remove stray space between Chinese characters while keeping English word spacing
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_DUP_PUNCT_RE = re.compile(r"([，,。！？!?;；、])\1+")
_LEADING_PUNCT_RE = re.compile(r"^[，,、；;：:\s]+")


def clean_live_interim(text: str) -> str:
    """Zero-latency light cleaner safe for partial/interim speech."""
    if not text:
        return ""
    cleaned = _CJK_SPACE_RE.sub("", text.strip())
    cleaned = _LEADING_FILLERS_RE.sub("", cleaned)
    cleaned = _PHRASE_STUTTER_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip() or text.strip()


def clean_final_rules(text: str) -> str:
    """Deterministic rule-based cleaner for finalized segments or no-LLM fallback."""
    if not text:
        return ""
    original = text.strip()
    cleaned = _CJK_SPACE_RE.sub("", original)
    cleaned = _LEADING_FILLERS_RE.sub("", cleaned)
    cleaned = _MID_FILLERS_RE.sub("", cleaned)
    cleaned = _TRAILING_HESITATION_RE.sub("", cleaned)
    cleaned = _PHRASE_STUTTER_RE.sub(r"\1", cleaned)
    cleaned = _CHAR_STUTTER_RE.sub(r"\1", cleaned)
    cleaned = _DUP_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _LEADING_PUNCT_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned or original


class RuleOnlyPolisher(PolishProvider):
    name = "rule_only"
    label = "Local Rules (Zero Latency)"
    local = True

    def __init__(self) -> None:
        super().__init__()
        self._state = "ready"
        self._detail = "Built-in filler-word & stutter cleaner"

    async def polish(
        self,
        text: str,
        *,
        context: str = "",
        history: list[str] | None = None,
    ) -> str:
        return clean_final_rules(text)
