import io
import tarfile
from pathlib import Path

import pytest

from voicegate.config import Settings
from voicegate.main import build_default_registry
from voicegate.providers.sherpa_downloader import (
    ASR_RELEASE_BASE,
    _safe_extract,
    build_download_url,
)


def test_default_registry_contains_three_asr_and_two_polish_providers():
    settings = Settings(sherpa_enabled=False, dashscope_api_key="", openai_asr_api_key="")
    reg = build_default_registry(settings)

    asr_names = {p.name for p in reg.list_asr_info()}
    assert asr_names == {"sherpa", "dashscope", "openai_compatible"}

    # With no LLM key, best polish falls back cleanly to rule_only
    assert reg.get_best_polish().name == "rule_only"

    with pytest.raises(KeyError):
        reg.get_asr("nonexistent")


def test_mirror_url_builder():
    fname = "sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2"
    direct = build_download_url(ASR_RELEASE_BASE, fname, "")
    assert direct == f"{ASR_RELEASE_BASE}/{fname}"

    prefix = build_download_url(ASR_RELEASE_BASE, fname, "https://ghfast.top/")
    assert prefix == f"https://ghfast.top/{ASR_RELEASE_BASE}/{fname}"

    custom_dir = build_download_url(ASR_RELEASE_BASE, fname, "https://mirror.local/models")
    assert custom_dir == f"https://mirror.local/models/{fname}"


def test_safe_extract_rejects_sibling_prefix_traversal(tmp_path: Path):
    dest = tmp_path / "models"
    dest.mkdir()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        info = tarfile.TarInfo(name="../models2/evil.txt")
        data = b"pwned"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:bz2") as tf:
        with pytest.raises(RuntimeError, match="Unsafe path"):
            _safe_extract(tf, dest)
