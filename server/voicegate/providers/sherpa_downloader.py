from __future__ import annotations

import logging
import tarfile
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

# Official k2-fsa/sherpa-onnx release archive URLs
ASR_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
PUNCT_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models"


def build_download_url(base_url: str, filename: str, mirror_url: str = "") -> str:
    """Build archive URL with optional China-friendly mirror prefix or custom base."""
    raw_url = f"{base_url.rstrip('/')}/{filename}"
    mirror = mirror_url.strip()
    if not mirror:
        return raw_url
    # Support prefix proxy mirrors such as https://ghfast.top/
    if mirror.endswith("/"):
        return f"{mirror}{raw_url}"
    # Or direct directory mirrors hosting the tarballs
    if "{url}" in mirror:
        return mirror.format(url=raw_url)
    return f"{mirror.rstrip('/')}/{filename}"


def ensure_tarball_model(
    *,
    models_dir: Path,
    model_name: str,
    release_base: str,
    required_files: tuple[str, ...],
    auto_download: bool = True,
    mirror_url: str = "",
) -> Path:
    """Ensure a sherpa-onnx model directory exists locally.

    Checks mounted `models_dir / model_name` first (zero network access if already present).
    Otherwise downloads and extracts the official `.tar.bz2` archive with resume support.
    """
    target_dir = models_dir / model_name
    if _has_required_files(target_dir, required_files):
        logger.info("Found local model directory: %s", target_dir)
        return target_dir

    if not auto_download:
        raise FileNotFoundError(
            f"Model '{model_name}' not found in {target_dir} and auto-download is disabled. "
            f"Mount the extracted model directory into {target_dir}."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{model_name}.tar.bz2"
    archive_path = models_dir / archive_name
    part_path = models_dir / f"{archive_name}.part"
    url = build_download_url(release_base, archive_name, mirror_url)

    logger.info("Downloading sherpa-onnx model '%s' from %s ...", model_name, url)
    _download_with_resume(url, part_path)
    part_path.replace(archive_path)

    logger.info("Extracting %s into %s ...", archive_name, models_dir)
    with tarfile.open(archive_path, "r:bz2") as tf:
        _safe_extract(tf, models_dir)

    try:
        archive_path.unlink(missing_ok=True)
    except OSError:
        pass

    if not _has_required_files(target_dir, required_files):
        raise RuntimeError(
            f"Extracted model '{model_name}' is missing required files: {required_files}"
        )

    logger.info("Model '%s' ready at %s", model_name, target_dir)
    return target_dir


def _has_required_files(directory: Path, required_files: tuple[str, ...]) -> bool:
    if not directory.is_dir():
        return False
    for candidate in required_files:
        # Support "a|b" alternatives (e.g. "encoder.int8.onnx|encoder.onnx")
        options = [c.strip() for c in candidate.split("|")]
        if not any((directory / opt).is_file() for opt in options):
            return False
    return True


def _download_with_resume(url: str, dest: Path) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    headers: dict[str, str] = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                return
            resp.raise_for_status()

            mode = "ab" if resp.status_code == 206 and existing > 0 else "wb"
            if mode == "wb":
                existing = 0

            total = int(resp.headers.get("content-length", "0") or "0") + existing
            downloaded = existing
            last_pct = -10

            with dest.open(mode) as fh:
                for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            logger.info(
                                "Downloading %s: %d%% (%.1f / %.1f MB)",
                                dest.name,
                                pct,
                                downloaded / (1024 * 1024),
                                total / (1024 * 1024),
                            )


def _safe_extract(tf: tarfile.TarFile, dest_dir: Path) -> None:
    base = dest_dir.resolve()
    for member in tf.getmembers():
        member_path = (dest_dir / member.name).resolve()
        if not str(member_path).startswith(str(base)):
            raise RuntimeError(f"Unsafe path in archive: {member.name}")
    tf.extractall(dest_dir)
