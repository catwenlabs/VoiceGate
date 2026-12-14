from __future__ import annotations

import logging
import shutil
import tarfile
from collections.abc import Callable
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
    on_progress: Callable[[str], None] | None = None,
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

    def _report(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    for attempt in range(2):
        _report(f"Downloading {model_name} ...")
        logger.info("Downloading sherpa-onnx model '%s' from %s ...", model_name, url)
        _download_with_resume(url, part_path, label=model_name, on_progress=on_progress)
        part_path.replace(archive_path)

        _report(f"Extracting {model_name} ...")
        logger.info("Extracting %s into %s ...", archive_name, models_dir)
        try:
            with tarfile.open(archive_path, "r:bz2") as tf:
                _safe_extract(tf, models_dir)
            break
        except (tarfile.TarError, EOFError, OSError) as exc:
            archive_path.unlink(missing_ok=True)
            part_path.unlink(missing_ok=True)
            if target_dir.exists() and not _has_required_files(target_dir, required_files):
                shutil.rmtree(target_dir, ignore_errors=True)
            if attempt == 0:
                logger.warning(
                    "Archive extraction failed for '%s' (%s); retrying clean download.",
                    model_name,
                    exc,
                )
                continue
            raise RuntimeError(f"Failed to extract model '{model_name}': {exc}") from exc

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


def _download_with_resume(
    url: str,
    dest: Path,
    *,
    label: str = "",
    on_progress: Callable[[str], None] | None = None,
) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    headers: dict[str, str] = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    display_name = label or dest.name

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
                        if pct >= last_pct + 5:
                            last_pct = pct
                            dl_mb = downloaded / (1024 * 1024)
                            total_mb = total / (1024 * 1024)
                            progress_msg = (
                                f"Downloading {display_name}: {pct}% "
                                f"({dl_mb:.1f} / {total_mb:.1f} MB)"
                            )
                            if on_progress is not None:
                                on_progress(progress_msg)
                            if pct % 10 == 0 or pct == 100:
                                logger.info("%s", progress_msg)


def _safe_extract(tf: tarfile.TarFile, dest_dir: Path) -> None:
    base = dest_dir.resolve()
    for member in tf.getmembers():
        if member.isdev():
            raise RuntimeError(f"Unsupported device/special file in archive: {member.name}")
        member_path = (dest_dir / member.name).resolve()
        if not member_path.is_relative_to(base):
            raise RuntimeError(f"Unsafe path in archive: {member.name}")
        if member.issym() or member.islnk():
            link_target = (member_path.parent / member.linkname).resolve()
            if not link_target.is_relative_to(base):
                raise RuntimeError(f"Unsafe link target in archive: {member.name}")
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dest_dir, filter="data")
    else:
        tf.extractall(dest_dir)
