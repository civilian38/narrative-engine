"""Hugging Face Hub GGUF model validation, resolution, download, and cache management."""

import json
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from narrative_engine.config import get_default_model_dir


logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_segment(value: str) -> str:
    """Sanitize an identifier into a filesystem-safe single path segment.

    Args:
        value: Raw repository or revision string to sanitize.

    Returns:
        Filesystem-safe segment string (or ``"default"`` if empty after sanitization).
    """
    cleaned = _SAFE_SEGMENT_RE.sub("_", value).strip("._")
    return cleaned or "default"


def _metadata_path_for(target_path: Path) -> Path:
    """Return the sidecar metadata JSON path for a cached GGUF file.

    Args:
        target_path: Path to the cached ``.gguf`` file.

    Returns:
        Path to the sibling ``<filename>.metadata.json`` file.
    """
    return target_path.with_name(f"{target_path.name}.metadata.json")


def resolve_model_path(
    repo_id: str,
    model_filename: str | None = None,
    revision: str = "main",
    *,
    model_dir: str | Path | None = None,
    prune_other_models: bool = False,
) -> str:
    """Resolve and cache a local GGUF model file from Hugging Face Hub.

    Each ``(repo_id, revision, model_filename)`` is stored under its own
    subdirectory inside ``model_dir`` so multiple projects sharing the default
    cache directory do not overwrite or delete one another's models.

    Args:
        repo_id: Hugging Face repository ID in ``"organization/model"`` format.
        model_filename: Relative path to a ``.gguf`` file within the repository;
            may be omitted only when the repository contains exactly one GGUF file.
        revision: Branch name, tag, or commit hash to resolve.
        model_dir: Optional directory where GGUF models are cached. Defaults to
            :func:`narrative_engine.config.get_default_model_dir`.
        prune_other_models: If ``True``, remove other cached ``.gguf`` files in
            ``model_dir`` after confirming the requested model is available.

    Returns:
        Absolute or expanded string path to the cached local ``.gguf`` file.

    Raises:
        ValueError: If ``repo_id`` or ``model_filename`` is invalid, or if the
            repository contains zero or multiple GGUF files when ``model_filename``
            is omitted.
    """
    validate_repo_id(repo_id)
    if model_filename is not None:
        validate_model_filename(model_filename)
    else:
        logger.info("Looking up GGUF files in Hugging Face repo %s", repo_id)
        try:
            model_files = sorted(
                filename
                for filename in HfApi().list_repo_files(repo_id=repo_id, revision=revision)
                if filename.lower().endswith(".gguf")
            )
        except Exception:
            logger.exception(
                "Could not inspect Hugging Face repo %s",
                repo_id,
            )
            raise
        if not model_files:
            raise ValueError(f"No GGUF files were found in Hugging Face repo {repo_id}.")
        if len(model_files) > 1:
            raise ValueError(
                f"Hugging Face repo {repo_id} contains multiple GGUF files: "
                f"{', '.join(model_files)}. Pass model_filename to select one."
            )
        model_filename = model_files[0]

    base_dir = (
        Path(model_dir).expanduser()
        if model_dir is not None
        else get_default_model_dir()
    )
    repo_slug = _sanitize_segment(repo_id.replace("/", "--"))
    revision_slug = _sanitize_segment(revision)
    target_path = base_dir / repo_slug / revision_slug / Path(model_filename)
    metadata_path = _metadata_path_for(target_path)

    requested_model = {
        "repo_id": repo_id,
        "filename": model_filename,
        "revision": revision,
    }

    if target_path.is_file() and _read_model_state(metadata_path) == requested_model:
        logger.info("Using already downloaded model %s (%s)", repo_id, target_path.name)
        if prune_other_models:
            _prune_other_models(base_dir, keep_target=target_path)
        return str(target_path)

    logger.info(
        "Checking Hugging Face model availability: repo=%s file=%s revision=%s",
        repo_id,
        model_filename,
        revision,
    )
    try:
        availability = hf_hub_download(
            repo_id=repo_id,
            filename=model_filename,
            revision=revision,
            dry_run=True,
        )
    except Exception:
        logger.exception(
            "Hugging Face model check failed; keeping existing cached models in %s",
            base_dir,
        )
        raise

    size = getattr(availability, "file_size", None)
    logger.info(
        "Hugging Face model is available: repo=%s file=%s size_bytes=%s",
        repo_id,
        model_filename,
        size if size is not None else "unknown",
    )

    if prune_other_models:
        _prune_other_models(base_dir, keep_target=target_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = target_path.parent / f".model_download_{uuid.uuid4().hex}"

    logger.info(
        "Starting model download: repo=%s file=%s revision=%s destination=%s",
        repo_id,
        model_filename,
        revision,
        target_path,
    )
    try:
        downloaded_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=model_filename,
                revision=revision,
                local_dir=temporary_dir,
            )
        )
        downloaded_path.replace(target_path)
    except Exception:
        logger.exception(
            "Model download failed: repo=%s file=%s",
            repo_id,
            model_filename,
        )
        _delete_model_state(metadata_path)
        raise
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir, ignore_errors=True)

    try:
        metadata_path.write_text(
            json.dumps(requested_model, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        logger.exception(
            "Model downloaded but could not save its metadata: %s",
            metadata_path,
        )

    logger.info(
        "Model download completed: repo=%s file=%s size_bytes=%s path=%s",
        repo_id,
        model_filename,
        target_path.stat().st_size,
        target_path,
    )
    return str(target_path)


def _prune_other_models(base_dir: Path, *, keep_target: Path) -> None:
    """Delete other cached ``.gguf`` files and sidecar metadata under ``base_dir``.

    Args:
        base_dir: Root model cache directory to scan recursively.
        keep_target: Cached ``.gguf`` file path to preserve.
    """
    if not base_dir.is_dir():
        return
    resolved_keep = keep_target.resolve()
    for existing_path in sorted(base_dir.rglob("*.gguf")):
        if existing_path.resolve() == resolved_keep:
            continue
        logger.info("Deleting existing model: %s", existing_path)
        try:
            existing_path.unlink()
        except Exception:
            logger.exception("Could not delete existing model: %s", existing_path)
            raise
        _delete_model_state(_metadata_path_for(existing_path))
        logger.info("Deleted existing model: %s", existing_path)


def _read_model_state(metadata_path: Path) -> dict[str, Any] | None:
    """Read and return cached model metadata, or ``None`` if unavailable.

    Args:
        metadata_path: Path to the sidecar metadata JSON file.

    Returns:
        Parsed metadata dictionary, or ``None`` if missing or unreadable.
    """
    if not metadata_path.is_file():
        return None
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read model state file: %s", metadata_path)
        return None
    return data if isinstance(data, dict) else None


def _delete_model_state(metadata_path: Path) -> None:
    """Remove a cached model metadata file if it exists.

    Args:
        metadata_path: Path to the sidecar metadata JSON file to delete.
    """
    if metadata_path.is_file():
        logger.info("Deleting previous model metadata: %s", metadata_path)
        metadata_path.unlink()


def validate_repo_id(repo_id: str) -> None:
    """Validate that a Hugging Face repository ID has ``organization/model`` format.

    Args:
        repo_id: Repository identifier to validate.

    Raises:
        ValueError: If ``repo_id`` does not contain exactly two non-empty,
            non-traversal segments separated by ``"/"``.
    """
    parts = repo_id.split("/")
    if len(parts) != 2 or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("repo_id must have the form 'organization/model'.")


def validate_model_filename(model_filename: str) -> None:
    """Validate that a model filename is a safe relative ``.gguf`` path.

    Args:
        model_filename: Relative GGUF filename to validate.

    Raises:
        ValueError: If ``model_filename`` is absolute, traverses parent directories,
            or does not end with ``.gguf``.
    """
    path = Path(model_filename)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".gguf":
        raise ValueError("model_filename must be a relative path to a .gguf file.")


_validate_repo_id = validate_repo_id
_validate_model_filename = validate_model_filename
