import json
import logging
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from narrative_engine.config import MODEL_DIR, MODEL_STATE_PATH


logger = logging.getLogger(__name__)


def resolve_model_path(
    repo_id: str,
    model_filename: str | None = None,
    revision: str = "main",
) -> str:
    """Resolve and cache a single local GGUF model file from Hugging Face Hub.

    Args:
        repo_id: Hugging Face repository ID in ``"organization/model"`` format.
        model_filename: Relative path to a ``.gguf`` file within the repository;
            may be omitted only when the repository contains exactly one GGUF file.
        revision: Branch name, tag, or commit hash to resolve.
    """
    _validate_repo_id(repo_id)
    if model_filename is not None:
        _validate_model_filename(model_filename)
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
                "Could not inspect Hugging Face repo; keeping any existing model in %s",
                MODEL_DIR,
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

    target_path = MODEL_DIR / Path(model_filename).name
    requested_model = {
        "repo_id": repo_id,
        "filename": model_filename,
        "revision": revision,
    }
    existing_models = sorted(MODEL_DIR.glob("*.gguf")) if MODEL_DIR.is_dir() else []
    temporary_dir = MODEL_DIR / ".model_download"
    if temporary_dir.exists():
        logger.info("Removing incomplete previous download: %s", temporary_dir)
        shutil.rmtree(temporary_dir)

    if (
        target_path.is_file()
        and len(existing_models) == 1
        and _read_model_state() == requested_model
    ):
        logger.info("Using already downloaded model %s (%s)", repo_id, target_path.name)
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
            "Hugging Face model check failed; keeping any existing model in %s",
            MODEL_DIR,
        )
        raise

    size = getattr(availability, "file_size", None)
    logger.info(
        "Hugging Face model is available: repo=%s file=%s size_bytes=%s",
        repo_id,
        model_filename,
        size if size is not None else "unknown",
    )

    # Only remove the current model after the remote file check has succeeded.
    for existing_path in existing_models:
        logger.info("Deleting existing model: %s", existing_path)
        try:
            existing_path.unlink()
        except Exception:
            logger.exception("Could not delete existing model: %s", existing_path)
            raise
        logger.info("Deleted existing model: %s", existing_path)

    _delete_model_state()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
        target_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded_path.replace(target_path)
        shutil.rmtree(temporary_dir, ignore_errors=True)
    except Exception:
        logger.exception(
            "Model download failed: repo=%s file=%s; no model is installed",
            repo_id,
            model_filename,
        )
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir, ignore_errors=True)
        _delete_model_state()
        raise

    try:
        MODEL_STATE_PATH.write_text(
            json.dumps(requested_model, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        logger.exception(
            "Model downloaded but could not save its metadata: %s",
            MODEL_STATE_PATH,
        )

    logger.info(
        "Model download completed: repo=%s file=%s size_bytes=%s path=%s",
        repo_id,
        model_filename,
        target_path.stat().st_size,
        target_path,
    )
    return str(target_path)


def _read_model_state() -> dict[str, Any] | None:
    """Read and return cached active model metadata, or ``None`` if unavailable."""
    if not MODEL_STATE_PATH.is_file():
        return None
    try:
        data = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read model state file: %s", MODEL_STATE_PATH)
        return None
    return data if isinstance(data, dict) else None


def _delete_model_state() -> None:
    """Remove the cached model metadata file if it exists."""
    if MODEL_STATE_PATH.is_file():
        logger.info("Deleting previous model metadata: %s", MODEL_STATE_PATH)
        MODEL_STATE_PATH.unlink()


def _validate_repo_id(repo_id: str) -> None:
    """Validate that a Hugging Face repository ID has ``organization/model`` format.

    Args:
        repo_id: Repository identifier to validate.
    """
    parts = repo_id.split("/")
    if len(parts) != 2 or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("repo_id must have the form 'organization/model'.")


def _validate_model_filename(model_filename: str) -> None:
    """Validate that a model filename is a safe relative ``.gguf`` path.

    Args:
        model_filename: Relative GGUF filename to validate.
    """
    path = Path(model_filename)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".gguf":
        raise ValueError("model_filename must be a relative path to a .gguf file.")
