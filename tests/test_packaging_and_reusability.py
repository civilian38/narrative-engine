import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import narrative_engine
from narrative_engine import (
    ConfigurationError,
    DialogueType,
    EN_PROMPT_PACK,
    KO_PROMPT_PACK,
    NarrativeEngine,
    NarrativeEngineError,
    PromptPack,
    ResourceNotFoundError,
    StreamQueueItemType,
)
from narrative_engine import config as engine_config
from narrative_engine import model_download
from narrative_engine.domain.database import Database
from narrative_engine.domain.schemas import SessionTurnRetrieve, StoryCreationResponse
from tests._fake_llm import patch_llama_server


def test_top_level_public_api_and_type_marker():
    assert narrative_engine.NarrativeEngine is NarrativeEngine
    assert narrative_engine.StreamQueueItemType is StreamQueueItemType
    assert narrative_engine.DialogueType is DialogueType
    assert narrative_engine.PromptPack is PromptPack
    assert narrative_engine.EN_PROMPT_PACK is EN_PROMPT_PACK
    assert narrative_engine.KO_PROMPT_PACK is KO_PROMPT_PACK
    assert issubclass(ResourceNotFoundError, NarrativeEngineError)
    assert issubclass(ConfigurationError, NarrativeEngineError)
    assert SessionTurnRetrieve is not None
    assert StoryCreationResponse is not None

    package_dir = Path(narrative_engine.__file__).resolve().parent
    assert (package_dir / "py.typed").is_file()
    assert (package_dir / "alembic.ini").is_file()
    assert (package_dir / "domain" / "schemas" / "__init__.py").is_file()


def test_default_cache_dirs_are_outside_package_and_honor_env(tmp_path, monkeypatch):
    package_root = Path(narrative_engine.__file__).resolve().parent
    assert package_root not in engine_config.MODEL_DIR.parents
    assert package_root.parent != engine_config.MODEL_DIR.parent
    assert engine_config.MODEL_DIR == engine_config.DEFAULT_CACHE_DIR / "models"
    assert engine_config.DEFAULT_BIN_DIR == engine_config.DEFAULT_CACHE_DIR / "bin"

    cache_root = tmp_path / "custom_cache"
    monkeypatch.setenv("NARRATIVE_ENGINE_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("NARRATIVE_ENGINE_MODEL_DIR", raising=False)
    monkeypatch.delenv("NARRATIVE_ENGINE_BIN_DIR", raising=False)

    assert engine_config.get_default_cache_dir() == cache_root
    assert engine_config.get_default_model_dir() == cache_root / "models"
    assert engine_config.get_default_bin_dir() == cache_root / "bin"

    custom_models = tmp_path / "only_models"
    custom_bins = tmp_path / "only_bins"
    monkeypatch.setenv("NARRATIVE_ENGINE_MODEL_DIR", str(custom_models))
    monkeypatch.setenv("NARRATIVE_ENGINE_BIN_DIR", str(custom_bins))
    assert engine_config.get_default_model_dir() == custom_models
    assert engine_config.get_default_bin_dir() == custom_bins


def test_resolve_model_path_caches_multiple_models_without_overwriting(tmp_path, monkeypatch):
    downloads: list[tuple[str, str, str, bool]] = []

    def fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        revision: str,
        dry_run: bool = False,
        local_dir: Path | None = None,
    ):
        downloads.append((repo_id, filename, revision, dry_run))
        if dry_run:
            return SimpleNamespace(file_size=12)
        assert local_dir is not None
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"{repo_id}:{filename}".encode("utf-8"))
        return str(out)

    monkeypatch.setattr(model_download, "hf_hub_download", fake_hf_hub_download)

    model_a = Path(
        model_download.resolve_model_path(
            repo_id="org-a/model-one",
            model_filename="one.gguf",
            model_dir=tmp_path,
        )
    )
    model_b = Path(
        model_download.resolve_model_path(
            repo_id="org-b/model-two",
            model_filename="two.gguf",
            model_dir=tmp_path,
        )
    )

    assert model_a.is_file()
    assert model_b.is_file()
    assert model_a != model_b

    # Re-resolving model_a hits cache with no extra network calls.
    before_count = len(downloads)
    cached_a = Path(
        model_download.resolve_model_path(
            repo_id="org-a/model-one",
            model_filename="one.gguf",
            model_dir=tmp_path,
        )
    )
    assert cached_a == model_a
    assert len(downloads) == before_count

    # Opt-in pruning removes other cached models.
    model_download.resolve_model_path(
        repo_id="org-a/model-one",
        model_filename="one.gguf",
        model_dir=tmp_path,
        prune_other_models=True,
    )
    assert model_a.is_file()
    assert not model_b.exists()


def test_engine_defers_model_resolution_until_initialize(tmp_path, monkeypatch):
    calls: list[dict] = []

    def fake_resolve(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "resolved.gguf")

    patch_llama_server(monkeypatch)
    monkeypatch.setattr("narrative_engine.engine.resolve_model_path", fake_resolve)

    async def run():
        async with NarrativeEngine(
            db_path=tmp_path / "nested" / "app.db",
            repo_id="test/model",
            model_filename="demo.gguf",
            model_dir=tmp_path / "models",
            n_gpu_layers=0,
        ) as engine:
            assert calls == []
            assert engine.local_model_service.model_path is None
            assert engine.local_model_service._n_gpu_layers == 0

            await engine.initialize()
            assert len(calls) == 1
            assert calls[0]["repo_id"] == "test/model"
            assert calls[0]["model_filename"] == "demo.gguf"
            assert calls[0]["model_dir"] == tmp_path / "models"
            assert engine.local_model_service.model_path == str(tmp_path / "resolved.gguf")

    asyncio.run(run())
    assert (tmp_path / "nested" / "app.db").is_file()


def test_engine_accepts_direct_model_path_and_validates_source(tmp_path, monkeypatch):
    def fail_resolve(**kwargs):
        raise AssertionError("resolve_model_path must not be called when model_path is given")

    patch_llama_server(monkeypatch)
    monkeypatch.setattr("narrative_engine.engine.resolve_model_path", fail_resolve)

    with pytest.raises(ConfigurationError, match="Either repo_id or model_path"):
        NarrativeEngine(db_path=tmp_path / "missing.db")

    with pytest.raises(ConfigurationError, match="not both"):
        NarrativeEngine(
            db_path=tmp_path / "both.db",
            repo_id="test/model",
            model_path=tmp_path / "local.gguf",
        )

    local_gguf = tmp_path / "local.gguf"
    local_gguf.write_bytes(b"fake")

    async def run():
        async with NarrativeEngine(
            db_path=tmp_path / "direct.db",
            model_path=local_gguf,
        ) as engine:
            assert engine.local_model_service.model_path == str(local_gguf)
            await engine.initialize()

    asyncio.run(run())


def test_database_migrate_preserves_host_root_logging_configuration(tmp_path):
    root_logger = logging.getLogger()
    original_level = root_logger.level
    original_handlers = list(root_logger.handlers)

    custom_handler = logging.NullHandler()
    root_logger.handlers = [custom_handler]
    root_logger.setLevel(logging.DEBUG)

    try:
        db = Database(tmp_path / "host_logging.db")
        try:
            db.migrate()
        finally:
            db.close()

        assert root_logger.level == logging.DEBUG
        assert root_logger.handlers == [custom_handler]
    finally:
        root_logger.handlers = original_handlers
        root_logger.setLevel(original_level)
