import asyncio

import pytest

from narrative_engine.engine import NarrativeEngine
from tests._fake_llm import patch_llama_server


"""
uv run python -m pytest tests/ -v
"""


@pytest.fixture
def engine(tmp_path, monkeypatch):
    # Database and CRUD tests do not need to launch llama-server.
    patch_llama_server(monkeypatch)
    monkeypatch.setattr(
        "narrative_engine.engine.resolve_model_path",
        lambda **kwargs: str(tmp_path / "test-model.gguf"),
    )
    db_path = tmp_path / "test_narrative.db"

    narrative_engine = NarrativeEngine(
        db_path=str(db_path),
        repo_id="test/model",
    )

    try:
        asyncio.run(narrative_engine.initialize())
        yield narrative_engine
    finally:
        asyncio.run(narrative_engine.close())

