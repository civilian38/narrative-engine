"""High-level public interface (:class:`NarrativeEngine`) for narrative templates, sessions, and local LLM story generation."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from pydantic import BaseModel
from typing import Any, AsyncIterator, Self

from narrative_engine.domain.models import SessionDialogue, DialogueType
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterRetrieve,
    SessionCharacterList,
)
from narrative_engine.domain.schemas.session_character_background import (
    SessionCharacterBackgroundList,
    SessionCharacterBackgroundRetrieve,
    SessionCharacterBackgroundTransitionList,
    SessionCharacterBackgroundTransitionRetrieve,
)
from narrative_engine.domain.schemas.session_character_opinion import SessionCharacterOpinionRetrieve, \
    SessionCharacterOpinionList
from narrative_engine.domain.schemas.session_character_memory import (
    SessionCharacterMemoryRetrieve,
    SessionCharacterMemoryList,
)
from narrative_engine.domain.schemas.session_dialogue import SessionDialogueRetrieve, SessionDialogueList
from narrative_engine.domain.schemas.session_turn import SessionTurnRetrieve, SessionTurnList
from narrative_engine.services.local_model_service import (
    LocalModelService,
    StreamQueueItem,
)
from narrative_engine.services.session_character_opinion_service import SessionCharacterOpinionService
from narrative_engine.services.session_character_memory_service import SessionCharacterMemoryService
from narrative_engine.services.session_character_service import SessionCharacterService
from narrative_engine.services.session_character_background_service import (
    SessionCharacterBackgroundService,
)
from narrative_engine.domain.database import Database
from narrative_engine.domain.schemas.template_narrative import (
    TemplateNarrativeRetrieve,
    TemplateNarrativeList,
)
from narrative_engine.domain.schemas.template_narrative_background import (
    TemplateNarrativeBackgroundGraphResult,
    TemplateNarrativeBackgroundGraphSpec,
    TemplateNarrativeBackgroundList,
    TemplateNarrativeBackgroundNodeSpec,
    TemplateNarrativeBackgroundRetrieve,
    TemplateNarrativeBackgroundTransitionList,
    TemplateNarrativeBackgroundTransitionRetrieve,
    TemplateNarrativeBackgroundTransitionSpec,
)
from narrative_engine.domain.schemas.template_character import (
    TemplateCharacterRetrieve,
    TemplateCharacterList,
)
from narrative_engine.domain.schemas.template_character_background import (
    TemplateCharacterBackgroundGraphResult,
    TemplateCharacterBackgroundGraphSpec,
    TemplateCharacterBackgroundList,
    TemplateCharacterBackgroundNodeSpec,
    TemplateCharacterBackgroundRetrieve,
    TemplateCharacterBackgroundTransitionList,
    TemplateCharacterBackgroundTransitionRetrieve,
    TemplateCharacterBackgroundTransitionSpec,
)
from narrative_engine.domain.schemas.session_narrative import (
    SessionNarrativeRetrieve,
    SessionNarrativeList,
)
from narrative_engine.domain.schemas.session_narrative_background import (
    SessionNarrativeBackgroundList,
    SessionNarrativeBackgroundRetrieve,
    SessionNarrativeBackgroundTransitionList,
    SessionNarrativeBackgroundTransitionRetrieve,
)
from narrative_engine.services.template_narrative_service import (
    TemplateNarrativeService,
)
from narrative_engine.services.template_narrative_background_service import (
    TemplateNarrativeBackgroundService,
)
from narrative_engine.services.template_character_service import (
    TemplateCharacterService,
)
from narrative_engine.services.template_character_background_service import (
    TemplateCharacterBackgroundService,
)
from narrative_engine.services.session_narrative_service import (
    SessionNarrativeService,
)
from narrative_engine.services.session_narrative_background_service import (
    SessionNarrativeBackgroundService,
)
from narrative_engine.services.session_dialogue_service import (
    SessionDialogueService
)
from narrative_engine.services.session_turn_service import (
    SessionTurnService
)
from narrative_engine.config import DEFAULT_LANGUAGE, MAX_TOKENS, N_CTX, MAX_CONCURRENCY
from narrative_engine.exceptions import ConfigurationError
from narrative_engine.model_download import (
    resolve_model_path,
    validate_model_filename,
    validate_repo_id,
)
from narrative_engine.prompts import PromptPack, resolve_prompt_pack


class NarrativeEngine:
    """Public facade unifying template authoring, session state CRUD, and local GGUF story generation.

    Await :meth:`initialize` before database or LLM calls, and use ``async with``
    or :meth:`close` to drain pending tasks and release resources.
    """

    def __init__(
        self,
        db_path: str | Path = "narrative.db",
        *,
        repo_id: str | None = None,
        model_filename: str | None = None,
        model_revision: str = "main",
        model_path: str | Path | None = None,
        model_dir: str | Path | None = None,
        prune_other_models: bool = False,
        bin_dir: str | Path | None = None,
        llama_server_path: str | Path | None = None,
        n_gpu_layers: int = -1,
        n_ctx: int | None = None,
        max_concurrency: int | None = None,
        max_tokens: int | None = None,
        apply_kv_q8_quantization: bool = True,
        verbose: bool = False,
        language: str = DEFAULT_LANGUAGE,
        prompt_pack: PromptPack | None = None,
    ) -> None:
        """Initialize services and validate configuration without performing network I/O.

        Does not download models, run migrations, or start ``llama-server`` / the
        background worker; call :meth:`initialize`.

        Args:
            db_path: Path to the SQLite database file, or ``":memory:"``.
            repo_id: Hugging Face repository ID in ``"organization/model"`` format.
                Required unless ``model_path`` is provided.
            model_filename: Relative ``.gguf`` path inside ``repo_id``; may be omitted
                only if the repository contains a single ``.gguf`` file.
            model_revision: Hugging Face branch, tag, or commit hash.
            model_path: Direct path to an already-available local ``.gguf`` file.
                Mutually exclusive with ``repo_id``.
            model_dir: Optional directory for caching downloaded GGUF models.
                Defaults to ``~/.narrative_engine/models`` (or ``NARRATIVE_ENGINE_MODEL_DIR``).
            prune_other_models: If ``True``, delete other cached ``.gguf`` files in
                ``model_dir`` when resolving a new model from Hugging Face.
            bin_dir: Optional directory for caching the ``llama-server`` binary.
                Defaults to ``~/.narrative_engine/bin`` (or ``NARRATIVE_ENGINE_BIN_DIR``).
            llama_server_path: Optional explicit path to an existing ``llama-server``
                executable, bypassing automatic binary download.
            n_gpu_layers: Number of model layers offloaded to GPU (``-1`` for all,
                ``0`` for CPU-only).
            n_ctx: Per-slot context window size in tokens (defaults to ``N_CTX``).
            max_concurrency: Positive integer capping concurrent character-update and
                compaction requests as well as parallel ``llama-server`` slots
                (defaults to ``MAX_CONCURRENCY``; total unified KV-cache is
                ``n_ctx * max_concurrency`` via ``--kv-unified``, and unused capacity
                during single-slot story creation funds an automatic thinking budget).
            max_tokens: Maximum output tokens generated per LLM response (defaults to
                ``MAX_TOKENS``; also caps the additional thinking token budget allocated
                to story creation when spare context is available).
            apply_kv_q8_quantization: Whether to enable flash attention and ``q8_0``
                KV-cache quantization in ``llama-server``.
            verbose: Whether to forward ``llama-server`` stderr lines to the logger.
            language: Built-in prompt language code (default ``"en"``).
            prompt_pack: Optional custom :class:`PromptPack` overriding ``language``.

        Raises:
            ConfigurationError: If ``language`` is unsupported, ``prompt_pack`` is invalid,
                or model source arguments (``repo_id`` vs ``model_path``) are missing/ambiguous.
            ValueError: If ``repo_id``/``model_filename`` is invalid or ``max_concurrency``
                is not a positive integer.
        """
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.language = self.prompt_pack.language

        if repo_id is None and model_path is None:
            raise ConfigurationError(
                "Either repo_id or model_path must be provided."
            )
        if repo_id is not None and model_path is not None:
            raise ConfigurationError(
                "Specify either repo_id or model_path, not both."
            )
        if repo_id is not None:
            validate_repo_id(repo_id)
            if model_filename is not None:
                validate_model_filename(model_filename)

        self._repo_id = repo_id
        self._model_filename = model_filename
        self._model_revision = model_revision
        self._model_dir = Path(model_dir).expanduser() if model_dir is not None else None
        self._prune_other_models = prune_other_models

        self.database = Database(db_path)
        self.template_narrative_service = TemplateNarrativeService(self.database)
        self.template_narrative_background_service = TemplateNarrativeBackgroundService(self.database)
        self.template_character_service = TemplateCharacterService(self.database)
        self.template_character_background_service = TemplateCharacterBackgroundService(self.database)
        self.session_narrative_service = SessionNarrativeService(self.database)
        self.session_narrative_background_service = SessionNarrativeBackgroundService(self.database)
        self.session_character_service = SessionCharacterService(self.database)
        self.session_character_background_service = SessionCharacterBackgroundService(self.database)
        self.session_character_opinion_service = SessionCharacterOpinionService(self.database)
        self.session_character_memory_service = SessionCharacterMemoryService(self.database)
        self.session_turn_service = SessionTurnService(self.database)
        self.session_dialogue_service = SessionDialogueService(self.database)
        self.local_model_service = LocalModelService(
            self.database,
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=N_CTX if n_ctx is None else n_ctx,
            apply_kv_q8_quantization=apply_kv_q8_quantization,
            max_tokens=MAX_TOKENS if max_tokens is None else max_tokens,
            max_concurrency=MAX_CONCURRENCY if max_concurrency is None else max_concurrency,
            verbose=verbose,
            prompt_pack=self.prompt_pack,
            bin_dir=bin_dir,
            llama_server_path=llama_server_path,
        )

    async def initialize(self) -> None:
        """Apply pending Alembic migrations, resolve the GGUF model if needed, and start llama-server."""
        self.database.migrate()
        if self.local_model_service.model_path is None:
            assert self._repo_id is not None
            resolve_kwargs: dict[str, Any] = {
                "repo_id": self._repo_id,
                "model_filename": self._model_filename,
                "revision": self._model_revision,
            }
            if self._model_dir is not None:
                resolve_kwargs["model_dir"] = self._model_dir
            if self._prune_other_models:
                resolve_kwargs["prune_other_models"] = True
            resolved_path = await asyncio.to_thread(resolve_model_path, **resolve_kwargs)
            self.local_model_service.model_path = resolved_path
        await self.local_model_service.start()

    async def close(self) -> None:
        """Drain pending LLM tasks, stop the worker and llama-server, and close the database."""
        if self.local_model_service.is_worker_running():
            await self.local_model_service.join_task_queue()
        await self.local_model_service.stop()
        self.database.close()

    async def __aenter__(self) -> Self:
        """Enter the async context and return this engine instance.

        Returns:
            This :class:`NarrativeEngine` instance.
        """
        return self

    async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
    ) -> None:
        """Exit the async context and close the worker and database.

        Args:
            exc_type: Exception type raised within the context block, if any.
            exc_value: Exception instance raised within the context block, if any.
            traceback: Traceback for the raised exception, if any.
        """
        await self.close()

    # Narrative templates

    def create_template_narrative(
        self,
        name: str,
        initial_situation: str,
        template_description: str | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Create a reusable narrative template without initial backgrounds.

        Attach backgrounds and transitions via :meth:`create_template_narrative_background_graph`
        or :meth:`create_template_narrative_background` (setting ``initial_background_id``) before
        creating sessions from this template. For single-background templates, see
        :meth:`create_template_narrative_with_background`.

        Args:
            name: Template display name (1-100 chars).
            initial_situation: Starting world situation (<=1000 chars).
            template_description: Optional authoring notes for the template.

        Returns:
            The created :class:`TemplateNarrativeRetrieve` record.

        Raises:
            pydantic.ValidationError: If any field fails validation.
        """
        return self.template_narrative_service.create(
            name=name,
            initial_situation=initial_situation,
            template_description=template_description,
        )

    def create_template_narrative_with_background(
        self,
        name: str,
        initial_background: str,
        initial_situation: str,
        template_description: str | None = None,
        initial_background_name: str = "default",
        available_backdrops: list[str] | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Atomically create a narrative template together with its initial background state.

        Args:
            name: Template display name (1-100 chars).
            initial_background: Initial world background description (1-1000 chars).
            initial_situation: Starting world situation (<=1000 chars).
            template_description: Optional authoring notes for the template.
            initial_background_name: Unique name for the initial background state (1-100 chars;
                defaults to ``"default"``).
            available_backdrops: Optional list of allowed scene backdrop markers for the initial
                background (each <=30 chars).

        Returns:
            The created :class:`TemplateNarrativeRetrieve` with ``initial_background`` populated.

        Raises:
            pydantic.ValidationError: If any field fails validation.
        """
        return self.template_narrative_service.create_with_background(
            name=name,
            initial_background=initial_background,
            initial_situation=initial_situation,
            template_description=template_description,
            initial_background_name=initial_background_name,
            available_backdrops=available_backdrops,
        )

    def get_template_narrative(
        self,
        resource_id: int,
    ) -> TemplateNarrativeRetrieve:
        """Return a narrative template with its backgrounds, template characters, and derived sessions.

        Args:
            resource_id: Primary key of the ``TemplateNarrative``.

        Returns:
            The matching :class:`TemplateNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_narrative_service.get(resource_id)

    def list_template_narratives(
        self,
        search_term: str | None = None,
    ) -> list[TemplateNarrativeList]:
        """List narrative templates ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.

        Returns:
            Ordered list of matching :class:`TemplateNarrativeList` summaries.
        """
        return self.template_narrative_service.list(search_term)

    def update_template_narrative(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeRetrieve:
        """Partially update a narrative template.

        Args:
            resource_id: Primary key of the ``TemplateNarrative`` to update.
            **kwargs: Updatable fields: ``name`` (1-100 chars), ``initial_situation`` (<=1000 chars),
                ``template_description`` (nullable),
                ``initial_background_id`` (positive int belonging to this template).

        Returns:
            The updated :class:`TemplateNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If the template or ``initial_background_id`` does not exist.
            InvalidOperationError: If ``initial_background_id`` belongs to another template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_narrative_service.update(
            resource_id, **kwargs
        )

    def delete_template_narrative(
        self,
        resource_id: int,
    ) -> None:
        """Delete a narrative template, cascading to template backgrounds, transitions, and characters while preserving sessions (``template_narrative_id = None``).

        Args:
            resource_id: Primary key of the ``TemplateNarrative`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.template_narrative_service.delete(resource_id)

    # Template narrative backgrounds & transitions

    def create_template_narrative_background_graph(
        self,
        template_narrative_id: int,
        graph: TemplateNarrativeBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateNarrativeBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateNarrativeBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
    ) -> TemplateNarrativeBackgroundGraphResult:
        """Atomically create multiple background states and directed transitions for a template.

        Pass either a :class:`TemplateNarrativeBackgroundGraphSpec` (e.g. built via
        ``TemplateNarrativeBackgroundGraphSpec.builder()``) or ``backgrounds`` / ``transitions`` /
        ``initial_name`` keyword arguments.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            graph: Pre-built :class:`TemplateNarrativeBackgroundGraphSpec`.
            backgrounds: Sequence of :class:`TemplateNarrativeBackgroundNodeSpec` or matching dicts.
            transitions: Optional sequence of :class:`TemplateNarrativeBackgroundTransitionSpec` or matching dicts.
            initial_name: Optional node name to set as ``TemplateNarrative.initial_background_id``.

        Returns:
            :class:`TemplateNarrativeBackgroundGraphResult` containing created backgrounds,
            transitions, and a ``background_ids_by_name`` lookup map.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If arguments are missing, ambiguous, or duplicate an existing name.
            pydantic.ValidationError: If any node, name, condition, or transition fails validation.
        """
        return self.template_narrative_background_service.create_graph(
            template_narrative_id=template_narrative_id,
            graph=graph,
            backgrounds=backgrounds,
            transitions=transitions,
            initial_name=initial_name,
        )

    def create_template_narrative_background(
        self,
        template_narrative_id: int,
        name: str,
        background: str,
        *,
        available_backdrops: list[str] | None = None,
        set_as_initial: bool = False,
    ) -> TemplateNarrativeBackgroundRetrieve:
        """Create a single background state under a narrative template.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            name: Unique background state name within this template (1-100 chars).
            background: World background description (1-1000 chars).
            available_backdrops: Optional list of allowed scene backdrop markers (each <=30 chars).
            set_as_initial: When ``True``, assigns this background as the template's
                ``initial_background_id``.

        Returns:
            The created :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If ``name`` already exists in this template.
            pydantic.ValidationError: If any field fails validation.
        """
        return self.template_narrative_background_service.create(
            template_narrative_id=template_narrative_id,
            name=name,
            background=background,
            available_backdrops=available_backdrops,
            set_as_initial=set_as_initial,
        )

    def get_template_narrative_background(
        self,
        resource_id: int,
    ) -> TemplateNarrativeBackgroundRetrieve:
        """Return a template narrative background with its outgoing and incoming transitions.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground``.

        Returns:
            The matching :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_narrative_background_service.get(resource_id)

    def list_template_narrative_backgrounds(
        self,
        template_narrative_id: int | None = None,
        search_term: str | None = None,
    ) -> list[TemplateNarrativeBackgroundList]:
        """List template narrative backgrounds ordered by ID.

        Args:
            template_narrative_id: Optional parent ``TemplateNarrative`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`TemplateNarrativeBackgroundList` summaries.
        """
        return self.template_narrative_background_service.list(
            template_narrative_id=template_narrative_id,
            search_term=search_term,
        )

    def update_template_narrative_background(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeBackgroundRetrieve:
        """Partially update a template narrative background without mutating existing session snapshots.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground`` to update.
            **kwargs: Updatable fields: ``name`` (1-100 chars, unique per template),
                ``background`` (1-1000 chars), ``available_backdrops`` (list of markers,
                each 1-30 chars); none nullable.

        Returns:
            The updated :class:`TemplateNarrativeBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If the new ``name`` conflicts with another background
                in the same template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_narrative_background_service.update(resource_id, **kwargs)

    def delete_template_narrative_background(
        self,
        resource_id: int,
    ) -> None:
        """Delete a template narrative background and cascade its transitions.

        Blocked if currently referenced as ``TemplateNarrative.initial_background_id``.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackground`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If referenced as ``TemplateNarrative.initial_background_id``.
        """
        self.template_narrative_background_service.delete(resource_id)

    def create_template_narrative_background_transition(
        self,
        template_narrative_id: int,
        from_background_id: int,
        to_background_id: int,
        condition: str,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Create a directed transition between two backgrounds within the same template.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            from_background_id: Source ``TemplateNarrativeBackground`` ID.
            to_background_id: Destination ``TemplateNarrativeBackground`` ID (must differ from
                ``from_background_id``).
            condition: Transition trigger condition description (1-500 chars).

        Returns:
            The created :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the template or either background does not exist.
            InvalidOperationError: If either background belongs to another template or the
                directed pair already exists.
            pydantic.ValidationError: If IDs are non-positive, identical, or ``condition`` is invalid.
        """
        return self.template_narrative_background_service.create_transition(
            template_narrative_id=template_narrative_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
            condition=condition,
        )

    def get_template_narrative_background_transition(
        self,
        resource_id: int,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Return a template narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition``.

        Returns:
            The matching :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_narrative_background_service.get_transition(resource_id)

    def list_template_narrative_background_transitions(
        self,
        template_narrative_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[TemplateNarrativeBackgroundTransitionList]:
        """List background transitions for a template narrative ordered by ID.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`TemplateNarrativeBackgroundTransitionList` records.

        Raises:
            ResourceNotFoundError: If the template or either filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another template.
        """
        return self.template_narrative_background_service.list_transitions(
            template_narrative_id=template_narrative_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
        )

    def update_template_narrative_background_transition(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeBackgroundTransitionRetrieve:
        """Partially update a template narrative background transition condition.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition`` to update.
            **kwargs: Updatable field: ``condition`` (1-500 chars, non-null).

        Returns:
            The updated :class:`TemplateNarrativeBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_narrative_background_service.update_transition(
            resource_id,
            **kwargs,
        )

    def delete_template_narrative_background_transition(
        self,
        resource_id: int,
    ) -> None:
        """Delete a template narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateNarrativeBackgroundTransition`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.template_narrative_background_service.delete_transition(resource_id)

    # Character templates

    def create_template_character(
        self,
        template_narrative_id: int,
        name: str,
        initial_status: str,
    ) -> TemplateCharacterRetrieve:
        """Create a character template without initial backgrounds.

        Attach backgrounds and transitions via :meth:`create_template_character_background_graph`
        or :meth:`create_template_character_background` (setting ``initial_background_id``) before
        creating sessions from the parent template. For single-background characters, see
        :meth:`create_template_character_with_background`.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            name: Character name (1-100 chars).
            initial_status: Starting character state (<=500 chars).

        Returns:
            The created :class:`TemplateCharacterRetrieve` record.

        Raises:
            pydantic.ValidationError: If any field fails validation.
            sqlalchemy.exc.IntegrityError: If ``template_narrative_id`` does not exist.
        """
        return self.template_character_service.create(
            template_narrative_id=template_narrative_id,
            name=name,
            initial_status=initial_status,
        )

    def create_template_character_with_background(
        self,
        template_narrative_id: int,
        name: str,
        initial_background: str,
        initial_status: str,
        initial_background_name: str = "default",
        available_emotions: list[str] | None = None,
    ) -> TemplateCharacterRetrieve:
        """Atomically create a character template together with its initial background state.

        Args:
            template_narrative_id: Parent ``TemplateNarrative`` ID.
            name: Character name (1-100 chars).
            initial_background: Initial character background description (1-1000 chars).
            initial_status: Starting character state (<=500 chars).
            initial_background_name: Unique name for the initial character background state
                (1-100 chars; defaults to ``"default"``).
            available_emotions: Optional list of allowed character emotion/expression markers
                for the initial background (each <=30 chars).

        Returns:
            The created :class:`TemplateCharacterRetrieve` with ``initial_background`` populated.

        Raises:
            pydantic.ValidationError: If any field fails validation.
            sqlalchemy.exc.IntegrityError: If ``template_narrative_id`` does not exist.
        """
        return self.template_character_service.create_with_background(
            template_narrative_id=template_narrative_id,
            name=name,
            initial_background=initial_background,
            initial_status=initial_status,
            initial_background_name=initial_background_name,
            available_emotions=available_emotions,
        )

    def get_template_character(
        self,
        resource_id: int,
    ) -> TemplateCharacterRetrieve:
        """Return a character template by ID with its backgrounds.

        Args:
            resource_id: Primary key of the ``TemplateCharacter``.

        Returns:
            The matching :class:`TemplateCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_character_service.get(resource_id)

    def list_template_characters(
        self,
        search_term: str | None = None,
    ) -> list[TemplateCharacterList]:
        """List character templates ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.

        Returns:
            Ordered list of matching :class:`TemplateCharacterList` summaries.
        """
        return self.template_character_service.list(search_term)

    def update_template_character(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterRetrieve:
        """Partially update a character template.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to update.
            **kwargs: Updatable fields: ``name`` (1-100 chars), ``initial_status`` (<=500 chars),
                ``initial_background_id`` (positive int belonging to this character template); none nullable.

        Returns:
            The updated :class:`TemplateCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character template or ``initial_background_id`` does not exist.
            InvalidOperationError: If ``initial_background_id`` belongs to another character template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_character_service.update(
            resource_id, **kwargs
        )

    def delete_template_character(
        self,
        resource_id: int,
    ) -> None:
        """Delete a character template and its template backgrounds without affecting cloned session characters.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.template_character_service.delete(resource_id)

    # Template character backgrounds & transitions

    def create_template_character_background_graph(
        self,
        template_character_id: int,
        graph: TemplateCharacterBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateCharacterBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateCharacterBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
    ) -> TemplateCharacterBackgroundGraphResult:
        """Atomically create multiple background states and directed transitions for a character template.

        Pass either a :class:`TemplateCharacterBackgroundGraphSpec` (e.g. built via
        ``TemplateCharacterBackgroundGraphSpec.builder()``) or ``backgrounds`` / ``transitions`` /
        ``initial_name`` keyword arguments.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            graph: Pre-built :class:`TemplateCharacterBackgroundGraphSpec`.
            backgrounds: Sequence of :class:`TemplateCharacterBackgroundNodeSpec` or matching dicts.
            transitions: Optional sequence of :class:`TemplateCharacterBackgroundTransitionSpec` or matching dicts.
            initial_name: Optional node name to set as ``TemplateCharacter.initial_background_id``.

        Returns:
            :class:`TemplateCharacterBackgroundGraphResult` containing created backgrounds,
            transitions, and a ``background_ids_by_name`` lookup map.

        Raises:
            ResourceNotFoundError: If ``template_character_id`` does not exist.
            InvalidOperationError: If arguments are missing, ambiguous, or duplicate an existing name.
            pydantic.ValidationError: If any node, name, condition, or transition fails validation.
        """
        return self.template_character_background_service.create_graph(
            template_character_id=template_character_id,
            graph=graph,
            backgrounds=backgrounds,
            transitions=transitions,
            initial_name=initial_name,
        )

    def create_template_character_background(
        self,
        template_character_id: int,
        name: str,
        background: str,
        *,
        available_emotions: list[str] | None = None,
        set_as_initial: bool = False,
    ) -> TemplateCharacterBackgroundRetrieve:
        """Create a single background state under a character template.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            name: Unique background state name within this character template (1-100 chars).
            background: Character background description (1-1000 chars).
            available_emotions: Optional list of allowed emotion/expression markers (each <=30 chars).
            set_as_initial: When ``True``, assigns this background as the character template's
                ``initial_background_id``.

        Returns:
            The created :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``template_character_id`` does not exist.
            InvalidOperationError: If ``name`` already exists on this character template.
            pydantic.ValidationError: If any field fails validation.
        """
        return self.template_character_background_service.create(
            template_character_id=template_character_id,
            name=name,
            background=background,
            available_emotions=available_emotions,
            set_as_initial=set_as_initial,
        )

    def get_template_character_background(
        self,
        resource_id: int,
    ) -> TemplateCharacterBackgroundRetrieve:
        """Return a template character background with its outgoing and incoming transitions.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground``.

        Returns:
            The matching :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_character_background_service.get(resource_id)

    def list_template_character_backgrounds(
        self,
        template_character_id: int | None = None,
        search_term: str | None = None,
    ) -> list[TemplateCharacterBackgroundList]:
        """List template character backgrounds ordered by ID.

        Args:
            template_character_id: Optional parent ``TemplateCharacter`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`TemplateCharacterBackgroundList` summaries.
        """
        return self.template_character_background_service.list(
            template_character_id=template_character_id,
            search_term=search_term,
        )

    def update_template_character_background(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterBackgroundRetrieve:
        """Partially update a template character background without mutating existing session snapshots.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground`` to update.
            **kwargs: Updatable fields: ``name`` (1-100 chars, unique per character template),
                ``background`` (1-1000 chars), ``available_emotions`` (list of markers,
                each 1-30 chars); none nullable.

        Returns:
            The updated :class:`TemplateCharacterBackgroundRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If the new ``name`` conflicts with another background
                on the same character template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_character_background_service.update(resource_id, **kwargs)

    def delete_template_character_background(
        self,
        resource_id: int,
    ) -> None:
        """Delete a template character background and cascade its transitions.

        Blocked if currently referenced as ``TemplateCharacter.initial_background_id``.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackground`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If referenced as ``TemplateCharacter.initial_background_id``.
        """
        self.template_character_background_service.delete(resource_id)

    def create_template_character_background_transition(
        self,
        template_character_id: int,
        from_background_id: int,
        to_background_id: int,
        condition: str,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Create a directed transition between two backgrounds within the same character template.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            from_background_id: Source ``TemplateCharacterBackground`` ID.
            to_background_id: Destination ``TemplateCharacterBackground`` ID (must differ from
                ``from_background_id``).
            condition: Transition trigger condition description (1-500 chars).

        Returns:
            The created :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character template or either background does not exist.
            InvalidOperationError: If either background belongs to another character template
                or the directed pair already exists.
            pydantic.ValidationError: If IDs are non-positive, identical, or ``condition`` is invalid.
        """
        return self.template_character_background_service.create_transition(
            template_character_id=template_character_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
            condition=condition,
        )

    def get_template_character_background_transition(
        self,
        resource_id: int,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Return a template character background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition``.

        Returns:
            The matching :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.template_character_background_service.get_transition(resource_id)

    def list_template_character_background_transitions(
        self,
        template_character_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[TemplateCharacterBackgroundTransitionList]:
        """List background transitions for a character template ordered by ID.

        Args:
            template_character_id: Parent ``TemplateCharacter`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`TemplateCharacterBackgroundTransitionList` records.

        Raises:
            ResourceNotFoundError: If the character template or either filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another character template.
        """
        return self.template_character_background_service.list_transitions(
            template_character_id=template_character_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
        )

    def update_template_character_background_transition(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterBackgroundTransitionRetrieve:
        """Partially update a template character background transition condition.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition`` to update.
            **kwargs: Updatable field: ``condition`` (1-500 chars, non-null).

        Returns:
            The updated :class:`TemplateCharacterBackgroundTransitionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.template_character_background_service.update_transition(
            resource_id,
            **kwargs,
        )

    def delete_template_character_background_transition(
        self,
        resource_id: int,
    ) -> None:
        """Delete a template character background transition by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacterBackgroundTransition`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.template_character_background_service.delete_transition(resource_id)

    # Session narratives

    def create_session_narrative(
        self,
        template_narrative_id: int,
        title: str | None = None,
        user_note: str | None = None,
        current_backdrop: str | None = None,
    ) -> SessionNarrativeRetrieve:
        """Create a playable session snapshot from a template and clone its characters and background graphs.

        Deep-clones the template's narrative background graph, character background graphs,
        state names, visual marker lists, and transition conditions into read-only session snapshots.

        Args:
            template_narrative_id: Source ``TemplateNarrative`` ID.
            title: Session title (1-100 chars); defaults to the template's ``name``.
            user_note: Optional guidance injected into story and character-update prompts.
            current_backdrop: Optional initial backdrop marker for the session (<=30 chars).

        Returns:
            The created :class:`SessionNarrativeRetrieve` snapshot with cloned characters.

        Raises:
            ResourceNotFoundError: If ``template_narrative_id`` does not exist.
            InvalidOperationError: If the template or any of its characters has no
                ``initial_background_id`` configured.
            pydantic.ValidationError: If any field fails validation.
        """
        return self.session_narrative_service.create(
            template_narrative_id=template_narrative_id,
            title=title,
            user_note=user_note,
            current_backdrop=current_backdrop,
        )

    def get_session_narrative(
        self,
        resource_id: int,
    ) -> SessionNarrativeRetrieve:
        """Return a session narrative along with its active background and session characters.

        Args:
            resource_id: Primary key of the ``SessionNarrative``.

        Returns:
            The matching :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_narrative_service.get(resource_id)

    def list_session_narratives(
        self,
        search_term: str | None = None,
    ) -> list[SessionNarrativeList]:
        """List session narratives ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``title``.

        Returns:
            Ordered list of matching :class:`SessionNarrativeList` summaries.
        """
        return self.session_narrative_service.list(search_term)

    def update_session_narrative(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionNarrativeRetrieve:
        """Partially update a session narrative.

        Use :meth:`update_session_narrative_story_compaction` for compaction fields.
        Session world backgrounds are immutable snapshots cloned from the template and
        cannot be modified via this method.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to update.
            **kwargs: Updatable fields: ``title`` (1-100 chars),
                ``situation`` (<=1000 chars), ``user_note`` (nullable),
                ``current_backdrop`` (<=30 chars, nullable).

        Returns:
            The updated :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.session_narrative_service.update(
            resource_id, **kwargs
        )

    def update_session_narrative_story_compaction(
        self,
        resource_id: int,
        story_cutoff_index: int,
        pre_cutoff_story_summary: str | None,
    ) -> SessionNarrativeRetrieve:
        """Atomically update story compaction cutoff and pre-cutoff summary.

        Warning:
            Changing ``story_cutoff_index`` emits a warning log; arbitrary edits
            can misalign the summary with remaining verbatim turns.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to update.
            story_cutoff_index: Non-negative compaction boundary turn index.
            pre_cutoff_story_summary: Consolidated summary before the cutoff (<=1200 chars or ``None``).

        Returns:
            The updated :class:`SessionNarrativeRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: If ``story_cutoff_index < 0`` or summary exceeds 1200 chars.
        """
        return self.session_narrative_service.update_story_compaction(
            resource_id,
            story_cutoff_index=story_cutoff_index,
            pre_cutoff_story_summary=pre_cutoff_story_summary,
        )

    def delete_session_narrative(
        self,
        resource_id: int,
    ) -> None:
        """Delete a session narrative, cascading to all cloned backgrounds, transitions, characters, opinions, turns, dialogues, and memories.

        Args:
            resource_id: Primary key of the ``SessionNarrative`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.session_narrative_service.delete(resource_id)

    # Session narrative backgrounds & transitions (read-only snapshots)

    def get_session_narrative_background(
        self,
        resource_id: int,
    ) -> SessionNarrativeBackgroundRetrieve:
        """Return a cloned session narrative background snapshot with its transitions.

        Args:
            resource_id: Primary key of the ``SessionNarrativeBackground``.

        Returns:
            The matching :class:`SessionNarrativeBackgroundRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_narrative_background_service.get(resource_id)

    def list_session_narrative_backgrounds(
        self,
        session_narrative_id: int | None = None,
        search_term: str | None = None,
    ) -> list[SessionNarrativeBackgroundList]:
        """List cloned session narrative background snapshots ordered by ID.

        Args:
            session_narrative_id: Optional parent ``SessionNarrative`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`SessionNarrativeBackgroundList` snapshots.
        """
        return self.session_narrative_background_service.list(
            session_narrative_id=session_narrative_id,
            search_term=search_term,
        )

    def get_session_narrative_background_transition(
        self,
        resource_id: int,
    ) -> SessionNarrativeBackgroundTransitionRetrieve:
        """Return a cloned session narrative background transition by ID.

        Args:
            resource_id: Primary key of the ``SessionNarrativeBackgroundTransition``.

        Returns:
            The matching :class:`SessionNarrativeBackgroundTransitionRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_narrative_background_service.get_transition(resource_id)

    def list_session_narrative_background_transitions(
        self,
        session_narrative_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[SessionNarrativeBackgroundTransitionList]:
        """List cloned background transitions for a session narrative ordered by ID.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`SessionNarrativeBackgroundTransitionList` snapshots.

        Raises:
            ResourceNotFoundError: If the session or either filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another session.
        """
        return self.session_narrative_background_service.list_transitions(
            session_narrative_id=session_narrative_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
        )

    # Session characters

    def create_session_character(
        self,
        session_narrative_id: int,
        name: str,
        initial_background: str,
        status: str,
        initial_background_name: str = "default",
        available_emotions: list[str] | None = None,
        current_emotion: str | None = None,
    ) -> SessionCharacterRetrieve:
        """Add a character with a single immutable background snapshot to an existing session.

        Use this method when introducing a mid-session character that only needs a single
        static background description. If the newly added session character needs multiple
        dynamic background states and transition conditions, use
        :meth:`create_session_character_with_background_graph` instead.

        The created ``SessionCharacterBackground`` is a read-only snapshot and cannot be
        modified via :meth:`update_session_character`.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            name: Character name (1-100 chars).
            initial_background: Initial character background description (1-1000 chars).
            status: Current character state (<=500 chars).
            initial_background_name: Unique name for the initial background state (1-100 chars;
                defaults to ``"default"``).
            available_emotions: Optional list of allowed character emotion/expression markers
                for the initial background (each <=30 chars).
            current_emotion: Optional initial emotion/expression marker (<=30 chars).

        Returns:
            The created :class:`SessionCharacterRetrieve` with its initial background snapshot.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            pydantic.ValidationError: If any field fails validation.
        """
        return self.session_character_service.create(
            session_narrative_id=session_narrative_id,
            name=name,
            initial_background=initial_background,
            status=status,
            initial_background_name=initial_background_name,
            available_emotions=available_emotions,
            current_emotion=current_emotion,
        )

    def create_session_character_with_background_graph(
        self,
        session_narrative_id: int,
        name: str,
        status: str,
        graph: TemplateCharacterBackgroundGraphSpec | None = None,
        *,
        backgrounds: Sequence[TemplateCharacterBackgroundNodeSpec | dict[str, Any]] | None = None,
        transitions: Sequence[TemplateCharacterBackgroundTransitionSpec | dict[str, Any]] | None = None,
        initial_name: str | None = None,
        current_emotion: str | None = None,
    ) -> SessionCharacterRetrieve:
        """Atomically add a character with a multi-state dynamic background graph to an existing session.

        Use this method when spawning a mid-story NPC or session-only character that needs
        multiple background states and transition conditions rather than a single static
        background (for single-background characters, use :meth:`create_session_character`).

        Pass either a pre-built ``graph`` (:class:`TemplateCharacterBackgroundGraphSpec`, e.g. via
        ``TemplateCharacterBackgroundGraphSpec.builder().add_background(..., is_initial=True)...build()``)
        or ``backgrounds`` / ``transitions`` / ``initial_name`` keyword arguments. ``initial_name``
        (or ``is_initial=True`` on one node) is required so the character starts in a valid active
        background state. Once created, the character's backgrounds and transitions are read-only
        snapshots inspectable via :meth:`get_session_character_background` and
        :meth:`list_session_character_background_transitions`.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            name: Character name (1-100 chars).
            status: Current character state (<=500 chars).
            graph: Pre-built :class:`TemplateCharacterBackgroundGraphSpec` with ``initial_name`` set.
            backgrounds: Sequence of :class:`TemplateCharacterBackgroundNodeSpec` or matching dicts.
            transitions: Optional sequence of :class:`TemplateCharacterBackgroundTransitionSpec` or matching dicts.
            initial_name: Required node name (when not using ``graph``) selecting the active starting background.
            current_emotion: Optional initial emotion/expression marker (<=30 chars).

        Returns:
            The created :class:`SessionCharacterRetrieve` with its starting background active.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` does not exist.
            InvalidOperationError: If graph arguments are missing, ambiguous, or omit ``initial_name``.
            pydantic.ValidationError: If character fields or graph specification fail validation.
        """
        return self.session_character_service.create_with_background_graph(
            session_narrative_id=session_narrative_id,
            name=name,
            status=status,
            graph=graph,
            backgrounds=backgrounds,
            transitions=transitions,
            initial_name=initial_name,
            current_emotion=current_emotion,
        )

    def get_session_character(self, resource_id: int) -> SessionCharacterRetrieve:
        """Return a session character along with its current background and outgoing/incoming opinions.

        Args:
            resource_id: Primary key of the ``SessionCharacter``.

        Returns:
            The matching :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_character_service.get(resource_id)

    def list_session_characters(
        self,
        search_term: str | None = None,
        session_narrative_id: int | None = None,
    ) -> list[SessionCharacterList]:
        """List session characters ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.
            session_narrative_id: Optional ``SessionNarrative`` ID filter.

        Returns:
            Ordered list of matching :class:`SessionCharacterList` summaries.
        """
        return self.session_character_service.list(
            search_term=search_term,
            session_narrative_id=session_narrative_id,
        )

    def update_session_character(
        self, resource_id: int, **kwargs,
    ) -> SessionCharacterRetrieve:
        """Partially update a session character.

        Use :meth:`update_session_character_memory_compaction` for compaction fields.
        Session character backgrounds are immutable snapshots and cannot be modified via this method.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            **kwargs: Updatable fields: ``name`` (1-100 chars),
                ``status`` (<=500 chars),
                ``current_emotion`` (<=30 chars, nullable).

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.session_character_service.update(resource_id, **kwargs)

    def update_session_character_memory_compaction(
        self,
        resource_id: int,
        memory_cutoff_index: int,
        pre_cutoff_memory_summary: str | None,
    ) -> SessionCharacterRetrieve:
        """Atomically update character memory compaction cutoff and pre-cutoff summary.

        Warning:
            Changing ``memory_cutoff_index`` emits a warning log; arbitrary edits
            can misalign the summary with remaining verbatim memories.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to update.
            memory_cutoff_index: Non-negative compaction boundary turn index.
            pre_cutoff_memory_summary: Consolidated memory summary before the cutoff (<=900 chars or ``None``).

        Returns:
            The updated :class:`SessionCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: If ``memory_cutoff_index < 0`` or summary exceeds 900 chars.
        """
        return self.session_character_service.update_memory_compaction(
            resource_id,
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )

    def delete_session_character(self, resource_id: int) -> None:
        """Delete a session character and cascade to its cloned backgrounds, transitions, opinions, and memories.

        Blocked if any ``SessionDialogue`` references this character as speaker.

        Args:
            resource_id: Primary key of the ``SessionCharacter`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            InvalidOperationError: If referenced by any dialogue.
        """
        self.session_character_service.delete(resource_id)

    # Session character backgrounds & transitions (read-only snapshots)

    def get_session_character_background(
        self,
        resource_id: int,
    ) -> SessionCharacterBackgroundRetrieve:
        """Return a cloned session character background snapshot with its transitions.

        Args:
            resource_id: Primary key of the ``SessionCharacterBackground``.

        Returns:
            The matching :class:`SessionCharacterBackgroundRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_character_background_service.get(resource_id)

    def list_session_character_backgrounds(
        self,
        session_character_id: int | None = None,
        search_term: str | None = None,
    ) -> list[SessionCharacterBackgroundList]:
        """List cloned session character background snapshots ordered by ID.

        Args:
            session_character_id: Optional parent ``SessionCharacter`` ID filter.
            search_term: Optional substring filter matched against ``name`` or ``background``.

        Returns:
            Ordered list of matching :class:`SessionCharacterBackgroundList` snapshots.
        """
        return self.session_character_background_service.list(
            session_character_id=session_character_id,
            search_term=search_term,
        )

    def get_session_character_background_transition(
        self,
        resource_id: int,
    ) -> SessionCharacterBackgroundTransitionRetrieve:
        """Return a cloned session character background transition by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterBackgroundTransition``.

        Returns:
            The matching :class:`SessionCharacterBackgroundTransitionRetrieve` snapshot.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_character_background_service.get_transition(resource_id)

    def list_session_character_background_transitions(
        self,
        session_character_id: int,
        from_background_id: int | None = None,
        to_background_id: int | None = None,
    ) -> list[SessionCharacterBackgroundTransitionList]:
        """List cloned background transitions for a session character ordered by ID.

        Args:
            session_character_id: Parent ``SessionCharacter`` ID.
            from_background_id: Optional source background ID filter.
            to_background_id: Optional destination background ID filter.

        Returns:
            Ordered list of matching :class:`SessionCharacterBackgroundTransitionList` snapshots.

        Raises:
            ResourceNotFoundError: If the character or either filtered background ID does not exist.
            InvalidOperationError: If a filtered background belongs to another character.
        """
        return self.session_character_background_service.list_transitions(
            session_character_id=session_character_id,
            from_background_id=from_background_id,
            to_background_id=to_background_id,
        )

    # Session character opinions

    def create_session_character_opinion(
        self,
        session_narrative_id: int,
        from_character_id: int,
        to_character_id: int,
        opinion: str,
    ) -> SessionCharacterOpinionRetrieve:
        """Create a unique directed opinion between two distinct characters in the same session.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            from_character_id: ID of the character holding the opinion.
            to_character_id: ID of the target character (must differ from ``from_character_id``).
            opinion: Opinion text (1-300 chars).

        Returns:
            The created :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If the session or either character does not exist.
            InvalidOperationError: On self-opinion, cross-session character, or duplicate pair.
            pydantic.ValidationError: If ``opinion`` length or positive character ID validation fails.
        """
        return self.session_character_opinion_service.create(
            session_narrative_id=session_narrative_id,
            from_character_id=from_character_id,
            to_character_id=to_character_id,
            opinion=opinion,
        )

    def get_session_character_opinion(
        self,
        resource_id: int,
    ) -> SessionCharacterOpinionRetrieve:
        """Return a character opinion by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion``.

        Returns:
            The matching :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_character_opinion_service.get(
            resource_id
        )

    def list_session_character_opinions(
        self,
        session_narrative_id: int,
        character_id: int | None = None,
    ) -> list[SessionCharacterOpinionList]:
        """List opinions in a session ordered by ID.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            character_id: Optional ``SessionCharacter`` ID to filter opinions involving that character.

        Returns:
            Ordered list of matching :class:`SessionCharacterOpinionList` records.

        Raises:
            ResourceNotFoundError: If the session or ``character_id`` does not exist.
            InvalidOperationError: If ``character_id`` belongs to another session.
        """
        return self.session_character_opinion_service.list(
            session_narrative_id=session_narrative_id,
            character_id=character_id,
        )

    def update_session_character_opinion(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionCharacterOpinionRetrieve:
        """Update a character opinion.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion`` to update.
            **kwargs: Updatable field: ``opinion`` (1-300 chars, non-null).

        Returns:
            The updated :class:`SessionCharacterOpinionRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.session_character_opinion_service.update(
            resource_id,
            **kwargs,
        )

    def delete_session_character_opinion(
        self,
        resource_id: int,
    ) -> None:
        """Delete a character opinion by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterOpinion`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.session_character_opinion_service.delete(
            resource_id
        )

    # Session character memories

    def create_session_character_memory(
        self,
        session_character_id: int,
        session_turn_id: int,
        memory: str,
    ) -> SessionCharacterMemoryRetrieve:
        """Record a character's memory for a turn in the same session (unique per pair).

        Args:
            session_character_id: ID of the ``SessionCharacter`` owning the memory.
            session_turn_id: ID of the ``SessionTurn`` remembered.
            memory: Subjective memory text (1-500 chars).

        Returns:
            The created :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character or turn does not exist.
            InvalidOperationError: On cross-session reference or duplicate ``(character, turn)`` pair.
            pydantic.ValidationError: If ``memory`` length or positive ID validation fails.
        """
        return self.session_character_memory_service.create(
            session_character_id=session_character_id,
            session_turn_id=session_turn_id,
            memory=memory,
        )

    def get_session_character_memory(
        self,
        resource_id: int,
    ) -> SessionCharacterMemoryRetrieve:
        """Return a character memory by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory``.

        Returns:
            The matching :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_character_memory_service.get(resource_id)

    def list_session_character_memories_for_character(
        self,
        session_character_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List a character's memories ordered by ``(SessionTurn.turn_index, SessionTurn.id)``.

        Args:
            session_character_id: Primary key of the ``SessionCharacter``.

        Returns:
            Ordered list of :class:`SessionCharacterMemoryList` records for the character.

        Raises:
            ResourceNotFoundError: If ``session_character_id`` does not exist.
        """
        return self.session_character_memory_service.list_for_session_character(
            session_character_id
        )

    def list_session_character_memories_for_turn(
        self,
        session_turn_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List character memories for a turn ordered by ``(session_character_id, id)``.

        Args:
            session_turn_id: Primary key of the ``SessionTurn``.

        Returns:
            Ordered list of :class:`SessionCharacterMemoryList` records for the turn.

        Raises:
            ResourceNotFoundError: If ``session_turn_id`` does not exist.
        """
        return self.session_character_memory_service.list_for_session_turn(
            session_turn_id
        )

    def update_session_character_memory(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionCharacterMemoryRetrieve:
        """Update a character memory.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory`` to update.
            **kwargs: Updatable field: ``memory`` (1-500 chars, non-null).

        Returns:
            The updated :class:`SessionCharacterMemoryRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.session_character_memory_service.update(
            resource_id,
            **kwargs,
        )

    def delete_session_character_memory(
        self,
        resource_id: int,
    ) -> None:
        """Delete a character memory by ID.

        Args:
            resource_id: Primary key of the ``SessionCharacterMemory`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.session_character_memory_service.delete(resource_id)

    # Story turns

    def create_session_turn(
            self,
            session_narrative_id: int,
            user_input: str,
            session_dialogues: list[SessionDialogue],
            event_summary: str = "",
            backdrop: str | None = None,
            background_id: int | None = None,
    ) -> SessionTurnRetrieve:
        """Append a turn with the next sequential zero-based ``turn_index``.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            user_input: User action or prompt text that triggered the turn.
            session_dialogues: Attached ``SessionDialogue`` ORM instances for this turn.
            event_summary: Objective factual summary of the turn (<=400 chars).
            backdrop: Optional scene backdrop marker recorded for this turn (<=30 chars).
            background_id: Optional ``SessionNarrativeBackground`` ID recorded for this turn;
                defaults to the session narrative's current ``background_id``.

        Returns:
            The created :class:`SessionTurnRetrieve` with ordered dialogues and background metadata.

        Raises:
            ResourceNotFoundError: If ``session_narrative_id`` or ``background_id`` does not exist.
            InvalidOperationError: If ``background_id`` belongs to another session or the session
                has no active ``background_id``.
            pydantic.ValidationError: If turn fields fail validation.
            sqlalchemy.exc.IntegrityError: If attached dialogues violate DB constraints.
        """
        return self.session_turn_service.create(
            session_narrative_id=session_narrative_id,
            user_input=user_input,
            session_dialogues=session_dialogues,
            event_summary=event_summary,
            backdrop=backdrop,
            background_id=background_id,
        )

    def get_session_turn(
            self,
            resource_id: int,
    ) -> SessionTurnRetrieve:
        """Return a story turn along with its ordered ``session_dialogues``.

        Args:
            resource_id: Primary key of the ``SessionTurn``.

        Returns:
            The matching :class:`SessionTurnRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_turn_service.get(resource_id)

    def list_session_turns(
            self,
            search_term: str | None = None,
            session_narrative_id: int | None = None,
    ) -> list[SessionTurnList]:
        """List story turns ordered by ``(session_narrative_id, turn_index)``.

        Args:
            search_term: Optional substring filter matched against ``user_input``.
            session_narrative_id: Optional ``SessionNarrative`` ID filter.

        Returns:
            Ordered list of matching :class:`SessionTurnList` summaries.
        """
        return self.session_turn_service.list(
            search_term=search_term,
            session_narrative_id=session_narrative_id,
        )

    def update_session_turn(
            self,
            resource_id: int,
            **kwargs,
    ) -> SessionTurnRetrieve:
        """Partially update a story turn.

        Args:
            resource_id: Primary key of the ``SessionTurn`` to update.
            **kwargs: Updatable fields: ``user_input``, ``event_summary`` (<=400 chars),
                ``backdrop`` (<=30 chars, nullable).

        Returns:
            The updated :class:`SessionTurnRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        return self.session_turn_service.update(
            resource_id, **kwargs
        )

    def delete_session_turn(
            self,
            resource_id: int,
    ) -> None:
        """Delete a story turn, cascading to its dialogues and character memories.

        Args:
            resource_id: Primary key of the ``SessionTurn`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.session_turn_service.delete(resource_id)

    # Story dialogues

    def create_session_dialogue(
        self,
        session_turn_id: int,
        content: str,
        position: int,
        kind: DialogueType,
        speaker_id: int | None = None,
        emotion: str | None = None,
        speaker_background_id: int | None = None,
    ) -> SessionDialogueRetrieve:
        """Create a dialogue or narration entry at a unique non-negative ``position`` within a turn.

        ``Dialogue`` requires a ``speaker_id`` in the same session and records ``speaker_background_id``
        (defaulting to the speaker's active ``background_id``); ``Narration`` requires ``speaker_id=None``,
        ``emotion=None``, and ``speaker_background_id=None``.

        Args:
            session_turn_id: Parent ``SessionTurn`` ID.
            content: Narration or spoken dialogue text.
            position: Zero-based unique ordering index within the turn.
            kind: Entry kind (``DialogueType.Dialogue`` or ``DialogueType.Narration``).
            speaker_id: Speaking ``SessionCharacter`` ID for dialogue, or ``None`` for narration.
            emotion: Optional emotion/expression marker for dialogue (<=30 chars), or ``None`` for narration.
            speaker_background_id: Optional ``SessionCharacterBackground`` ID for dialogue; defaults to
                the speaker's current ``background_id``.

        Returns:
            The created :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If the turn, speaker, or ``speaker_background_id`` does not exist.
            InvalidOperationError: If the speaker belongs to another session, has no active
                ``background_id``, or ``speaker_background_id`` does not belong to ``speaker_id``.
            pydantic.ValidationError: If ``position < 0`` or ``kind``/``speaker_id``/``emotion``/``speaker_background_id`` mismatch.
            sqlalchemy.exc.IntegrityError: If ``position`` is duplicated within the turn.
        """
        return self.session_dialogue_service.create(
            session_turn_id=session_turn_id,
            content=content,
            position=position,
            kind=kind,
            speaker_id=speaker_id,
            emotion=emotion,
            speaker_background_id=speaker_background_id,
        )

    def get_session_dialogue(
        self,
        resource_id: int,
    ) -> SessionDialogueRetrieve:
        """Return a session dialogue entry by ID.

        Args:
            resource_id: Primary key of the ``SessionDialogue``.

        Returns:
            The matching :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        return self.session_dialogue_service.get(resource_id)

    def list_session_dialogues_for_turn(
        self,
        session_turn_id: int,
        search_term: str | None = None,
    ) -> list[SessionDialogueList]:
        """List entries for a turn ordered by ``(position, id)``.

        Args:
            session_turn_id: Parent ``SessionTurn`` ID.
            search_term: Optional substring filter matched against ``content``.

        Returns:
            Ordered list of matching :class:`SessionDialogueList` entries.
        """
        return self.session_dialogue_service.list_for_session_turn(
            session_turn_id=session_turn_id,
            search_term=search_term,
        )

    def list_session_dialogues_for_session_narrative(
        self,
        session_narrative_id: int,
        search_term: str | None = None,
    ) -> list[SessionDialogueList]:
        """List all entries across a session ordered by ``(turn_index, position, id)``.

        Args:
            session_narrative_id: Parent ``SessionNarrative`` ID.
            search_term: Optional substring filter matched against ``content``.

        Returns:
            Ordered list of matching :class:`SessionDialogueList` entries.
        """
        return self.session_dialogue_service.list_for_session_narrative(
            session_narrative_id=session_narrative_id,
            search_term=search_term,
        )

    def update_session_dialogue(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionDialogueRetrieve:
        """Partially update a dialogue entry and validate the merged ``kind``/``speaker_id`` state.

        Switching ``kind`` to ``Narration`` clears ``speaker_background_id``; changing
        ``speaker_id`` resolves ``speaker_background_id`` to the new speaker's active background.

        Args:
            resource_id: Primary key of the ``SessionDialogue`` to update.
            **kwargs: Updatable fields: ``content``, ``position`` (>=0), ``kind``,
                ``speaker_id`` (nullable), ``emotion`` (<=30 chars, nullable).

        Returns:
            The updated :class:`SessionDialogueRetrieve` record.

        Raises:
            ResourceNotFoundError: If the dialogue, parent turn, or speaker does not exist.
            InvalidOperationError: If the speaker belongs to another session or has no active background.
            pydantic.ValidationError: On unknown keys or invalid resulting state.
            sqlalchemy.exc.IntegrityError: If ``position`` conflicts within the turn.
        """
        return self.session_dialogue_service.update(
            resource_id, **kwargs
        )

    def delete_session_dialogue(
        self,
        resource_id: int,
    ) -> None:
        """Delete a session dialogue entry by ID.

        Args:
            resource_id: Primary key of the ``SessionDialogue`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        self.session_dialogue_service.delete(resource_id)

    # Story generation

    async def stream_story_creation(
        self,
        session_narrative_id: int,
        user_input: str,
    ) -> AsyncIterator[StreamQueueItem]:
        """Stream a story turn from the background LLM worker (requires :meth:`initialize`).

        Automatically enables bounded reasoning when the unified KV cache has spare
        context beyond the prompt, safety margin, and ``max_tokens`` output limit.
        Emits a provisional ``backdrop`` event (:class:`BackdropOutput`, when
        ``available_backdrops`` is configured), provisional ``content`` items
        (:class:`NarrationOutput` or :class:`DialogueOutput` enriched with
        ``speaker_background_id`` and ``speaker_background_name``), ``error_retry``
        notices on validation retry, and a terminal ``done`` (:class:`SessionTurnRetrieve`
        committed atomically with updated world situation, character states/memories/opinions,
        and any triggered post-turn world/character background transitions) or
        ``error_fail`` (nothing persisted) event.

        Args:
            session_narrative_id: Target ``SessionNarrative`` ID.
            user_input: User action or event driving the next story turn.

        Yields:
            :class:`StreamQueueItem` events until a terminal ``done`` or ``error_fail`` arrives.
        """
        service = self.local_model_service

        async for item in service.stream_story_creation(session_narrative_id, user_input):
            yield item

    async def generate_structured_output[T: BaseModel](
        self,
        user_input: str,
        response_model: type[T],
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
        max_retries: int = 3,
        validation_context: Any | None = None,
        enable_thinking: bool = False,
    ) -> T:
        """Run a schema-constrained local LLM call via the worker (requires :meth:`initialize`) without DB persistence.

        Retries with validation feedback up to ``max_retries`` times.

        Args:
            user_input: Prompt text sent to the local LLM.
            response_model: Pydantic ``BaseModel`` subclass defining the output JSON schema.
            max_tokens: Optional per-call output token limit override.
            temperature: Optional sampling temperature override.
            repeat_penalty: Optional repetition penalty override.
            max_retries: Maximum number of validation retries after the initial attempt.
            validation_context: Optional context dictionary passed to Pydantic validation.
            enable_thinking: Whether to enable per-request reasoning via
                ``chat_template_kwargs`` (defaults to ``False``).

        Returns:
            Validated instance of ``response_model``.

        Raises:
            ExceedMaxRetriesError: If output fails validation after ``max_retries`` retries.
        """
        return await self.local_model_service.schedule_general_task(
            user_input=user_input,
            response_model=response_model,
            max_tokens=max_tokens,
            temperature=temperature,
            repeat_penalty=repeat_penalty,
            max_retries=max_retries,
            validation_context=validation_context,
            enable_thinking=enable_thinking,
        )