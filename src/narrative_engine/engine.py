"""High-level public interface for the narrative engine package.

This module exposes :class:`NarrativeEngine`, which coordinates persistent
narrative templates, playable session states, character relationships and
memories, story turns, and local LLM-backed story generation.
"""

import asyncio
from types import TracebackType
from pydantic import BaseModel
from typing import Any, AsyncIterator, Self

from narrative_engine.domain.models import SessionDialogue, DialogueType
from narrative_engine.domain.schemas.session_character import (
    SessionCharacterRetrieve,
    SessionCharacterList,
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
from narrative_engine.domain.database import Database
from narrative_engine.domain.schemas.template_narrative import (
    TemplateNarrativeRetrieve,
    TemplateNarrativeList,
)
from narrative_engine.domain.schemas.template_character import (
    TemplateCharacterRetrieve,
    TemplateCharacterList,
)
from narrative_engine.domain.schemas.session_narrative import (
    SessionNarrativeRetrieve,
    SessionNarrativeList,
)
from narrative_engine.services.template_narrative_service import (
    TemplateNarrativeService,
)
from narrative_engine.services.template_character_service import (
    TemplateCharacterService,
)
from narrative_engine.services.session_narrative_service import (
    SessionNarrativeService,
)
from narrative_engine.services.session_dialogue_service import (
    SessionDialogueService
)
from narrative_engine.services.session_turn_service import (
    SessionTurnService
)
from narrative_engine.config import DEFAULT_LANGUAGE, MAX_TOKENS, N_CTX
from narrative_engine.model_download import resolve_model_path
from narrative_engine.prompts import PromptPack, resolve_prompt_pack


class NarrativeEngine:
    """Public facade for narrative engine operations.

    ``NarrativeEngine`` unifies template authoring, session state management,
    and local GGUF model inference behind a single entry point. Developers
    define reusable world and character templates, instantiate playable
    sessions from them, and stream new story turns that atomically update the
    world situation and involved characters' states, memories, and opinions.

    Use the engine as a context manager or call :meth:`close` explicitly when
    finished, and call :meth:`initialize` before performing database operations
    on a new database.

    Attributes:
        database: SQLite database wrapper managing connections and migrations.
        template_narrative_service: Service for narrative template CRUD operations.
        template_character_service: Service for character template CRUD operations.
        session_narrative_service: Service for session narrative CRUD operations.
        session_character_service: Service for session character CRUD operations.
        session_character_opinion_service: Service for directed character opinion
            CRUD operations.
        session_character_memory_service: Service for character memory CRUD
            operations.
        session_turn_service: Service for story turn CRUD operations.
        session_dialogue_service: Service for dialogue and narration CRUD
            operations.
        local_model_service: Local LLM runtime coordinating structured output
            and streamed story generation.
        prompt_pack: Active :class:`PromptPack` used to assemble localized
            prompts and validation retry feedback.
        language: Language identifier of the active prompt pack.
    """

    def __init__(
        self,
        db_path: str = "narrative.db",
        *,
        repo_id: str,
        model_filename: str | None = None,
        model_revision: str = "main",
        n_ctx: int | None = None,
        max_tokens: int | None = None,
        language: str = DEFAULT_LANGUAGE,
        prompt_pack: PromptPack | None = None,
    ) -> None:
        """Initialize the narrative engine, services, and local GGUF model.

        Resolves the active prompt pack first (failing fast on invalid language
        configuration before downloading or loading any model), then resolves
        the requested Hugging Face GGUF model and loads it into the local model
        service. Database migrations are not run automatically; call
        :meth:`initialize` before querying a new database.

        Args:
            db_path: Filesystem path to the SQLite database file, or
                ``":memory:"`` for an in-memory database.
            repo_id: Hugging Face repository identifier in the form
                ``"organization/model"``.
            model_filename: Relative path to a ``.gguf`` file within the
                repository. May be omitted only if the repository contains
                exactly one GGUF file.
            model_revision: Git branch, tag, or commit hash to resolve from
                Hugging Face Hub.
            n_ctx: Context window size for the local model. Defaults to
                ``config.N_CTX`` when ``None``.
            max_tokens: Maximum tokens generated per model call. Defaults to
                ``config.MAX_TOKENS`` when ``None``.
            language: Built-in prompt language code (e.g. ``"en"``, ``"ko"``).
                Defaults to ``config.DEFAULT_LANGUAGE`` (``"en"``). Ignored
                when ``prompt_pack`` is provided.
            prompt_pack: Optional custom :class:`PromptPack` overriding
                ``language``.

        Raises:
            ConfigurationError: If ``language`` is unsupported or
                ``prompt_pack`` is invalid.
            ValueError: If ``repo_id`` or ``model_filename`` is invalid, or if
                ``model_filename`` is omitted and the repository contains zero
                or multiple GGUF files.
            Exception: If inspecting or downloading the model from Hugging Face
                Hub fails, or if loading the GGUF model fails.
        """
        self.prompt_pack = resolve_prompt_pack(
            language=language,
            prompt_pack=prompt_pack,
        )
        self.language = self.prompt_pack.language
        self.database = Database(db_path)
        self.template_narrative_service = TemplateNarrativeService(self.database)
        self.template_character_service = TemplateCharacterService(self.database)
        self.session_narrative_service = SessionNarrativeService(self.database)
        self.session_character_service = SessionCharacterService(self.database)
        self.session_character_opinion_service = SessionCharacterOpinionService(self.database)
        self.session_character_memory_service = SessionCharacterMemoryService(self.database)
        self.session_turn_service = SessionTurnService(self.database)
        self.session_dialogue_service = SessionDialogueService(self.database)
        model_path = resolve_model_path(
            repo_id=repo_id,
            model_filename=model_filename,
            revision=model_revision,
        )
        self.local_model_service = LocalModelService(
            self.database,
            model_path=model_path,
            n_gpu_layers=-1,
            n_ctx=N_CTX if n_ctx is None else n_ctx,
            max_tokens=MAX_TOKENS if max_tokens is None else max_tokens,
            verbose=False,
            prompt_pack=self.prompt_pack,
        )

    def initialize(self) -> None:
        """Apply pending Alembic database migrations up to the latest revision."""
        self.database.migrate()

    def close(self) -> None:
        """Dispose of the database engine and release its connections."""
        self.database.close()

    def __enter__(self) -> Self:
        """Enter the runtime context and return this engine instance.

        Returns:
            This :class:`NarrativeEngine` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit the runtime context and close database resources.

        Args:
            exc_type: Exception class if an exception occurred within the
                context block, otherwise ``None``.
            exc_value: Exception instance if an exception occurred, otherwise
                ``None``.
            traceback: Traceback object if an exception occurred, otherwise
                ``None``.
        """
        self.close()

    # Narrative templates

    def create_template_narrative(
        self,
        name: str,
        world_description: str,
        initial_situation: str,
        template_description: str | None = None,
    ) -> TemplateNarrativeRetrieve:
        """Create a reusable narrative template defining a world and starting point.

        Args:
            name: Template display name (1 to 100 characters).
            world_description: Worldbuilding lore and setting description.
            initial_situation: Starting situation copied into new session
                narratives instantiated from this template.
            template_description: Optional summary or authoring notes for the
                template.

        Returns:
            The newly created narrative template.

        Raises:
            pydantic.ValidationError: If any field fails schema validation.
        """
        return self.template_narrative_service.create(
            name=name,
            world_description=world_description,
            initial_situation=initial_situation,
            template_description=template_description,
        )

    def get_template_narrative(
        self,
        resource_id: int,
    ) -> TemplateNarrativeRetrieve:
        """Retrieve a narrative template by its ID.

        Args:
            resource_id: Primary key of the narrative template.

        Returns:
            The narrative template, including its template characters and
            derived session narratives.

        Raises:
            ResourceNotFoundError: If no narrative template exists with
                ``resource_id``.
        """
        return self.template_narrative_service.get(resource_id)

    def list_template_narratives(
        self,
        search_term: str | None = None,
    ) -> list[TemplateNarrativeList]:
        """List narrative templates ordered by ID.

        Args:
            search_term: Optional substring matched against template names.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.

        Returns:
            A list of matching narrative template summaries.
        """
        return self.template_narrative_service.list(search_term)

    def update_template_narrative(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateNarrativeRetrieve:
        """Partially update an existing narrative template.

        Omitting all keyword arguments performs a no-op and returns the current
        template.

        Args:
            resource_id: Primary key of the narrative template to update.
            **kwargs: Fields to modify. Accepted keys are ``name`` (``str``,
                1 to 100 characters), ``world_description`` (``str``),
                ``initial_situation`` (``str``), and ``template_description``
                (``str | None``). Only ``template_description`` may be ``None``;
                unknown keys are rejected.

        Returns:
            The updated narrative template.

        Raises:
            ResourceNotFoundError: If no narrative template exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.template_narrative_service.update(
            resource_id, **kwargs
        )

    def delete_template_narrative(
        self,
        resource_id: int,
    ) -> None:
        """Delete a narrative template by its ID.

        Associated character templates are cascade-deleted, while existing
        session narratives created from this template are preserved with their
        ``template_narrative_id`` set to ``None``.

        Args:
            resource_id: Primary key of the narrative template to delete.

        Raises:
            ResourceNotFoundError: If no narrative template exists with
                ``resource_id``.
        """
        self.template_narrative_service.delete(resource_id)

    # Character templates

    def create_template_character(
        self,
        template_narrative_id: int,
        name: str,
        background_description: str,
        initial_status: str,
    ) -> TemplateCharacterRetrieve:
        """Create a reusable character template attached to a narrative template.

        Args:
            template_narrative_id: ID of the parent narrative template.
            name: Character name (1 to 100 characters).
            background_description: Character backstory and traits.
            initial_status: Starting status copied when creating a session
                narrative from the parent template.

        Returns:
            The newly created character template.

        Raises:
            pydantic.ValidationError: If any field fails schema validation.
            sqlalchemy.exc.IntegrityError: If ``template_narrative_id`` does
                not reference an existing narrative template.
        """
        return self.template_character_service.create(
            template_narrative_id=template_narrative_id,
            name=name,
            background_description=background_description,
            initial_status=initial_status,
        )

    def get_template_character(
        self,
        resource_id: int,
    ) -> TemplateCharacterRetrieve:
        """Retrieve a character template by its ID.

        Args:
            resource_id: Primary key of the character template.

        Returns:
            The requested character template.

        Raises:
            ResourceNotFoundError: If no character template exists with
                ``resource_id``.
        """
        return self.template_character_service.get(resource_id)

    def list_template_characters(
        self,
        search_term: str | None = None,
    ) -> list[TemplateCharacterList]:
        """List character templates ordered by ID.

        Args:
            search_term: Optional substring matched against character names.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.

        Returns:
            A list of matching character template summaries.
        """
        return self.template_character_service.list(search_term)

    def update_template_character(
        self,
        resource_id: int,
        **kwargs,
    ) -> TemplateCharacterRetrieve:
        """Partially update an existing character template.

        Args:
            resource_id: Primary key of the character template to update.
            **kwargs: Fields to modify. Accepted keys are ``name`` (``str``,
                1 to 100 characters), ``background_description`` (``str``), and
                ``initial_status`` (``str``). None of these fields may be
                ``None``; unknown keys are rejected.

        Returns:
            The updated character template.

        Raises:
            ResourceNotFoundError: If no character template exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.template_character_service.update(
            resource_id, **kwargs
        )

    def delete_template_character(
        self,
        resource_id: int,
    ) -> None:
        """Delete a character template by its ID.

        Existing session characters previously cloned from this template are
        not affected.

        Args:
            resource_id: Primary key of the character template to delete.

        Raises:
            ResourceNotFoundError: If no character template exists with
                ``resource_id``.
        """
        self.template_character_service.delete(resource_id)

    # Session narratives

    def create_session_narrative(
        self,
        template_narrative_id: int,
        title: str | None = None,
        user_note: str | None = None,
    ) -> SessionNarrativeRetrieve:
        """Create a playable session narrative snapshot from a narrative template.

        Copies the template's world description and initial situation into a
        new session narrative and clones all of the template's characters into
        independent session characters.

        Args:
            template_narrative_id: ID of the source narrative template.
            title: Optional title for the session (1 to 100 characters).
                Defaults to the template's ``name`` when ``None``.
            user_note: Optional user-authored notes or instructions injected
                into story generation and character update prompts.

        Returns:
            The newly created session narrative, including its cloned session
            characters.

        Raises:
            ResourceNotFoundError: If no narrative template exists with
                ``template_narrative_id``.
            pydantic.ValidationError: If ``title`` fails schema validation.
        """
        return self.session_narrative_service.create(
            template_narrative_id=template_narrative_id,
            title=title,
            user_note=user_note,
        )

    def get_session_narrative(
        self,
        resource_id: int,
    ) -> SessionNarrativeRetrieve:
        """Retrieve a session narrative by its ID.

        Args:
            resource_id: Primary key of the session narrative.

        Returns:
            The session narrative along with its current session characters.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``resource_id``.
        """
        return self.session_narrative_service.get(resource_id)

    def list_session_narratives(
        self,
        search_term: str | None = None,
    ) -> list[SessionNarrativeList]:
        """List session narratives ordered by ID.

        Args:
            search_term: Optional substring matched against session titles.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.

        Returns:
            A list of matching session narrative summaries.
        """
        return self.session_narrative_service.list(search_term)

    def update_session_narrative(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionNarrativeRetrieve:
        """Partially update an existing session narrative.

        Args:
            resource_id: Primary key of the session narrative to update.
            **kwargs: Fields to modify. Accepted keys are ``title`` (``str``,
                1 to 100 characters), ``world_description`` (``str``),
                ``situation`` (``str``), and ``user_note`` (``str | None``).
                ``title``, ``world_description``, and ``situation`` may not be
                ``None``; ``user_note`` may be set to ``None`` to clear it.
                ``story_cutoff_index`` and ``pre_cutoff_story_summary`` are not
                editable through this method; use
                :meth:`update_session_narrative_story_compaction` instead.
                Unknown keys are rejected.

        Returns:
            The updated session narrative.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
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
        """Atomically update a session narrative's story cutoff index and pre-cutoff summary.

        Intended primarily for LLM context compaction workflows and developer
        inspection/maintenance tools, as well as explicit manual overrides of
        ``pre_cutoff_story_summary`` when needed.

        Warning:
            Both ``pre_cutoff_story_summary`` and ``story_cutoff_index`` affect
            the context sent to the model, so neither is editable via
            :meth:`update_session_narrative`. In particular, arbitrarily
            modifying ``story_cutoff_index`` can misalign
            ``pre_cutoff_story_summary`` with the remaining verbatim turns
            (omitting, duplicating, or overflowing context) and degrade LLM
            response quality. A warning log is emitted whenever
            ``story_cutoff_index`` changes (updating only
            ``pre_cutoff_story_summary`` with the same ``story_cutoff_index``
            does not emit a warning log).

        Args:
            resource_id: Primary key of the session narrative to update.
            story_cutoff_index: Non-negative turn-index cutoff boundary before
                which turns are represented by ``pre_cutoff_story_summary``.
            pre_cutoff_story_summary: Summary text covering pre-cutoff turns
                (up to 1200 characters), or ``None`` to clear it.

        Returns:
            The updated session narrative.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``resource_id``.
            pydantic.ValidationError: If ``story_cutoff_index`` is negative or
                ``pre_cutoff_story_summary`` exceeds the maximum length.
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
        """Delete a session narrative and all of its session data.

        Cascades deletion to all session characters, character opinions,
        story turns, dialogues, and character memories belonging to this
        session.

        Args:
            resource_id: Primary key of the session narrative to delete.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``resource_id``.
        """
        self.session_narrative_service.delete(resource_id)

    # Session characters

    def create_session_character(
        self,
        session_narrative_id: int,
        name: str,
        background_description: str,
        status: str,
    ) -> SessionCharacterRetrieve:
        """Add a new character directly to an existing session narrative.

        Args:
            session_narrative_id: ID of the parent session narrative.
            name: Character name (1 to 100 characters).
            background_description: Character backstory and traits.
            status: Current status of the character within the session.

        Returns:
            The newly created session character.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``session_narrative_id``.
            pydantic.ValidationError: If any field fails schema validation.
        """
        return self.session_character_service.create(
            session_narrative_id=session_narrative_id,
            name=name,
            background_description=background_description,
            status=status,
        )

    def get_session_character(self, resource_id: int) -> SessionCharacterRetrieve:
        """Retrieve a session character by its ID.

        Args:
            resource_id: Primary key of the session character.

        Returns:
            The session character along with its outgoing and incoming
            character opinions.

        Raises:
            ResourceNotFoundError: If no session character exists with
                ``resource_id``.
        """
        return self.session_character_service.get(resource_id)

    def list_session_characters(
        self,
        search_term: str | None = None,
        session_narrative_id: int | None = None,
    ) -> list[SessionCharacterList]:
        """List session characters ordered by ID.

        Args:
            search_term: Optional substring matched against character names.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.
            session_narrative_id: Optional session narrative ID used to
                restrict results to characters in that session.

        Returns:
            A list of matching session character summaries.
        """
        return self.session_character_service.list(
            search_term=search_term,
            session_narrative_id=session_narrative_id,
        )

    def update_session_character(
        self, resource_id: int, **kwargs,
    ) -> SessionCharacterRetrieve:
        """Partially update an existing session character.

        Args:
            resource_id: Primary key of the session character to update.
            **kwargs: Fields to modify. Accepted keys are ``name`` (``str``,
                1 to 100 characters), ``background_description`` (``str``), and
                ``status`` (``str``). None of these fields may be ``None``.
                ``memory_cutoff_index`` and ``pre_cutoff_memory_summary`` are
                not editable through this method; use
                :meth:`update_session_character_memory_compaction` instead.
                Unknown keys are rejected.

        Returns:
            The updated session character.

        Raises:
            ResourceNotFoundError: If no session character exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.session_character_service.update(resource_id, **kwargs)

    def update_session_character_memory_compaction(
        self,
        resource_id: int,
        memory_cutoff_index: int,
        pre_cutoff_memory_summary: str | None,
    ) -> SessionCharacterRetrieve:
        """Atomically update a session character's memory cutoff index and pre-cutoff summary.

        Intended primarily for LLM context compaction workflows and developer
        inspection/maintenance tools, as well as explicit manual overrides of
        ``pre_cutoff_memory_summary`` when needed.

        Warning:
            Both ``pre_cutoff_memory_summary`` and ``memory_cutoff_index``
            affect the context sent to the model, so neither is editable via
            :meth:`update_session_character`. In particular, arbitrarily
            modifying ``memory_cutoff_index`` can misalign
            ``pre_cutoff_memory_summary`` with the remaining verbatim character
            memories (omitting, duplicating, or overflowing context) and degrade
            LLM response quality. A warning log is emitted whenever
            ``memory_cutoff_index`` changes (updating only
            ``pre_cutoff_memory_summary`` with the same ``memory_cutoff_index``
            does not emit a warning log).

        Args:
            resource_id: Primary key of the session character to update.
            memory_cutoff_index: Non-negative turn-index cutoff boundary before
                which memories are represented by ``pre_cutoff_memory_summary``.
            pre_cutoff_memory_summary: Summary text covering pre-cutoff
                memories (up to 900 characters), or ``None`` to clear it.

        Returns:
            The updated session character.

        Raises:
            ResourceNotFoundError: If no session character exists with
                ``resource_id``.
            pydantic.ValidationError: If ``memory_cutoff_index`` is negative or
                ``pre_cutoff_memory_summary`` exceeds the maximum length.
        """
        return self.session_character_service.update_memory_compaction(
            resource_id,
            memory_cutoff_index=memory_cutoff_index,
            pre_cutoff_memory_summary=pre_cutoff_memory_summary,
        )

    def delete_session_character(self, resource_id: int) -> None:
        """Delete a session character by its ID if no dialogue references it.

        Deleting a character cascades to its opinions and memories. To preserve
        story history, a character still referenced as the speaker of any
        ``SessionDialogue`` cannot be deleted until those dialogues are removed
        or the entire session narrative is deleted.

        Args:
            resource_id: Primary key of the session character to delete.

        Raises:
            ResourceNotFoundError: If no session character exists with
                ``resource_id``.
            InvalidOperationError: If one or more dialogues reference this
                character as their speaker.
        """
        self.session_character_service.delete(resource_id)

    # Session character opinions

    def create_session_character_opinion(
        self,
        session_narrative_id: int,
        from_character_id: int,
        to_character_id: int,
        opinion: str,
    ) -> SessionCharacterOpinionRetrieve:
        """Create a directed opinion from one session character toward another.

        Both characters must belong to ``session_narrative_id``, self-opinions
        are forbidden, and at most one opinion may exist per directed
        ``(from_character_id, to_character_id)`` pair.

        Args:
            session_narrative_id: ID of the session narrative containing both
                characters.
            from_character_id: Positive ID of the character holding the opinion.
            to_character_id: Positive ID of the target character.
            opinion: Opinion text (1 to 300 characters).

        Returns:
            The newly created character opinion.

        Raises:
            ResourceNotFoundError: If the session narrative or either character
                does not exist.
            InvalidOperationError: If ``from_character_id == to_character_id``,
                either character belongs to a different session narrative, or an
                opinion already exists for this directed pair.
            pydantic.ValidationError: If ``opinion`` length or character ID
                validation fails.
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
        """Retrieve a session character opinion by its ID.

        Args:
            resource_id: Primary key of the character opinion.

        Returns:
            The requested character opinion.

        Raises:
            ResourceNotFoundError: If no character opinion exists with
                ``resource_id``.
        """
        return self.session_character_opinion_service.get(
            resource_id
        )

    def list_session_character_opinions(
        self,
        session_narrative_id: int,
        character_id: int | None = None,
    ) -> list[SessionCharacterOpinionList]:
        """List character opinions within a session narrative, ordered by ID.

        When ``character_id`` is provided, only opinions where that character is
        either the source (``from_character_id``) or the target
        (``to_character_id``) are returned.

        Args:
            session_narrative_id: ID of the session narrative to query.
            character_id: Optional ID of a character in the session to filter
                opinions involving that character.

        Returns:
            A list of matching character opinions.

        Raises:
            ResourceNotFoundError: If the session narrative or specified
                character does not exist.
            InvalidOperationError: If ``character_id`` does not belong to
                ``session_narrative_id``.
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
        """Update an existing session character opinion.

        Args:
            resource_id: Primary key of the character opinion to update.
            **kwargs: Fields to modify. The only accepted key is ``opinion``
                (``str``, 1 to 300 characters, cannot be ``None``); unknown
                keys are rejected.

        Returns:
            The updated character opinion.

        Raises:
            ResourceNotFoundError: If no character opinion exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.session_character_opinion_service.update(
            resource_id,
            **kwargs,
        )

    def delete_session_character_opinion(
        self,
        resource_id: int,
    ) -> None:
        """Delete a session character opinion by its ID.

        Args:
            resource_id: Primary key of the character opinion to delete.

        Raises:
            ResourceNotFoundError: If no character opinion exists with
                ``resource_id``.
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
        """Record a character's memory of a specific story turn.

        The character and turn must belong to the same session narrative, and at
        most one memory may exist per ``(session_character_id, session_turn_id)``
        pair.

        Args:
            session_character_id: Positive ID of the session character.
            session_turn_id: Positive ID of the story turn being remembered.
            memory: Non-empty text (1 to 500 characters) describing the turn
                from the character's perspective.

        Returns:
            The newly created character memory.

        Raises:
            ResourceNotFoundError: If the character or story turn does not
                exist.
            InvalidOperationError: If the character and turn belong to
                different session narratives, or if a memory already exists for
                this character and turn.
            pydantic.ValidationError: If ``memory`` is empty or either ID is
                non-positive.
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
        """Retrieve a session character memory by its ID.

        Args:
            resource_id: Primary key of the character memory.

        Returns:
            The requested character memory.

        Raises:
            ResourceNotFoundError: If no character memory exists with
                ``resource_id``.
        """
        return self.session_character_memory_service.get(resource_id)

    def list_session_character_memories_for_character(
        self,
        session_character_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List all memories for a character in chronological turn order.

        Results are ordered by ``SessionTurn.turn_index`` and then
        ``SessionTurn.id``.

        Args:
            session_character_id: ID of the session character.

        Returns:
            A chronologically ordered list of the character's memories.

        Raises:
            ResourceNotFoundError: If no session character exists with
                ``session_character_id``.
        """
        return self.session_character_memory_service.list_for_character(
            session_character_id
        )

    def list_session_character_memories_for_turn(
        self,
        session_turn_id: int,
    ) -> list[SessionCharacterMemoryList]:
        """List all character memories recorded for a specific story turn.

        Results are ordered by ``session_character_id`` and memory ``id``.

        Args:
            session_turn_id: ID of the session turn.

        Returns:
            A list of character memories associated with the turn.

        Raises:
            ResourceNotFoundError: If no session turn exists with
                ``session_turn_id``.
        """
        return self.session_character_memory_service.list_for_turn(
            session_turn_id
        )

    def update_session_character_memory(
        self,
        resource_id: int,
        **kwargs,
    ) -> SessionCharacterMemoryRetrieve:
        """Update an existing session character memory.

        Args:
            resource_id: Primary key of the character memory to update.
            **kwargs: Fields to modify. The only accepted key is ``memory``
                (``str``, 1 to 500 characters, cannot be ``None``); unknown
                keys are rejected.

        Returns:
            The updated character memory.

        Raises:
            ResourceNotFoundError: If no character memory exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.session_character_memory_service.update(
            resource_id,
            **kwargs,
        )

    def delete_session_character_memory(
        self,
        resource_id: int,
    ) -> None:
        """Delete a session character memory by its ID.

        Args:
            resource_id: Primary key of the character memory to delete.

        Raises:
            ResourceNotFoundError: If no character memory exists with
                ``resource_id``.
        """
        self.session_character_memory_service.delete(resource_id)

    # Story turns

    def create_session_turn(
            self,
            session_narrative_id: int,
            user_input: str,
            session_dialogues: list[SessionDialogue],
            event_summary: str = "",
    ) -> SessionTurnRetrieve:
        """Append a new story turn to a session narrative.

        Automatically assigns the next sequential zero-based ``turn_index``
        within the session narrative and persists any supplied dialogue and
        narration rows together with the turn.

        Args:
            session_narrative_id: ID of the parent session narrative.
            user_input: Event description or direction supplied for this turn.
            session_dialogues: List of :class:`SessionDialogue` ORM instances
                to persist under the new turn.
            event_summary: Optional dry, factual summary of events in this turn
                (up to 400 characters; defaults to ``""``).

        Returns:
            The newly created story turn, including its attached dialogues.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``session_narrative_id``.
            pydantic.ValidationError: If turn fields fail schema validation.
            sqlalchemy.exc.IntegrityError: If any attached dialogue violates
                database constraints (such as duplicate or negative positions,
                or invalid speaker associations).
        """
        return self.session_turn_service.create(
            session_narrative_id=session_narrative_id,
            user_input=user_input,
            session_dialogues=session_dialogues,
            event_summary=event_summary,
        )

    def get_session_turn(
            self,
            resource_id: int,
    ) -> SessionTurnRetrieve:
        """Retrieve a story turn by its ID.

        Args:
            resource_id: Primary key of the session turn.

        Returns:
            The story turn along with its ordered ``session_dialogues``.

        Raises:
            ResourceNotFoundError: If no session turn exists with
                ``resource_id``.
        """
        return self.session_turn_service.get(resource_id)

    def list_session_turns(
            self,
            search_term: str | None = None,
            session_narrative_id: int | None = None,
    ) -> list[SessionTurnList]:
        """List story turns ordered by session narrative ID and turn index.

        Args:
            search_term: Optional substring matched against ``user_input``.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.
            session_narrative_id: Optional session narrative ID used to
                restrict results to turns in that session.

        Returns:
            A list of matching story turn summaries.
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
        """Partially update an existing story turn.

        Args:
            resource_id: Primary key of the session turn to update.
            **kwargs: Fields to modify. Accepted keys are ``user_input``
                (``str``, cannot be ``None``) and ``event_summary`` (``str``,
                at most 400 characters, cannot be ``None``); unknown keys are
                rejected.

        Returns:
            The updated story turn.

        Raises:
            ResourceNotFoundError: If no session turn exists with
                ``resource_id``.
            pydantic.ValidationError: If unknown fields or invalid values are
                provided.
        """
        return self.session_turn_service.update(
            resource_id, **kwargs
        )

    def delete_session_turn(
            self,
            resource_id: int,
    ) -> None:
        """Delete a story turn by its ID.

        Cascades deletion to all dialogues and character memories associated
        with the turn.

        Args:
            resource_id: Primary key of the session turn to delete.

        Raises:
            ResourceNotFoundError: If no session turn exists with
                ``resource_id``.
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
    ) -> SessionDialogueRetrieve:
        """Create a dialogue or narration entry within an existing story turn.

        For ``DialogueType.Dialogue``, ``speaker_id`` must be provided and
        reference a character belonging to the same session narrative as the
        turn. For ``DialogueType.Narration``, ``speaker_id`` must be ``None``.

        Args:
            session_turn_id: ID of the parent story turn.
            content: Spoken dialogue line or narration text.
            position: Non-negative zero-based ordering index unique within the
                turn.
            kind: Entry kind (``DialogueType.Dialogue`` or
                ``DialogueType.Narration``).
            speaker_id: ID of the speaking session character for dialogue
                entries, or ``None`` for narration.

        Returns:
            The newly created session dialogue entry.

        Raises:
            ResourceNotFoundError: If the story turn or specified speaker does
                not exist.
            InvalidOperationError: If ``speaker_id`` belongs to a different
                session narrative than the turn.
            pydantic.ValidationError: If ``position`` is negative or the
                ``kind``/``speaker_id`` combination is invalid.
            sqlalchemy.exc.IntegrityError: If ``position`` conflicts with an
                existing entry in the same turn.
        """
        return self.session_dialogue_service.create(
            session_turn_id=session_turn_id,
            content=content,
            position=position,
            kind=kind,
            speaker_id=speaker_id,
        )

    def get_session_dialogue(
        self,
        resource_id: int,
    ) -> SessionDialogueRetrieve:
        """Retrieve a session dialogue or narration entry by its ID.

        Args:
            resource_id: Primary key of the session dialogue entry.

        Returns:
            The requested session dialogue entry.

        Raises:
            ResourceNotFoundError: If no session dialogue exists with
                ``resource_id``.
        """
        return self.session_dialogue_service.get(resource_id)

    def list_session_dialogues_for_turn(
        self,
        session_turn_id: int,
        search_term: str | None = None,
    ) -> list[SessionDialogueList]:
        """List dialogue and narration entries for a single story turn.

        Results are ordered by ``position`` and then ``id``. Returns an empty
        list if no entries exist for ``session_turn_id``.

        Args:
            session_turn_id: ID of the session turn to query.
            search_term: Optional substring matched against entry ``content``.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.

        Returns:
            An ordered list of matching dialogue and narration entries.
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
        """List all dialogue and narration entries across a session narrative.

        Results are ordered chronologically by ``SessionTurn.turn_index``,
        ``SessionDialogue.position``, and ``SessionDialogue.id``.

        Args:
            session_narrative_id: ID of the session narrative to query.
            search_term: Optional substring matched against entry ``content``.
                Leading and trailing whitespace is stripped; blank strings are
                ignored.

        Returns:
            A chronologically ordered list of matching entries across all turns
            in the session narrative.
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
        """Partially update an existing dialogue or narration entry.

        The resulting merged record is validated as a whole to ensure that
        ``kind`` and ``speaker_id`` remain consistent and that any speaker
        belongs to the turn's session narrative.

        Args:
            resource_id: Primary key of the session dialogue entry to update.
            **kwargs: Fields to modify. Accepted keys are ``content`` (``str``),
                ``position`` (non-negative ``int``), ``kind``
                (:class:`DialogueType`), and ``speaker_id`` (``int | None``).
                Only ``speaker_id`` may be ``None``; unknown keys are rejected.

        Returns:
            The updated session dialogue entry.

        Raises:
            ResourceNotFoundError: If the dialogue entry, its parent turn, or
                the specified speaker does not exist.
            InvalidOperationError: If the speaker does not belong to the same
                session narrative as the turn.
            pydantic.ValidationError: If unknown fields are provided or the
                resulting state violates validation rules.
            sqlalchemy.exc.IntegrityError: If the updated ``position`` conflicts
                with another entry in the same turn.
        """
        return self.session_dialogue_service.update(
            resource_id, **kwargs
        )

    def delete_session_dialogue(
        self,
        resource_id: int,
    ) -> None:
        """Delete a session dialogue or narration entry by its ID.

        Args:
            resource_id: Primary key of the session dialogue entry to delete.

        Raises:
            ResourceNotFoundError: If no session dialogue exists with
                ``resource_id``.
        """
        self.session_dialogue_service.delete(resource_id)

    # Story generation

    async def stream_story_creation(
        self,
        session_narrative_id: int,
        user_input: str,
    ) -> AsyncIterator[StreamQueueItem]:
        """Generate a story turn and yield its progress and terminal events.

        The method starts a background worker, schedules the requested story,
        and yields events from the local model service until it reports
        completion or failure. A ``done`` event means the new turn, world
        situation, and all involved character updates (status, memories, and
        opinions) were committed atomically; an ``error_fail`` event means the
        operation did not complete and no changes were persisted. Consume the
        iterator through a terminal event; closing it early cancels the worker
        created for this call.

        Args:
            session_narrative_id: Identifier of the session narrative to
                continue.
            user_input: Direction or event supplied for the next story turn.

        Yields:
            Stream events (:class:`StreamQueueItem`) containing provisional
            story content (``content``), validation retry notices
            (``error_retry``), or a terminal success (``done``) or failure
            (``error_fail``) result.

        Raises:
            ResourceNotFoundError: If no session narrative exists with
                ``session_narrative_id``.
            InvalidOperationError: If prompt construction fails because a
                session character is missing required opinions toward other
                characters in the session.
        """
        service = self.local_model_service
        worker = asyncio.create_task(service.schedule_worker())
        try:
            await service.schedule_story_creation(
                session_narrative_id,
                user_input,
            )
            async for event in service.pull_stream_output():
                yield event

            await service.queue.join()
        finally:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass

    async def generate_structured_output[T: BaseModel](
        self,
        user_input: str,
        response_model: type[T],
        max_tokens: int | None = None,
        temperature: float | None = None,
        repeat_penalty: float | None = None,
        max_retries: int = 3,
        validation_context: Any | None = None,
    ) -> T:
        """Generate and validate a structured response with the local model.

        The model call runs in a worker thread so it does not block the caller's
        event loop. Output is constrained to the JSON schema of
        ``response_model``, retried with validation feedback on schema errors,
        and returned without being persisted to the database.

        Args:
            user_input: Prompt text sent to the local language model.
            response_model: Pydantic ``BaseModel`` subclass defining the
                expected JSON schema and validation rules.
            max_tokens: Optional per-call token limit overriding the service
                default.
            temperature: Optional sampling temperature overriding the service
                default.
            repeat_penalty: Optional repetition penalty overriding the service
                default.
            max_retries: Maximum number of retry attempts after validation
                failures.
            validation_context: Optional context dictionary forwarded to
                Pydantic validators during response validation.

        Returns:
            An instance of ``response_model`` validated from the model's JSON
            output.

        Raises:
            InvalidOperationError: If the model fails to produce a valid
                response after ``max_retries`` retries.
        """
        return await asyncio.to_thread(
            asyncio.run,
            self.local_model_service.generate_structured_output(
                user_input,
                response_model,
                max_tokens=max_tokens,
                temperature=temperature,
                repeat_penalty=repeat_penalty,
                max_retries=max_retries,
                validation_context=validation_context,
            ),
        )