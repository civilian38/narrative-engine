"""CRUD service for character templates."""

from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from narrative_engine.domain.database import Database
from narrative_engine.domain.models import (
    TemplateCharacter,
    TemplateCharacterBackground,
)
from narrative_engine.domain.schemas.template_character import (
    TemplateCharacterCreate,
    TemplateCharacterRetrieve,
    TemplateCharacterList,
    TemplateCharacterUpdate,
)
from narrative_engine.domain.schemas.template_character_background import (
    TemplateCharacterBackgroundBase,
)
from narrative_engine.exceptions import InvalidOperationError, ResourceNotFoundError


class TemplateCharacterService:
    """CRUD service for :class:`TemplateCharacter` records."""

    def __init__(self, database: Database):
        """Initialize the service with a database manager.

        Args:
            database: Active :class:`Database` instance.
        """
        self.database = database

    def create(
        self,
        template_narrative_id: int,
        name: str,
        initial_status: str,
    ) -> TemplateCharacterRetrieve:
        """Create and persist a character template without initial backgrounds.

        Follow up with :class:`TemplateCharacterBackgroundService` (e.g., ``create_graph``)
        to attach character backgrounds, transitions, and ``initial_background_id`` before
        creating sessions from the parent template.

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
        data = TemplateCharacterCreate(
            template_narrative_id=template_narrative_id,
            name=name,
            initial_status=initial_status,
        )

        template_character = TemplateCharacter(**data.model_dump())

        with self.database.session() as session:
            session.add(template_character)
            session.flush()

            loaded = session.get(
                TemplateCharacter,
                template_character.id,
                options=[
                    selectinload(TemplateCharacter.character_backgrounds),
                    joinedload(TemplateCharacter.initial_background),
                ],
            )
            assert loaded is not None
            result = TemplateCharacterRetrieve.model_validate(loaded)

        return result

    def create_with_background(
        self,
        template_narrative_id: int,
        name: str,
        initial_background: str,
        initial_status: str,
        initial_background_name: str = "default",
        available_emotions: list[str] | None = None,
    ) -> TemplateCharacterRetrieve:
        """Atomically create a character template along with its initial background state.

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
        data = TemplateCharacterCreate(
            template_narrative_id=template_narrative_id,
            name=name,
            initial_status=initial_status,
        )
        background_data = TemplateCharacterBackgroundBase(
            name=initial_background_name,
            background=initial_background,
            available_emotions=(
                [] if available_emotions is None else list(available_emotions)
            ),
        )

        with self.database.session() as session:
            template_character = TemplateCharacter(**data.model_dump())
            session.add(template_character)
            session.flush()

            background_row = TemplateCharacterBackground(
                template_character_id=template_character.id,
                name=background_data.name,
                background=background_data.background,
                available_emotions=list(background_data.available_emotions),
            )
            session.add(background_row)
            session.flush()

            template_character.initial_background_id = background_row.id
            session.flush()

            session.expire(template_character, ["initial_background", "character_backgrounds"])
            loaded = session.get(
                TemplateCharacter,
                template_character.id,
                options=[
                    selectinload(TemplateCharacter.character_backgrounds),
                    joinedload(TemplateCharacter.initial_background),
                ],
            )
            assert loaded is not None
            result = TemplateCharacterRetrieve.model_validate(loaded)

        return result

    def get(self, resource_id: int) -> TemplateCharacterRetrieve:
        """Fetch a character template by ID with its backgrounds.

        Args:
            resource_id: Primary key of the ``TemplateCharacter``.

        Returns:
            The matching :class:`TemplateCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            template_character = session.get(
                TemplateCharacter,
                resource_id,
                options=[
                    selectinload(TemplateCharacter.character_backgrounds),
                    joinedload(TemplateCharacter.initial_background),
                ],
            )

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            return TemplateCharacterRetrieve.model_validate(
                template_character
            )

    def list(
        self,
        search_term: str | None = None
    ) -> list[TemplateCharacterList]:
        """List character templates ordered by ID.

        Args:
            search_term: Optional substring filter matched against ``name``.

        Returns:
            Ordered list of matching :class:`TemplateCharacterList` summaries.
        """
        statement = select(TemplateCharacter).options(
            joinedload(TemplateCharacter.initial_background)
        )

        if search_term and search_term.strip():
            statement = statement.where(
                TemplateCharacter.name.contains(
                    search_term.strip()
                )
            )

        statement = statement.order_by(TemplateCharacter.id)

        with self.database.session() as session:
            template_characters = session.scalars(statement).all()

            return [
                TemplateCharacterList.model_validate(template_character)
                for template_character in template_characters
            ]

    def update(
        self,
        resource_id: int,
        **kwargs
    ) -> TemplateCharacterRetrieve:
        """Partially update a character template.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to update.
            **kwargs: Fields accepted by :class:`TemplateCharacterUpdate`.

        Returns:
            The updated :class:`TemplateCharacterRetrieve` record.

        Raises:
            ResourceNotFoundError: If the character template or ``initial_background_id`` does not exist.
            InvalidOperationError: If ``initial_background_id`` belongs to another character template.
            pydantic.ValidationError: On unknown keys or invalid values.
        """
        data = TemplateCharacterUpdate(**kwargs)
        update_data = data.model_dump(exclude_unset=True)

        with self.database.session() as session:
            template_character = session.get(
                TemplateCharacter,
                resource_id,
                options=[
                    selectinload(TemplateCharacter.character_backgrounds),
                    joinedload(TemplateCharacter.initial_background),
                ],
            )

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            if "initial_background_id" in update_data:
                new_bg_id = update_data["initial_background_id"]
                target_bg = session.get(TemplateCharacterBackground, new_bg_id)
                if target_bg is None:
                    raise ResourceNotFoundError(
                        resource="TemplateCharacterBackground",
                        resource_id=new_bg_id,
                    )
                if target_bg.template_character_id != template_character.id:
                    raise InvalidOperationError(
                        f"TemplateCharacterBackground id={new_bg_id} does not belong to "
                        f"TemplateCharacter id={template_character.id}."
                    )

            for field, value in update_data.items():
                setattr(template_character, field, value)

            session.flush()
            if "initial_background_id" in update_data:
                session.expire(template_character, ["initial_background"])
                loaded = session.get(
                    TemplateCharacter,
                    resource_id,
                    options=[
                        selectinload(TemplateCharacter.character_backgrounds),
                        joinedload(TemplateCharacter.initial_background),
                    ],
                )
                assert loaded is not None
                template_character = loaded

            return TemplateCharacterRetrieve.model_validate(
                template_character
            )

    def delete(self, resource_id: int) -> None:
        """Delete a character template by ID.

        Args:
            resource_id: Primary key of the ``TemplateCharacter`` to delete.

        Raises:
            ResourceNotFoundError: If ``resource_id`` does not exist.
        """
        with self.database.session() as session:
            template_character = session.get(TemplateCharacter, resource_id)

            if template_character is None:
                raise ResourceNotFoundError(
                    resource="TemplateCharacter",
                    resource_id=resource_id
                )

            session.delete(template_character)