from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from narrative_engine.config import (
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    MAX_CHARACTER_BACKGROUND_LENGTH,
)


def _normalize_key(value: str, *, field_label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_label} must not be empty or blank.")
    if len(stripped) > 100:
        raise ValueError(f"{field_label} must be at most 100 characters; received {len(stripped)}.")
    return stripped


class TemplateCharacterBackgroundBase(BaseModel):
    background: str = Field(
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )


class TemplateCharacterBackgroundCreate(TemplateCharacterBackgroundBase):
    template_character_id: int = Field(gt=0)


class TemplateCharacterBackgroundUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    background: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )

    @field_validator("background")
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError("Fields in a template character background update cannot be null.")
        return value


class TemplateCharacterBackgroundTransitionBase(BaseModel):
    from_background_id: int = Field(gt=0)
    to_background_id: int = Field(gt=0)
    condition: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @model_validator(mode="after")
    def validate_distinct_backgrounds(self) -> TemplateCharacterBackgroundTransitionBase:
        if self.from_background_id == self.to_background_id:
            raise ValueError(
                "from_background_id and to_background_id must refer to different backgrounds."
            )
        return self


class TemplateCharacterBackgroundTransitionCreate(TemplateCharacterBackgroundTransitionBase):
    template_character_id: int = Field(gt=0)


class TemplateCharacterBackgroundTransitionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @field_validator("condition")
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError(
                "Fields in a template character background transition update cannot be null."
            )
        return value


class TemplateCharacterBackgroundTransitionList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_character_id: int
    from_background_id: int
    to_background_id: int
    condition: str


class TemplateCharacterBackgroundTransitionRetrieve(TemplateCharacterBackgroundTransitionList):
    pass


class TemplateCharacterBackgroundList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_character_id: int
    background: str


class TemplateCharacterBackgroundRetrieve(TemplateCharacterBackgroundList):
    outgoing_transitions: list[TemplateCharacterBackgroundTransitionList] = Field(
        default_factory=list
    )
    incoming_transitions: list[TemplateCharacterBackgroundTransitionList] = Field(
        default_factory=list
    )


class TemplateCharacterBackgroundNodeSpec(BaseModel):
    """Typed node input for batch character background graph creation."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=100)
    background: str = Field(
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        return _normalize_key(value, field_label="key")


class TemplateCharacterBackgroundTransitionSpec(BaseModel):
    """Typed directed transition input referencing node keys in a batch character graph."""

    model_config = ConfigDict(extra="forbid")

    from_key: str = Field(min_length=1, max_length=100)
    to_key: str = Field(min_length=1, max_length=100)
    condition: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @field_validator("from_key")
    @classmethod
    def validate_from_key(cls, value: str) -> str:
        return _normalize_key(value, field_label="from_key")

    @field_validator("to_key")
    @classmethod
    def validate_to_key(cls, value: str) -> str:
        return _normalize_key(value, field_label="to_key")

    @model_validator(mode="after")
    def validate_distinct_keys(self) -> TemplateCharacterBackgroundTransitionSpec:
        if self.from_key == self.to_key:
            raise ValueError("from_key and to_key must refer to different backgrounds.")
        return self


class TemplateCharacterBackgroundGraphBuilder:
    """Fluent builder for constructing a :class:`TemplateCharacterBackgroundGraphSpec`."""

    def __init__(self) -> None:
        self._backgrounds: list[TemplateCharacterBackgroundNodeSpec] = []
        self._transitions: list[TemplateCharacterBackgroundTransitionSpec] = []
        self._initial_key: str | None = None

    def add_background(
        self,
        key: str,
        background: str,
        *,
        is_initial: bool = False,
    ) -> TemplateCharacterBackgroundGraphBuilder:
        """Append a character background node and optionally mark its key as the initial key."""
        node = TemplateCharacterBackgroundNodeSpec(key=key, background=background)
        self._backgrounds.append(node)
        if is_initial:
            if self._initial_key is not None and self._initial_key != node.key:
                raise ValueError(
                    f"Initial background key is already set to {self._initial_key!r}; "
                    f"cannot also mark {node.key!r} as initial."
                )
            self._initial_key = node.key
        return self

    def add_transition(
        self,
        from_key: str,
        to_key: str,
        condition: str,
    ) -> TemplateCharacterBackgroundGraphBuilder:
        """Append a directed transition between two character background node keys."""
        self._transitions.append(
            TemplateCharacterBackgroundTransitionSpec(
                from_key=from_key,
                to_key=to_key,
                condition=condition,
            )
        )
        return self

    def set_initial(self, key: str) -> TemplateCharacterBackgroundGraphBuilder:
        """Designate which node key should become the character's initial background."""
        self._initial_key = _normalize_key(key, field_label="initial_key")
        return self

    def build(self) -> TemplateCharacterBackgroundGraphSpec:
        """Validate and return the immutable character background graph specification."""
        return TemplateCharacterBackgroundGraphSpec(
            backgrounds=list(self._backgrounds),
            transitions=list(self._transitions),
            initial_key=self._initial_key,
        )


class TemplateCharacterBackgroundGraphSpec(BaseModel):
    """Batch creation payload defining multiple character backgrounds and transitions together."""

    model_config = ConfigDict(extra="forbid")

    backgrounds: list[TemplateCharacterBackgroundNodeSpec] = Field(min_length=1)
    transitions: list[TemplateCharacterBackgroundTransitionSpec] = Field(
        default_factory=list
    )
    initial_key: str | None = Field(default=None, min_length=1, max_length=100)

    @classmethod
    def builder(cls) -> TemplateCharacterBackgroundGraphBuilder:
        """Return a fluent :class:`TemplateCharacterBackgroundGraphBuilder`."""
        return TemplateCharacterBackgroundGraphBuilder()

    @field_validator("initial_key")
    @classmethod
    def validate_initial_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_key(value, field_label="initial_key")

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> TemplateCharacterBackgroundGraphSpec:
        seen_keys: set[str] = set()
        for node in self.backgrounds:
            if node.key in seen_keys:
                raise ValueError(f"Duplicate background key {node.key!r}.")
            seen_keys.add(node.key)

        if self.initial_key is not None and self.initial_key not in seen_keys:
            raise ValueError(
                f"initial_key {self.initial_key!r} does not match any background key."
            )

        seen_pairs: set[tuple[str, str]] = set()
        for transition in self.transitions:
            if transition.from_key not in seen_keys:
                raise ValueError(
                    f"Transition from_key {transition.from_key!r} does not match any background key."
                )
            if transition.to_key not in seen_keys:
                raise ValueError(
                    f"Transition to_key {transition.to_key!r} does not match any background key."
                )
            pair = (transition.from_key, transition.to_key)
            if pair in seen_pairs:
                raise ValueError(
                    f"Duplicate transition from {transition.from_key!r} to {transition.to_key!r}."
                )
            seen_pairs.add(pair)

        return self


class TemplateCharacterBackgroundGraphResult(BaseModel):
    """Result returned after atomically creating a batch of template character backgrounds and transitions."""

    template_character_id: int
    initial_background_id: int | None = None
    background_ids_by_key: dict[str, int] = Field(default_factory=dict)
    backgrounds: list[TemplateCharacterBackgroundRetrieve] = Field(default_factory=list)
    transitions: list[TemplateCharacterBackgroundTransitionList] = Field(default_factory=list)
