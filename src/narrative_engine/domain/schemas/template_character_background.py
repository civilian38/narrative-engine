from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from narrative_engine.config import (
    MAX_BACKGROUND_NAME_LENGTH,
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    MAX_CHARACTER_BACKGROUND_LENGTH,
    MAX_EMOTION_LENGTH,
)


def _normalize_name(value: str, *, field_label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_label} must not be empty or blank.")
    if len(stripped) > MAX_BACKGROUND_NAME_LENGTH:
        raise ValueError(
            f"{field_label} must be at most {MAX_BACKGROUND_NAME_LENGTH} characters; "
            f"received {len(stripped)}."
        )
    return stripped


def _normalize_emotion_list(values: list[str]) -> list[str]:
    normalized: list[str] = []
    for item in values:
        stripped = item.strip()
        if not stripped:
            raise ValueError("Emotion markers must not be empty or blank.")
        if len(stripped) > MAX_EMOTION_LENGTH:
            raise ValueError(
                f"Emotion marker must be at most {MAX_EMOTION_LENGTH} characters; "
                f"received {len(stripped)}."
            )
        normalized.append(stripped)
    return list(dict.fromkeys(normalized))


class TemplateCharacterBackgroundBase(BaseModel):
    name: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )
    background: str = Field(
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )
    available_emotions: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _normalize_name(value, field_label="name")

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str]) -> list[str]:
        return _normalize_emotion_list(value)


class TemplateCharacterBackgroundCreate(TemplateCharacterBackgroundBase):
    template_character_id: int = Field(gt=0)


class TemplateCharacterBackgroundUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )
    background: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )
    available_emotions: list[str] | None = None

    @field_validator("name", "background", "available_emotions")
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError("Fields in a template character background update cannot be null.")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_name(value, field_label="name")

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_emotion_list(value)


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
    name: str
    background: str
    available_emotions: list[str] = Field(default_factory=list)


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

    name: str = Field(min_length=1, max_length=MAX_BACKGROUND_NAME_LENGTH)
    background: str = Field(
        min_length=1,
        max_length=MAX_CHARACTER_BACKGROUND_LENGTH,
    )
    available_emotions: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _normalize_name(value, field_label="name")

    @field_validator("available_emotions")
    @classmethod
    def validate_available_emotions(cls, value: list[str]) -> list[str]:
        return _normalize_emotion_list(value)


class TemplateCharacterBackgroundTransitionSpec(BaseModel):
    """Typed directed transition input referencing node names in a batch character graph."""

    model_config = ConfigDict(extra="forbid")

    from_name: str = Field(min_length=1, max_length=MAX_BACKGROUND_NAME_LENGTH)
    to_name: str = Field(min_length=1, max_length=MAX_BACKGROUND_NAME_LENGTH)
    condition: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @field_validator("from_name")
    @classmethod
    def validate_from_name(cls, value: str) -> str:
        return _normalize_name(value, field_label="from_name")

    @field_validator("to_name")
    @classmethod
    def validate_to_name(cls, value: str) -> str:
        return _normalize_name(value, field_label="to_name")

    @model_validator(mode="after")
    def validate_distinct_names(self) -> TemplateCharacterBackgroundTransitionSpec:
        if self.from_name == self.to_name:
            raise ValueError("from_name and to_name must refer to different backgrounds.")
        return self


class TemplateCharacterBackgroundGraphBuilder:
    """Fluent builder for constructing a :class:`TemplateCharacterBackgroundGraphSpec`."""

    def __init__(self) -> None:
        self._backgrounds: list[TemplateCharacterBackgroundNodeSpec] = []
        self._transitions: list[TemplateCharacterBackgroundTransitionSpec] = []
        self._initial_name: str | None = None

    def add_background(
        self,
        name: str,
        background: str,
        *,
        available_emotions: list[str] | None = None,
        is_initial: bool = False,
    ) -> TemplateCharacterBackgroundGraphBuilder:
        """Append a character background node and optionally mark its name as the initial background."""
        node = TemplateCharacterBackgroundNodeSpec(
            name=name,
            background=background,
            available_emotions=[] if available_emotions is None else list(available_emotions),
        )
        self._backgrounds.append(node)
        if is_initial:
            if self._initial_name is not None and self._initial_name != node.name:
                raise ValueError(
                    f"Initial background name is already set to {self._initial_name!r}; "
                    f"cannot also mark {node.name!r} as initial."
                )
            self._initial_name = node.name
        return self

    def add_transition(
        self,
        from_name: str,
        to_name: str,
        condition: str,
    ) -> TemplateCharacterBackgroundGraphBuilder:
        """Append a directed transition between two character background node names."""
        self._transitions.append(
            TemplateCharacterBackgroundTransitionSpec(
                from_name=from_name,
                to_name=to_name,
                condition=condition,
            )
        )
        return self

    def set_initial(self, name: str) -> TemplateCharacterBackgroundGraphBuilder:
        """Designate which node name should become the character's initial background."""
        self._initial_name = _normalize_name(name, field_label="initial_name")
        return self

    def build(self) -> TemplateCharacterBackgroundGraphSpec:
        """Validate and return the immutable character background graph specification."""
        return TemplateCharacterBackgroundGraphSpec(
            backgrounds=list(self._backgrounds),
            transitions=list(self._transitions),
            initial_name=self._initial_name,
        )


class TemplateCharacterBackgroundGraphSpec(BaseModel):
    """Batch creation payload defining multiple character backgrounds and transitions together."""

    model_config = ConfigDict(extra="forbid")

    backgrounds: list[TemplateCharacterBackgroundNodeSpec] = Field(min_length=1)
    transitions: list[TemplateCharacterBackgroundTransitionSpec] = Field(
        default_factory=list
    )
    initial_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )

    @classmethod
    def builder(cls) -> TemplateCharacterBackgroundGraphBuilder:
        """Return a fluent :class:`TemplateCharacterBackgroundGraphBuilder`."""
        return TemplateCharacterBackgroundGraphBuilder()

    @field_validator("initial_name")
    @classmethod
    def validate_initial_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_name(value, field_label="initial_name")

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> TemplateCharacterBackgroundGraphSpec:
        seen_names: set[str] = set()
        for node in self.backgrounds:
            if node.name in seen_names:
                raise ValueError(f"Duplicate background name {node.name!r}.")
            seen_names.add(node.name)

        if self.initial_name is not None and self.initial_name not in seen_names:
            raise ValueError(
                f"initial_name {self.initial_name!r} does not match any background name."
            )

        seen_pairs: set[tuple[str, str]] = set()
        for transition in self.transitions:
            if transition.from_name not in seen_names:
                raise ValueError(
                    f"Transition from_name {transition.from_name!r} does not match any background name."
                )
            if transition.to_name not in seen_names:
                raise ValueError(
                    f"Transition to_name {transition.to_name!r} does not match any background name."
                )
            pair = (transition.from_name, transition.to_name)
            if pair in seen_pairs:
                raise ValueError(
                    f"Duplicate transition from {transition.from_name!r} to {transition.to_name!r}."
                )
            seen_pairs.add(pair)

        return self


class TemplateCharacterBackgroundGraphResult(BaseModel):
    """Result returned after atomically creating a batch of template character backgrounds and transitions."""

    template_character_id: int
    initial_background_id: int | None = None
    background_ids_by_name: dict[str, int] = Field(default_factory=dict)
    backgrounds: list[TemplateCharacterBackgroundRetrieve] = Field(default_factory=list)
    transitions: list[TemplateCharacterBackgroundTransitionList] = Field(default_factory=list)
