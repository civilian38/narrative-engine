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
    MAX_WORLD_BACKGROUND_LENGTH,
)


def _normalize_key(value: str, *, field_label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_label} must not be empty or blank.")
    if len(stripped) > 100:
        raise ValueError(f"{field_label} must be at most 100 characters; received {len(stripped)}.")
    return stripped


class TemplateNarrativeBackgroundBase(BaseModel):
    background: str = Field(
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )


class TemplateNarrativeBackgroundCreate(TemplateNarrativeBackgroundBase):
    template_narrative_id: int = Field(gt=0)


class TemplateNarrativeBackgroundUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    background: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )

    @field_validator("background")
    @classmethod
    def reject_none(cls, value):
        if value is None:
            raise ValueError("Fields in a template narrative background update cannot be null.")
        return value


class TemplateNarrativeBackgroundTransitionBase(BaseModel):
    from_background_id: int = Field(gt=0)
    to_background_id: int = Field(gt=0)
    condition: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @model_validator(mode="after")
    def validate_distinct_backgrounds(self) -> TemplateNarrativeBackgroundTransitionBase:
        if self.from_background_id == self.to_background_id:
            raise ValueError(
                "from_background_id and to_background_id must refer to different backgrounds."
            )
        return self


class TemplateNarrativeBackgroundTransitionCreate(TemplateNarrativeBackgroundTransitionBase):
    template_narrative_id: int = Field(gt=0)


class TemplateNarrativeBackgroundTransitionUpdate(BaseModel):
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
                "Fields in a template narrative background transition update cannot be null."
            )
        return value


class TemplateNarrativeBackgroundTransitionList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int
    from_background_id: int
    to_background_id: int
    condition: str


class TemplateNarrativeBackgroundTransitionRetrieve(TemplateNarrativeBackgroundTransitionList):
    pass


class TemplateNarrativeBackgroundList(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    template_narrative_id: int
    background: str


class TemplateNarrativeBackgroundRetrieve(TemplateNarrativeBackgroundList):
    outgoing_transitions: list[TemplateNarrativeBackgroundTransitionList] = Field(
        default_factory=list
    )
    incoming_transitions: list[TemplateNarrativeBackgroundTransitionList] = Field(
        default_factory=list
    )


class TemplateNarrativeBackgroundNodeSpec(BaseModel):
    """Typed node input for batch background graph creation."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=100)
    background: str = Field(
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        return _normalize_key(value, field_label="key")


class TemplateNarrativeBackgroundTransitionSpec(BaseModel):
    """Typed directed transition input referencing node keys in a batch graph creation."""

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
    def validate_distinct_keys(self) -> TemplateNarrativeBackgroundTransitionSpec:
        if self.from_key == self.to_key:
            raise ValueError("from_key and to_key must refer to different backgrounds.")
        return self


class TemplateNarrativeBackgroundGraphBuilder:
    """Fluent builder for constructing a :class:`TemplateNarrativeBackgroundGraphSpec`."""

    def __init__(self) -> None:
        self._backgrounds: list[TemplateNarrativeBackgroundNodeSpec] = []
        self._transitions: list[TemplateNarrativeBackgroundTransitionSpec] = []
        self._initial_key: str | None = None

    def add_background(
        self,
        key: str,
        background: str,
        *,
        is_initial: bool = False,
    ) -> TemplateNarrativeBackgroundGraphBuilder:
        """Append a background node and optionally mark its key as the template's initial key."""
        node = TemplateNarrativeBackgroundNodeSpec(key=key, background=background)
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
    ) -> TemplateNarrativeBackgroundGraphBuilder:
        """Append a directed transition between two background node keys."""
        self._transitions.append(
            TemplateNarrativeBackgroundTransitionSpec(
                from_key=from_key,
                to_key=to_key,
                condition=condition,
            )
        )
        return self

    def set_initial(self, key: str) -> TemplateNarrativeBackgroundGraphBuilder:
        """Designate which node key should become ``TemplateNarrative.initial_background_id``."""
        self._initial_key = _normalize_key(key, field_label="initial_key")
        return self

    def build(self) -> TemplateNarrativeBackgroundGraphSpec:
        """Validate and return the immutable graph creation specification."""
        return TemplateNarrativeBackgroundGraphSpec(
            backgrounds=list(self._backgrounds),
            transitions=list(self._transitions),
            initial_key=self._initial_key,
        )


class TemplateNarrativeBackgroundGraphSpec(BaseModel):
    """Batch creation payload defining multiple backgrounds and transitions together."""

    model_config = ConfigDict(extra="forbid")

    backgrounds: list[TemplateNarrativeBackgroundNodeSpec] = Field(min_length=1)
    transitions: list[TemplateNarrativeBackgroundTransitionSpec] = Field(
        default_factory=list
    )
    initial_key: str | None = Field(default=None, min_length=1, max_length=100)

    @classmethod
    def builder(cls) -> TemplateNarrativeBackgroundGraphBuilder:
        """Return a fluent :class:`TemplateNarrativeBackgroundGraphBuilder`."""
        return TemplateNarrativeBackgroundGraphBuilder()

    @field_validator("initial_key")
    @classmethod
    def validate_initial_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_key(value, field_label="initial_key")

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> TemplateNarrativeBackgroundGraphSpec:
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


class TemplateNarrativeBackgroundGraphResult(BaseModel):
    """Result returned after atomically creating a batch of template backgrounds and transitions."""

    template_narrative_id: int
    initial_background_id: int | None = None
    background_ids_by_key: dict[str, int] = Field(default_factory=dict)
    backgrounds: list[TemplateNarrativeBackgroundRetrieve] = Field(default_factory=list)
    transitions: list[TemplateNarrativeBackgroundTransitionList] = Field(default_factory=list)
