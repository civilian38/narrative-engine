"""Pydantic schemas and graph builder for template narrative backgrounds and transitions."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from narrative_engine.config import (
    MAX_BACKDROP_LENGTH,
    MAX_BACKGROUND_NAME_LENGTH,
    MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    MAX_WORLD_BACKGROUND_LENGTH,
)


def _normalize_name(value: str, *, field_label: str) -> str:
    """Strip and validate a background state name against length bounds.

    Args:
        value: Raw background state name string.
        field_label: Field label used in validation error messages.

    Returns:
        Trimmed non-empty name string.

    Raises:
        ValueError: If blank or longer than ``MAX_BACKGROUND_NAME_LENGTH``.
    """
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_label} must not be empty or blank.")
    if len(stripped) > MAX_BACKGROUND_NAME_LENGTH:
        raise ValueError(
            f"{field_label} must be at most {MAX_BACKGROUND_NAME_LENGTH} characters; "
            f"received {len(stripped)}."
        )
    return stripped


def _normalize_backdrop_list(values: list[str]) -> list[str]:
    """Strip, validate, and deduplicate a list of backdrop marker strings.

    Args:
        values: Raw list of scene backdrop marker strings.

    Returns:
        Deduplicated list of trimmed backdrop markers preserving first-seen order.

    Raises:
        ValueError: If any marker is blank or exceeds ``MAX_BACKDROP_LENGTH``.
    """
    normalized: list[str] = []
    for item in values:
        stripped = item.strip()
        if not stripped:
            raise ValueError("Backdrop markers must not be empty or blank.")
        if len(stripped) > MAX_BACKDROP_LENGTH:
            raise ValueError(
                f"Backdrop marker must be at most {MAX_BACKDROP_LENGTH} characters; "
                f"received {len(stripped)}."
            )
        normalized.append(stripped)
    return list(dict.fromkeys(normalized))


class TemplateNarrativeBackgroundBase(BaseModel):
    name: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )
    background: str = Field(
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )
    available_backdrops: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Trim and validate the background state ``name``.

        Args:
            value: Raw background state name.

        Returns:
            Normalized non-empty name string.
        """
        return _normalize_name(value, field_label="name")

    @field_validator("available_backdrops")
    @classmethod
    def validate_available_backdrops(cls, value: list[str]) -> list[str]:
        """Trim, validate, and deduplicate ``available_backdrops``.

        Args:
            value: Raw list of backdrop markers.

        Returns:
            Normalized list of unique backdrop markers.
        """
        return _normalize_backdrop_list(value)


class TemplateNarrativeBackgroundCreate(TemplateNarrativeBackgroundBase):
    template_narrative_id: int = Field(gt=0)


class TemplateNarrativeBackgroundUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )
    background: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )
    available_backdrops: list[str] | None = None

    @field_validator("name", "background", "available_backdrops")
    @classmethod
    def reject_none(cls, value):
        """Reject explicit ``None`` values for non-nullable background update fields.

        Args:
            value: Field value supplied to the partial update payload.

        Returns:
            The validated non-null value.
        """
        if value is None:
            raise ValueError("Fields in a template narrative background update cannot be null.")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        """Trim and validate an updated background state ``name``.

        Args:
            value: Raw background state name or ``None``.

        Returns:
            Normalized name string, or ``None`` if omitted.
        """
        if value is None:
            return None
        return _normalize_name(value, field_label="name")

    @field_validator("available_backdrops")
    @classmethod
    def validate_available_backdrops(cls, value: list[str] | None) -> list[str] | None:
        """Trim, validate, and deduplicate an updated ``available_backdrops`` list.

        Args:
            value: Raw list of backdrop markers or ``None``.

        Returns:
            Normalized list of unique backdrop markers, or ``None`` if omitted.
        """
        if value is None:
            return None
        return _normalize_backdrop_list(value)


class TemplateNarrativeBackgroundTransitionBase(BaseModel):
    from_background_id: int = Field(gt=0)
    to_background_id: int = Field(gt=0)
    condition: str = Field(
        min_length=1,
        max_length=MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH,
    )

    @model_validator(mode="after")
    def validate_distinct_backgrounds(self) -> TemplateNarrativeBackgroundTransitionBase:
        """Ensure source and destination background IDs are distinct.

        Returns:
            The validated transition model instance.
        """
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
        """Reject explicit ``None`` values for ``condition``.

        Args:
            value: Condition text supplied to the partial update payload.

        Returns:
            The validated non-null condition string.
        """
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
    name: str
    background: str
    available_backdrops: list[str] = Field(default_factory=list)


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

    name: str = Field(min_length=1, max_length=MAX_BACKGROUND_NAME_LENGTH)
    background: str = Field(
        min_length=1,
        max_length=MAX_WORLD_BACKGROUND_LENGTH,
    )
    available_backdrops: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Trim and validate the background state ``name``.

        Args:
            value: Raw background state name.

        Returns:
            Normalized non-empty name string.
        """
        return _normalize_name(value, field_label="name")

    @field_validator("available_backdrops")
    @classmethod
    def validate_available_backdrops(cls, value: list[str]) -> list[str]:
        """Trim, validate, and deduplicate ``available_backdrops``.

        Args:
            value: Raw list of backdrop markers.

        Returns:
            Normalized list of unique backdrop markers.
        """
        return _normalize_backdrop_list(value)


class TemplateNarrativeBackgroundTransitionSpec(BaseModel):
    """Typed directed transition input referencing node names in a batch graph creation."""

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
        """Trim and validate ``from_name``.

        Args:
            value: Raw source background name.

        Returns:
            Normalized non-empty source name.
        """
        return _normalize_name(value, field_label="from_name")

    @field_validator("to_name")
    @classmethod
    def validate_to_name(cls, value: str) -> str:
        """Trim and validate ``to_name``.

        Args:
            value: Raw destination background name.

        Returns:
            Normalized non-empty destination name.
        """
        return _normalize_name(value, field_label="to_name")

    @model_validator(mode="after")
    def validate_distinct_names(self) -> TemplateNarrativeBackgroundTransitionSpec:
        """Ensure ``from_name`` and ``to_name`` refer to different backgrounds.

        Returns:
            The validated transition spec instance.
        """
        if self.from_name == self.to_name:
            raise ValueError("from_name and to_name must refer to different backgrounds.")
        return self


class TemplateNarrativeBackgroundGraphBuilder:
    """Fluent builder for constructing a :class:`TemplateNarrativeBackgroundGraphSpec`."""

    def __init__(self) -> None:
        """Initialize an empty narrative background graph builder."""
        self._backgrounds: list[TemplateNarrativeBackgroundNodeSpec] = []
        self._transitions: list[TemplateNarrativeBackgroundTransitionSpec] = []
        self._initial_name: str | None = None

    def add_background(
        self,
        name: str,
        background: str,
        *,
        available_backdrops: list[str] | None = None,
        is_initial: bool = False,
    ) -> TemplateNarrativeBackgroundGraphBuilder:
        """Append a background node and optionally mark its name as the initial background.

        Args:
            name: Unique background state name (1-100 chars).
            background: World background description (1-1000 chars).
            available_backdrops: Optional list of allowed backdrop markers (each <=30 chars).
            is_initial: When ``True``, marks this node as the graph's initial background.

        Returns:
            This builder instance for method chaining.

        Raises:
            ValueError: If another node was already marked as initial.
            pydantic.ValidationError: If node fields fail validation.
        """
        node = TemplateNarrativeBackgroundNodeSpec(
            name=name,
            background=background,
            available_backdrops=[] if available_backdrops is None else list(available_backdrops),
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
    ) -> TemplateNarrativeBackgroundGraphBuilder:
        """Append a directed transition between two background node names.

        Args:
            from_name: Source background node name.
            to_name: Destination background node name.
            condition: Transition trigger condition (1-500 chars).

        Returns:
            This builder instance for method chaining.
        """
        self._transitions.append(
            TemplateNarrativeBackgroundTransitionSpec(
                from_name=from_name,
                to_name=to_name,
                condition=condition,
            )
        )
        return self

    def set_initial(self, name: str) -> TemplateNarrativeBackgroundGraphBuilder:
        """Designate which node name should become ``TemplateNarrative.initial_background_id``.

        Args:
            name: Name of a background node added to this builder.

        Returns:
            This builder instance for method chaining.
        """
        self._initial_name = _normalize_name(name, field_label="initial_name")
        return self

    def build(self) -> TemplateNarrativeBackgroundGraphSpec:
        """Validate and return the immutable graph creation specification.

        Returns:
            Validated :class:`TemplateNarrativeBackgroundGraphSpec`.

        Raises:
            pydantic.ValidationError: If graph integrity or node/transition checks fail.
        """
        return TemplateNarrativeBackgroundGraphSpec(
            backgrounds=list(self._backgrounds),
            transitions=list(self._transitions),
            initial_name=self._initial_name,
        )


class TemplateNarrativeBackgroundGraphSpec(BaseModel):
    """Batch creation payload defining multiple backgrounds and transitions together."""

    model_config = ConfigDict(extra="forbid")

    backgrounds: list[TemplateNarrativeBackgroundNodeSpec] = Field(min_length=1)
    transitions: list[TemplateNarrativeBackgroundTransitionSpec] = Field(
        default_factory=list
    )
    initial_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BACKGROUND_NAME_LENGTH,
    )

    @classmethod
    def builder(cls) -> TemplateNarrativeBackgroundGraphBuilder:
        """Return a fluent :class:`TemplateNarrativeBackgroundGraphBuilder`.

        Returns:
            Fresh :class:`TemplateNarrativeBackgroundGraphBuilder` instance.
        """
        return TemplateNarrativeBackgroundGraphBuilder()

    @field_validator("initial_name")
    @classmethod
    def validate_initial_name(cls, value: str | None) -> str | None:
        """Trim and validate ``initial_name`` when provided.

        Args:
            value: Raw initial background name or ``None``.

        Returns:
            Normalized name string, or ``None`` if omitted.
        """
        if value is None:
            return None
        return _normalize_name(value, field_label="initial_name")

    @model_validator(mode="after")
    def validate_graph_integrity(self) -> TemplateNarrativeBackgroundGraphSpec:
        """Verify unique node names, valid ``initial_name``, and non-duplicate transition endpoints.

        Returns:
            The validated :class:`TemplateNarrativeBackgroundGraphSpec` instance.
        """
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


class TemplateNarrativeBackgroundGraphResult(BaseModel):
    """Result returned after atomically creating a batch of template backgrounds and transitions."""

    template_narrative_id: int
    initial_background_id: int | None = None
    background_ids_by_name: dict[str, int] = Field(default_factory=dict)
    backgrounds: list[TemplateNarrativeBackgroundRetrieve] = Field(default_factory=list)
    transitions: list[TemplateNarrativeBackgroundTransitionList] = Field(default_factory=list)
