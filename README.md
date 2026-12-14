# Narrative Engine

A Python library for building stateful, character-driven interactive narratives powered by local GGUF language models (`llama-server`) and SQLite persistence.

Developers define reusable world and character templates, instantiate playable sessions from them, and feed user events into the engine. For each turn, `NarrativeEngine` streams structured narration and dialogue from a local LLM, updates the world situation, and derives each involved character's new status, turn memory, and changed opinions toward other characters—committing all state updates atomically for the next turn.

## Key Features

- **Template / Session Separation**: Author reusable worldbuilding blueprints (`TemplateNarrative`, `TemplateCharacter`) and snapshot them into independent playable sessions (`SessionNarrative`, `SessionCharacter`).
- **Real-Time Streamed Story Generation**: `stream_story_creation()` parses and validates JSON narration and dialogue items incrementally as the local LLM generates them, letting host applications render lines immediately.
- **Perspective-Isolated Character Updates**: After generating a turn, each involved character updates their own status, subjective memory of the turn, and directed opinions toward other characters using only information visible from their perspective.
- **Atomic Persistence & Automatic Retries**: Schema and character-ID validation errors trigger automatic retries with feedback. The new story turn, dialogues, updated world situation, and all character changes are committed in a single SQLite transaction—or discarded completely on failure.
- **Managed Local GGUF Models**: Automatically verifies, downloads, caches, and safely switches a single GGUF model from Hugging Face Hub.
- **Localized & Customizable Prompt Packs**: Built-in English (`"en"`, default) and Korean (`"ko"`) prompt packs via `PromptPack` and `PromptBuilder`, with support for injecting custom `PromptPack` instances for additional languages or narrative styles.
- **Ad-Hoc Structured Generation**: Expose `generate_structured_output()` to run schema-constrained local LLM calls against any Pydantic `BaseModel` without persisting to the database.

## Core Concepts & Data Model

Narrative Engine separates static authoring data (**Templates**) from mutable runtime state (**Sessions**):

```text
TemplateNarrative (world_description, initial_situation)
 └── TemplateCharacter (background_description, initial_status)
       │
       │  create_session_narrative() snapshots world & clones characters
       ▼
SessionNarrative (title, world_description, situation, user_note, story_cutoff_index, pre_cutoff_story_summary)
 ├── SessionCharacter (name, background_description, status, memory_cutoff_index, pre_cutoff_memory_summary)
 │    ├── SessionCharacterOpinion (directed: from_character -> to_character)
 │    └── SessionCharacterMemory  (per-character memory of a SessionTurn)
 └── SessionTurn (turn_index, user_input, event_summary)
      └── SessionDialogue (position, kind: Narration | Dialogue, speaker_id)
```

### Important Domain Rules

- **Pairwise Opinions Required Before Generation**: When building story prompts, every `SessionCharacter` in a session expects an outgoing `SessionCharacterOpinion` toward every other character in that same session. Create initial pairwise opinions before calling `stream_story_creation()`, or prompt construction will fail (`InvalidOperationError`, delivered as an `error_fail` stream event).
- **Independent Sessions**: Deleting a `TemplateNarrative` cascades to its `TemplateCharacter` records, while existing `SessionNarrative` records are preserved with `template_narrative_id = None`.
- **History Preservation on Character Deletion**: A `SessionCharacter` referenced as the `speaker_id` of any `SessionDialogue` cannot be deleted directly (`InvalidOperationError`). Delete the referencing dialogues first, or delete the entire `SessionNarrative` (which cascades cleanly to all characters, turns, dialogues, opinions, and memories).
- **Text Length Constraints**: SQLite `CHECK` constraints and Pydantic CRUD schemas enforce global hard upper bounds (aligned with `"en"`), while LLM prompt instructions and structured-output validation enforce per-language limits configured on the active `PromptPack` (with tighter character limits for `"ko"` to balance token density; custom `PromptPack` values are validated against the global DB hard bounds at initialization):
  - World `situation` / `initial_situation`: up to **1,000** chars (`"en"` / DB hard bound), **600** chars (`"ko"` LLM output).
  - Character `status` / `initial_status`: up to **500** chars (`"en"` / DB hard bound), **300** chars (`"ko"` LLM output).
  - Character `memory`: **1–500** chars (`"en"` / DB hard bound), **1–250** chars (`"ko"` LLM output).
  - Turn `event_summary`: up to **400** chars (`"en"` / DB hard bound; `1–400` in `"en"` LLM output, `1–200` in `"ko"` LLM output).
  - Character `opinion`: **1–300** chars (`"en"` / DB hard bound), **1–150** chars (`"ko"` LLM output).
  - Pre-cutoff story summary (`pre_cutoff_story_summary`): up to **1,200** chars (`"en"` / DB hard bound), **700** chars (`"ko"` `PromptPack` limit).
  - Pre-cutoff memory summary (`pre_cutoff_memory_summary`): up to **900** chars (`"en"` / DB hard bound), **500** chars (`"ko"` `PromptPack` limit).

## How Story Generation Works

Calling `stream_story_creation(session_narrative_id, user_input)` schedules a story turn on the background LLM worker (started by `await engine.initialize()`) and yields `StreamQueueItem` events with the following `StreamQueueItemType` values:

1. **`content`** (`StoryContentItem`: `NarrationOutput` or `DialogueOutput`) — Emitted incrementally as each complete narration or dialogue item is parsed and validated from the model stream. These items are **provisional** until a `done` event arrives.
2. **`error_retry`** (`content=None`) — Emitted if the story response failed schema/ID validation and the engine automatically queued a retry with error feedback. Keep consuming the iterator.
3. **`done`** (`SessionTurnRetrieve`) — Terminal success event. Story generation and all involved character updates succeeded, and the entire turn + state update committed atomically to SQLite.
4. **`error_fail`** (`content=None`) — Terminal failure event. Either prompt construction, story generation, a character update, or persistence failed; nothing was committed to the database.

Always consume the async iterator until `done` or `error_fail`, and use `async with NarrativeEngine(...) as engine:` (or call `await engine.close()`) on the same event loop to drain pending tasks and shut down the worker cleanly.

## Prompt Languages & Custom Prompt Packs

Prompt assembly is decoupled from the ORM models into `narrative_engine.prompts` (`PromptPack` and `PromptBuilder`). Configure the language globally when creating `NarrativeEngine`:

- **Built-in languages**: `"en"` (default) and `"ko"`. Regional tags sharing a supported primary language subtag (such as `"en-US"` or `"ko-KR"`) are resolved automatically.
- **Fail-fast validation**: Unsupported language codes or invalid `prompt_pack` values raise `ConfigurationError` immediately before resolving or downloading a GGUF model.
- **Cutoff-aware history & batch-friendly character updates**: When `story_cutoff_index > 0`, turns before the cutoff are replaced by `pre_cutoff_story_summary`. Story creation prompts render all post-cutoff turns verbatim and rely on each character's current `status` and `opinions` (omitting raw memories). Character-update prompts keep the 2 most recent post-cutoff turns verbatim, compress earlier post-cutoff turns into `event_summary` lines, apply `memory_cutoff_index` / `pre_cutoff_memory_summary` to character memories, and place turn-wide shared context before character-specific data to maximize KV-cache prefix reuse.
- **Context-budget & cutoff helpers**: `PromptBuilder` provides tokenizer-backed helpers (`count_*_prompt_tokens`, `estimate_*_projected_tokens`, `find_target_story_cutoff_index`, `find_target_character_memory_cutoff_index`) to measure prompt size against `n_ctx` and compute target compaction cutoffs.
- **Custom languages or styles**: Pass a custom `PromptPack` (for example, derived from `EN_PROMPT_PACK` or `KO_PROMPT_PACK` with `dataclasses.replace`) via `prompt_pack=...` to override the built-in templates:

```python
from dataclasses import replace

from narrative_engine.engine import NarrativeEngine
from narrative_engine.prompts import EN_PROMPT_PACK

# Use a built-in language pack ("en" is the default; use "ko" for Korean)
engine = NarrativeEngine(
    db_path="narrative.db",
    repo_id="unsloth/gemma-4-E4B-it-GGUF",
    model_filename="gemma-4-E4B-it-Q8_0.gguf",
    language="ko",
)

# Or supply a custom PromptPack
custom_pack = replace(EN_PROMPT_PACK, language="en-noir")
custom_engine = NarrativeEngine(
    db_path="narrative.db",
    repo_id="unsloth/gemma-4-E4B-it-GGUF",
    model_filename="gemma-4-E4B-it-Q8_0.gguf",
    prompt_pack=custom_pack,
)
```

## Requirements & Installation

- **Python**: `>= 3.13`
- **Package manager**: [`uv`](https://docs.astral.sh/uv/) (recommended)
- **Inference runtime**: `llama-server` from `llama.cpp` (automatically downloaded and managed via `llama_server_manager.py`, accessed over OpenAI-compatible HTTP API with `openai` / `httpx`; `NarrativeEngine` configures `n_gpu_layers=-1` to offload layers to the GPU when supported)

Clone the repository and install dependencies with `uv`:

```bash
git clone https://github.com/civilian38/narrative-engine.git
cd narrative-engine
uv sync
```

## Quick Start

### 1. Define a World, Start a Session, and Stream a Story Turn

```python
import asyncio

from narrative_engine.domain.schemas.llm_io import StreamQueueItemType
from narrative_engine.engine import NarrativeEngine


async def run() -> None:
    async with NarrativeEngine(
        db_path="narrative.db",  # Or ":memory:" for an ephemeral SQLite DB
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        model_filename="gemma-4-E4B-it-Q8_0.gguf",
        model_revision="main",
        language="en",  # Default: "en" (built-in options: "en", "ko")
    ) as engine:
        # Apply Alembic migrations and start the background LLM worker.
        await engine.initialize()

        # 1. Author reusable templates.
        template = engine.create_template_narrative(
            name="Mist Harbor",
            world_description="A northern port city where magic is fading.",
            initial_situation="The lighthouse has been dark for three days.",
        )
        engine.create_template_character(
            template_narrative_id=template.id,
            name="Mira",
            background_description="A local cartographer tracing lost sea routes.",
            initial_status="Holding an old brass key found beneath the lighthouse.",
        )
        engine.create_template_character(
            template_narrative_id=template.id,
            name="Doyoon",
            background_description="A royal guard investigating harbor smugglers.",
            initial_status="Watching an unmarked ship moored at the pier.",
        )

        # 2. Create a playable session snapshot from the template.
        story = engine.create_session_narrative(template.id)
        mira, doyoon = engine.list_session_characters(session_narrative_id=story.id)

        # 3. Define initial directed opinions between characters in the session.
        engine.create_session_character_opinion(
            session_narrative_id=story.id,
            from_character_id=mira.id,
            to_character_id=doyoon.id,
            opinion="Cautious, yet trustworthy enough to watch my back.",
        )
        engine.create_session_character_opinion(
            session_narrative_id=story.id,
            from_character_id=doyoon.id,
            to_character_id=mira.id,
            opinion="Resourceful, though prone to taking unnecessary risks.",
        )

        # 4. Stream a turn from user input.
        async for event in engine.stream_story_creation(
            session_narrative_id=story.id,
            user_input="Mira tries the brass key on the sealed lighthouse door as footsteps approach.",
        ):
            if event.type == StreamQueueItemType.content:
                print(event.content.model_dump())
            elif event.type == StreamQueueItemType.error_retry:
                print("Validation failed; retrying generation...")
            elif event.type == StreamQueueItemType.done:
                turn = event.content
                print(f"Committed turn #{turn.turn_index} (id={turn.id})")
            elif event.type == StreamQueueItemType.error_fail:
                print("Generation failed; no changes were persisted.")

        # 5. Inspect updated world and character state.
        updated_story = engine.get_session_narrative(story.id)
        updated_mira = engine.get_session_character(mira.id)
        mira_memories = engine.list_session_character_memories_for_character(mira.id)
        print("New situation:", updated_story.situation)
        print("Mira status:", updated_mira.status)
        print("Mira memories:", [m.memory for m in mira_memories])


asyncio.run(run())
```

### 2. Ad-Hoc Structured Output (Without Database Persistence)

```python
import asyncio
from pydantic import BaseModel

from narrative_engine.engine import NarrativeEngine


class SceneSummary(BaseModel):
    mood: str
    key_location: str


async def main() -> None:
    async with NarrativeEngine(
        ":memory:",
        repo_id="unsloth/gemma-4-E4B-it-GGUF",
        model_filename="gemma-4-E4B-it-Q8_0.gguf",
    ) as engine:
        await engine.initialize()
        result = await engine.generate_structured_output(
            user_input="Summarize a tense midnight meeting inside an abandoned lighthouse.",
            response_model=SceneSummary,
            temperature=0.3,
        )
        print(result)


asyncio.run(main())
```

## Model Management (Hugging Face GGUF)

`NarrativeEngine` downloads a GGUF model from Hugging Face on first use and stores the selected file directly under `src/LLMs/` (with active model metadata tracked in `src/.narrative_engine_model.json`). Subsequent initializations reuse that cached file. `src/LLMs/` is intended to hold only one GGUF file at a time.

```python
from narrative_engine.engine import NarrativeEngine

engine = NarrativeEngine(
    repo_id="organization/model",
    # Set this when the repository contains more than one GGUF file.
    model_filename="model.Q4_K_M.gguf",
    # Pin a commit hash for reproducible deployments.
    model_revision="<commit-hash>",
    # Optional runtime overrides (defaults: n_ctx=32768, max_tokens=4096, max_concurrency=4).
    n_ctx=32768,
    max_tokens=4096,
    max_concurrency=4,
)
```

- **Parallel Batch Inference & KV-Cache Sizing**: `max_concurrency` (default `4`) caps concurrent character-update and post-turn summary requests per batch and configures `llama-server` with `-np max_concurrency` and `-c (n_ctx * max_concurrency)` (default `131,072` total context tokens across 4 slots). Lower `max_concurrency` (e.g. `1` or `2`) on memory-constrained GPUs to reduce KV-cache VRAM usage.

- **Selecting a GGUF file**: If the repository contains exactly one `.gguf` file, `model_filename` can be omitted. If it contains multiple GGUF files, specify `model_filename` explicitly to avoid ambiguity.
- **Authentication**: Public repositories download without credentials. For gated or private repositories, configure your Hugging Face token in the environment (e.g. `HF_TOKEN`) before creating `NarrativeEngine`.
- **Safe Model Switching**: When switching to a different model, the engine first performs a dry-run availability check on Hugging Face Hub. If that check fails, the existing local model is kept intact. Only after the remote file is confirmed accessible does it delete the previous GGUF and download the new one.
- **Logging**: Model availability, deletion, and download events are emitted through the `narrative_engine.model_download` logger. Configure Python `logging` in your host application to route these records to the console or a log file.

## API Overview

`NarrativeEngine` is the primary public facade and exposes CRUD operations across all domain resources alongside LLM generation methods:

| Category | Methods |
| --- | --- |
| **Lifecycle** | `await initialize()`, `await close()`, async context manager (`async with NarrativeEngine(...) as engine:`) |
| **Narrative Templates** | `create_template_narrative`, `get_template_narrative`, `list_template_narratives`, `update_template_narrative`, `delete_template_narrative` |
| **Character Templates** | `create_template_character`, `get_template_character`, `list_template_characters`, `update_template_character`, `delete_template_character` |
| **Session Narratives** | `create_session_narrative`, `get_session_narrative`, `list_session_narratives`, `update_session_narrative`, `update_session_narrative_story_compaction`, `delete_session_narrative` |
| **Session Characters** | `create_session_character`, `get_session_character`, `list_session_characters`, `update_session_character`, `update_session_character_memory_compaction`, `delete_session_character` |
| **Character Opinions** | `create_session_character_opinion`, `get_session_character_opinion`, `list_session_character_opinions`, `update_session_character_opinion`, `delete_session_character_opinion` |
| **Character Memories** | `create_session_character_memory`, `get_session_character_memory`, `list_session_character_memories_for_character`, `list_session_character_memories_for_turn`, `update_session_character_memory`, `delete_session_character_memory` |
| **Story Turns** | `create_session_turn`, `get_session_turn`, `list_session_turns`, `update_session_turn`, `delete_session_turn` |
| **Story Dialogues** | `create_session_dialogue`, `get_session_dialogue`, `list_session_dialogues_for_turn`, `list_session_dialogues_for_session_narrative`, `update_session_dialogue`, `delete_session_dialogue` |
| **LLM Generation** | `stream_story_creation()`, `generate_structured_output()` |

### Error Handling

Domain and service errors inherit from `NarrativeEngineError` in `narrative_engine.exceptions`:

- `ResourceNotFoundError` — Requested record ID does not exist.
- `InvalidOperationError` — Operation violates a domain invariant (e.g. duplicate or self-directed opinion, cross-session reference, deleting a character referenced by dialogue, or missing opinions during prompt construction).
- `ExceedMaxRetriesError` — Structured model output failed validation after exhausting the configured retry limit.
- `InvalidModelResponseError` — Model output is malformed or fails validation.
- `ExternalServiceError` / `ConfigurationError` — External service failure or missing configuration.

Schema input violations on create/update methods raise `pydantic.ValidationError`.

## Project Structure

```text
narrative_engine/
├── main.py                                  # End-to-end local-LLM diagnostic example
├── pyproject.toml                           # Package metadata and dependencies
├── src/narrative_engine/
│   ├── engine.py                            # NarrativeEngine public facade
│   ├── config.py                            # Default model paths, language, token & length limits
│   ├── model_download.py                    # Hugging Face GGUF resolution & caching
│   ├── llama_server_manager.py              # llama-server binary discovery & download
│   ├── exceptions.py                        # Domain and service exception hierarchy
│   ├── alembic.ini                          # Alembic migration configuration
│   ├── domain/
│   │   ├── database.py                      # SQLite engine, foreign keys, migrations
│   │   ├── models.py                        # SQLAlchemy ORM models & table constraints
│   │   └── schemas/                         # Pydantic CRUD & LLM I/O schemas
│   ├── prompts/
│   │   ├── base.py                          # Immutable PromptPack schema
│   │   ├── builder.py                       # Localized prompt assembly (PromptBuilder)
│   │   ├── registry.py                      # Language code resolution & PromptPack lookup
│   │   └── locales/                         # Built-in locale packs (en.py, ko.py)
│   ├── services/
│   │   ├── local_model_service.py           # Stream parser, worker queue, llama-server HTTP calls
│   │   ├── llm_service.py                   # Prompt delegation & atomic DB persistence
│   │   └── *_service.py                     # Domain CRUD services
│   └── migrations/                          # Alembic schema migration scripts
└── tests/                                   # Unit tests (CRUD, constraints, error handling, LLM)
```

## Running the Example & Tests

### Run the Diagnostic Example

`main.py` creates an in-memory database, seeds a sample story, characters, prior turns, and pre-cutoff summaries, streams one turn through a local GGUF model, and prints timing metrics, resulting database records, and next-turn prompt token/cutoff diagnostics:

```bash
uv run python main.py
```

### Run the Test Suite

The test suite mocks `llama-server` and model downloads, so it runs quickly without downloading a binary or GGUF file:

```bash
uv run python -m pytest tests/ -v
```

## Planned Features

The database schema, compaction update APIs (`update_session_narrative_story_compaction`, `update_session_character_memory_compaction`), cutoff-aware prompt rendering, per-language summary limits, and `PromptBuilder` token-budgeting / cutoff-search helpers are already implemented. The following automated compaction workflows are planned for upcoming releases (constants are defined in `src/narrative_engine/config.py`):

- **Automated Story & Memory Summarization**: Invoke the local LLM automatically to generate and update `pre_cutoff_story_summary` and `pre_cutoff_memory_summary` when compaction advances cutoffs, preserving at least `STORY_MIN_VERBATIM_TURNS` turns and `CHARACTER_MIN_VERBATIM_MEMORIES` memories.
- **Post-Turn Proactive Compaction & Pre-Generation Fallback**: Check projected `n_ctx` usage automatically after a turn commits (`done`), triggering compaction at `SUMMARY_TRIGGER_CONTEXT_RATIO` (`85%`) down to `SUMMARY_TARGET_CONTEXT_RATIO` (`60%`)—compacting story history first and per-character memories second—with a pre-generation fallback when a large input or manual edit exceeds budget.
- **Multi-Block & Section-Level Budgeting**: Support hierarchical merging of accumulated summary blocks when story or memory summaries exceed `STORY_SUMMARY_MAX_BUDGET_RATIO` (`25%`) / `MEMORY_SUMMARY_MAX_BUDGET_RATIO` (`15%`), plus an independent character-memory section trigger (`MEMORY_SECTION_TRIGGER_RATIO` `30%` → `MEMORY_SECTION_TARGET_RATIO` `20%`).
