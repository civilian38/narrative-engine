# Narrative Engine

A Python library for building stateful, character-driven interactive narratives powered by local GGUF language models (`llama-server`) and SQLite persistence.

Developers define reusable world and character templates, instantiate playable sessions from them, and feed user events into the engine. For each turn, `NarrativeEngine` streams structured narration and dialogue from a local LLM, updates the world situation, and derives each involved character's new status, turn memory, and changed opinions toward other characters—committing all state updates atomically for the next turn.

## Key Features

- **Template / Session Separation**: Author reusable worldbuilding blueprints (`TemplateNarrative`, `TemplateCharacter`) and snapshot them into independent playable sessions (`SessionNarrative`, `SessionCharacter`).
- **Real-Time Streamed Story Generation**: `stream_story_creation()` parses and validates the scene backdrop marker and JSON narration/dialogue items incrementally as the local LLM generates them, letting host applications update visuals and render lines immediately.
- **Scene Backdrop & Character Emotion Markers**: Configure optional visual marker lists per background state (`available_backdrops` on narrative backgrounds and `available_emotions` on character backgrounds, up to 30 chars each), with unique state `name` labels (e.g. `"human"`, `"vampire"`). The engine validates selected markers verbatim against the active background's allowed list during streaming, emits `BackdropOutput` (`backdrop`, `background_id`, `background_name`) before story lines and enriches streamed `DialogueOutput` items with `speaker_background_id` / `speaker_background_name`, and persists both latest state (`SessionNarrative.current_backdrop`, `SessionCharacter.current_emotion`) and replayable history (`SessionTurn.backdrop` + `background_id`/`background_name`, `SessionDialogue.emotion` + `speaker_background_id`/`speaker_background_name`).
- **Perspective-Isolated Character Updates**: After generating a turn, each involved character updates their own status, subjective memory of the turn, and directed opinions toward other characters concurrently (up to `max_concurrency`) using only information visible from their perspective.
- **Automatic Context Compaction**: After each turn commits, the worker checks projected `n_ctx` usage and automatically enqueues background story and character-memory summarization tasks when context approaches the trigger threshold (`85%` → `60%`), preserving recent verbatim turns and memories.
- **Atomic Persistence & Automatic Retries**: Schema, character-ID, character-name, and backdrop/emotion marker validation errors trigger automatic retries with feedback. The new story turn, dialogues, backdrop/emotion state, updated world situation, and all character changes are committed in a single SQLite transaction—or discarded completely on failure.
- **Managed Local GGUF Models & `llama-server`**: Automatically verifies, downloads, caches, and safely switches a single GGUF model from Hugging Face Hub, and auto-downloads the matching `llama-server` binary (with NVIDIA CUDA version detection and `cudart` bundling, falling back to Vulkan/CPU/macOS ARM64).
- **Localized & Customizable Prompt Packs**: Built-in English (`"en"`, default) and Korean (`"ko"`) prompt packs via `PromptPack` and `PromptBuilder`, with support for injecting custom `PromptPack` instances for additional languages or narrative styles.
- **Ad-Hoc Structured Generation**: Expose `generate_structured_output()` to run schema-constrained local LLM calls against any Pydantic `BaseModel` without persisting to the database.

## Core Concepts & Data Model

Narrative Engine separates static authoring data (**Templates**) from mutable runtime state (**Sessions**):

```text
TemplateNarrative (initial_background_id, initial_situation)
 ├── TemplateNarrativeBackground (name, background, available_backdrops)
 │    └── TemplateNarrativeBackgroundTransition (from_background_id -> to_background_id, condition)
 └── TemplateCharacter (initial_background_id, initial_status)
       ├── TemplateCharacterBackground (name, background, available_emotions)
       │    └── TemplateCharacterBackgroundTransition (from_background_id -> to_background_id, condition)
       │
       │  create_session_narrative() clones world & character background graphs (with names & marker lists)
       ▼
SessionNarrative (title, background_id, situation, user_note, current_backdrop, story_cutoff_index, pre_cutoff_story_summary)
 ├── SessionNarrativeBackground (name, background, available_backdrops; read-only snapshot)
 │    └── SessionNarrativeBackgroundTransition (read-only snapshot)
 ├── SessionCharacter (name, background_id, status, current_emotion, memory_cutoff_index, pre_cutoff_memory_summary)
 │    ├── SessionCharacterBackground (name, background, available_emotions; read-only snapshot)
 │    │    └── SessionCharacterBackgroundTransition (read-only snapshot)
 │    ├── SessionCharacterOpinion (directed: from_character -> to_character)
 │    └── SessionCharacterMemory  (per-character memory of a SessionTurn)
 └── SessionTurn (turn_index, background_id, background_name, user_input, event_summary, backdrop)
      └── SessionDialogue (position, kind: Narration | Dialogue, speaker_id, speaker_background_id, speaker_background_name, emotion)
```

### Important Domain Rules

- **Pairwise Opinions Required Before Generation**: When building story prompts, every `SessionCharacter` in a session expects an outgoing `SessionCharacterOpinion` toward every other character in that same session. Create initial pairwise opinions before calling `stream_story_creation()`, or prompt construction will fail (`InvalidOperationError`, delivered as an `error_fail` stream event).
- **Independent Sessions**: Deleting a `TemplateNarrative` cascades to its `TemplateNarrativeBackground`, `TemplateNarrativeBackgroundTransition`, `TemplateCharacter`, `TemplateCharacterBackground`, and `TemplateCharacterBackgroundTransition` records, while existing `SessionNarrative` records and their cloned world/character background snapshots are preserved with `template_narrative_id = None`.
- **Dynamic Background Authoring vs. Read-Only Session Snapshots**: Both world backgrounds (`TemplateNarrativeBackground*`) and character backgrounds (`TemplateCharacterBackground*`) are authored as state graphs on Templates (atomically via `create_template_narrative_with_background()` / `create_template_character_with_background()`, or via bare creation followed by `create_template_*_background_graph()` with `TemplateNarrativeBackgroundGraphSpec.builder()` / `TemplateCharacterBackgroundGraphSpec.builder()`). When `create_session_narrative()` runs, the entire world and character background graphs are deep-cloned into read-only `SessionNarrativeBackground*` and `SessionCharacterBackground*` snapshots (`update_session_narrative()` and `update_session_character()` forbid modifying backgrounds). Direct mid-session characters can be added with a single static snapshot (`create_session_character()`) or a full graph (`create_session_character_with_background_graph()`). Every `SessionTurn` records the active world `background_id`, and every `Dialogue` row in `SessionDialogue` records `speaker_background_id`.
- **History Preservation on Character Deletion**: A `SessionCharacter` referenced as the `speaker_id` of any `SessionDialogue` cannot be deleted directly (`InvalidOperationError`). Delete the referencing dialogues first, or delete the entire `SessionNarrative` (which cascades cleanly to all characters, turns, dialogues, opinions, and memories).
- **Strict Character Name-to-ID Validation**: Both story dialogue (`speaker_name` / `speaker_id`) and character opinion updates (`target_character_name` / `target_character_id`) are verified against the session's database character mapping during Pydantic validation and again before persistence, preventing hallucinated characters from reusing existing IDs.
- **Visual Marker Validation (`backdrop` & `emotion`)**: `available_backdrops` (on narrative backgrounds) and `available_emotions` (on character backgrounds) store short visual asset tags (each `<= 30` chars, default `[]`). When the active background's allowed list is empty, the LLM must return `null` (and no `backdrop` stream event is emitted). When non-empty, the LLM must choose an exact marker verbatim from the active narrative background's `available_backdrops` or the speaker's active character background's `available_emotions`; invalid or missing markers fail validation immediately (triggering automatic retry) and are re-verified before DB persistence. `Narration` entries cannot carry an `emotion` (enforced by Pydantic and SQLite `CHECK` constraints). When a character speaks multiple times in one turn, each line keeps its own `SessionDialogue.emotion` while `SessionCharacter.current_emotion` stores the final emotion from that turn.
- **Text Length Constraints**: SQLite `CHECK` constraints and Pydantic CRUD schemas enforce global hard upper bounds (aligned with `"en"`), while LLM prompt instructions and structured-output validation enforce per-language limits configured on the active `PromptPack` (with tighter character limits for `"ko"` to balance token density; custom `PromptPack` values are validated against the global DB hard bounds at initialization):
  - Scene backdrop / character emotion markers (`available_backdrops` items, `current_backdrop`, `SessionTurn.backdrop`, `available_emotions` items, `current_emotion`, `SessionDialogue.emotion`): up to **30** chars (`MAX_BACKDROP_LENGTH` / `MAX_EMOTION_LENGTH`).
  - World background (`TemplateNarrativeBackground.background` / `SessionNarrativeBackground.background`): **1–1,000** chars (`MAX_WORLD_BACKGROUND_LENGTH`); character background (`TemplateCharacterBackground.background` / `SessionCharacterBackground.background`): **1–1,000** chars (`MAX_CHARACTER_BACKGROUND_LENGTH`); transition `condition`: **1–500** chars (`MAX_BACKGROUND_TRANSITION_CONDITION_LENGTH`).
  - World `situation` / `initial_situation`: up to **1,000** chars (`"en"` / DB hard bound), **600** chars (`"ko"` LLM output).
  - Character `status` / `initial_status`: up to **500** chars (`"en"` / DB hard bound), **300** chars (`"ko"` LLM output).
  - Character `memory`: **1–500** chars (`"en"` / DB hard bound), **1–250** chars (`"ko"` LLM output).
  - Turn `event_summary`: up to **400** chars (`"en"` / DB hard bound; `1–400` in `"en"` LLM output, `1–200` in `"ko"` LLM output).
  - Character `opinion`: **1–300** chars (`"en"` / DB hard bound), **1–150** chars (`"ko"` LLM output).
  - Pre-cutoff story summary (`pre_cutoff_story_summary`): up to **1,200** chars (`"en"` / DB hard bound), **700** chars (`"ko"` `PromptPack` limit).
  - Pre-cutoff memory summary (`pre_cutoff_memory_summary`): up to **900** chars (`"en"` / DB hard bound), **500** chars (`"ko"` `PromptPack` limit).

## How Story Generation Works

Calling `stream_story_creation(session_narrative_id, user_input)` schedules a story turn on the background LLM worker (started by `await engine.initialize()`) and yields `StreamQueueItem` events with the following `StreamQueueItemType` values:

1. **`backdrop`** (`BackdropOutput`: `backdrop`, `background_id`, `background_name`) — Emitted first (before `content` items) once the top-level `backdrop` marker is parsed and validated against the active narrative background's `available_backdrops`. Omitted when no `available_backdrops` are configured (`backdrop=None`). Provisional until `done` arrives.
2. **`content`** (`StoryContentItem`: `NarrationOutput` or `DialogueOutput`, with per-line `emotion`, `speaker_background_id`, and `speaker_background_name` on `DialogueOutput`) — Emitted incrementally as each complete narration or dialogue item is parsed and validated from the model stream. These items are **provisional** until a `done` event arrives.
3. **`error_retry`** (`content=None`) — Emitted if the story response failed schema, ID, or backdrop/emotion marker validation and the engine automatically queued a retry with error feedback. Keep consuming the iterator.
4. **`done`** (`SessionTurnRetrieve`) — Terminal success event. Story generation and all involved character updates succeeded, and the entire turn (including `backdrop`, per-dialogue `emotion`, `current_backdrop`, `current_emotion`) + state updates committed atomically to SQLite.
5. **`error_fail`** (`content=None`) — Terminal failure event. Either prompt construction, story generation, a character update, or persistence failed; nothing was committed to the database.

After a turn commits (just before emitting `done`), the worker checks projected next-turn `n_ctx` usage for the session story and involved characters. If projected usage exceeds `SUMMARY_TRIGGER_CONTEXT_RATIO` (`85%`), it enqueues a background `SummaryTask` (with higher priority than new user turns, lower than retries) to compact older turns/memories down toward `SUMMARY_TARGET_CONTEXT_RATIO` (`60%`) while keeping at least `STORY_MIN_VERBATIM_TURNS` (`2`) turns and `CHARACTER_MIN_VERBATIM_MEMORIES` (`3`) memories verbatim. Background summary failures are logged and never roll back an already committed story turn.

Always consume the async iterator until `done` or `error_fail`, and use `async with NarrativeEngine(...) as engine:` (or call `await engine.close()`) on the same event loop to drain pending tasks (including queued background summaries) and shut down the worker cleanly.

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
- **Inference runtime**: `llama-server` from `llama.cpp` (automatically downloaded and managed via `llama_server_manager.py`, accessed over OpenAI-compatible HTTP API with `openai` / `httpx`; `NarrativeEngine` configures `n_gpu_layers=-1` to offload layers to the GPU and auto-selects matching CUDA + `cudart` binaries when an NVIDIA GPU is detected)

Install as a library dependency in another project with `uv`:

```bash
uv add git+https://github.com/civilian38/narrative-engine.git
```

Or clone the repository for local development:

```bash
git clone https://github.com/civilian38/narrative-engine.git
cd narrative-engine
uv sync
```

## Quick Start

### 1. Define a World, Start a Session, and Stream a Story Turn

```python
import asyncio

from narrative_engine import NarrativeEngine, StreamQueueItemType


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

        # 1. Author reusable templates (optional visual markers: <=30 chars each).
        template = engine.create_template_narrative_with_background(
            name="Mist Harbor",
            initial_background="A northern port city where magic is fading.",
            initial_situation="The lighthouse has been dark for three days.",
            available_backdrops=["harbor_pier", "lighthouse_door", "lighthouse_interior"],
        )
        engine.create_template_character_with_background(
            template_narrative_id=template.id,
            name="Mira",
            initial_background="A local cartographer tracing lost sea routes.",
            initial_status="Holding an old brass key found beneath the lighthouse.",
            available_emotions=["neutral", "worried", "surprised", "determined"],
        )
        engine.create_template_character_with_background(
            template_narrative_id=template.id,
            name="Doyoon",
            initial_background="A royal guard investigating harbor smugglers.",
            initial_status="Watching an unmarked ship moored at the pier.",
            available_emotions=["calm", "alert", "stern"],
        )

        # 2. Create a playable session snapshot from the template (clones marker lists too).
        story = engine.create_session_narrative(
            template.id,
            current_backdrop="harbor_pier",
        )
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
            if event.type == StreamQueueItemType.backdrop:
                print("Backdrop:", event.content.backdrop)
            elif event.type == StreamQueueItemType.content:
                print(event.content.model_dump())
            elif event.type == StreamQueueItemType.error_retry:
                print("Validation failed; retrying generation...")
            elif event.type == StreamQueueItemType.done:
                turn = event.content
                print(f"Committed turn #{turn.turn_index} (id={turn.id}, backdrop={turn.backdrop})")
            elif event.type == StreamQueueItemType.error_fail:
                print("Generation failed; no changes were persisted.")

        # 5. Inspect updated world and character state.
        updated_story = engine.get_session_narrative(story.id)
        updated_mira = engine.get_session_character(mira.id)
        mira_memories = engine.list_session_character_memories_for_character(mira.id)
        print("Current backdrop:", updated_story.current_backdrop)
        print("New situation:", updated_story.situation)
        print("Mira emotion:", updated_mira.current_emotion)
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

`NarrativeEngine` resolves and downloads the requested GGUF model from Hugging Face during `await engine.initialize()` and caches it under `~/.narrative_engine/models/<repo>/<revision>/` (configurable via `model_dir=...` or the `NARRATIVE_ENGINE_MODEL_DIR` / `NARRATIVE_ENGINE_CACHE_DIR` environment variables). Multiple projects sharing the default cache directory can safely keep different models side by side without overwriting each other. You can also pass `model_path="/path/to/local.gguf"` directly to use a pre-downloaded GGUF without contacting Hugging Face.

```python
from narrative_engine import NarrativeEngine

engine = NarrativeEngine(
    repo_id="organization/model",
    # Set this when the repository contains more than one GGUF file.
    model_filename="model.Q4_K_M.gguf",
    # Pin a commit hash for reproducible deployments.
    model_revision="<commit-hash>",
    # Optional cache/binary overrides (or pass model_path=... instead of repo_id):
    # model_dir="~/.cache/my_app/models",
    # bin_dir="~/.cache/my_app/bin",
    # llama_server_path="/usr/local/bin/llama-server",
    # Optional runtime overrides (defaults: n_gpu_layers=-1, n_ctx=32768, max_tokens=4096, max_concurrency=4).
    n_gpu_layers=-1,
    n_ctx=32768,
    max_tokens=4096,
    max_concurrency=4,
    # Enable flash attention + q8_0 KV-cache quantization (default: True).
    apply_kv_q8_quantization=True,
)
```

- **Parallel Batch Inference & KV-Cache Sizing**: `max_concurrency` (default `4`) caps concurrent character-update and post-turn summary requests per batch and configures `llama-server` with `-np max_concurrency`, `-c (n_ctx * max_concurrency)`, and `--kv-unified` (default `131,072` shared context tokens across 4 slots). `apply_kv_q8_quantization=True` (default) passes `-fa on -ctk q8_0 -ctv q8_0` to reduce KV-cache VRAM usage; lower `max_concurrency` (e.g. `1` or `2`) on memory-constrained GPUs.
- **Reasoning Mode**: `llama-server` starts with `--reasoning auto`. During single-slot story creation, reasoning is enabled automatically via `chat_template_kwargs={"enable_thinking": True}` with `thinking_budget_tokens` bounded by the remaining unified KV-cache context (up to `max_tokens`) and disabled automatically when no spare context remains. Character updates, compaction summaries, and ad-hoc `generate_structured_output()` calls default to `enable_thinking=False` (and `generate_structured_output()` accepts `enable_thinking=True` per call).

- **Selecting a GGUF file**: If the repository contains exactly one `.gguf` file, `model_filename` can be omitted. If it contains multiple GGUF files, specify `model_filename` explicitly to avoid ambiguity.
- **Authentication**: Public repositories download without credentials. For gated or private repositories, configure your Hugging Face token in the environment (e.g. `HF_TOKEN`) before calling `await engine.initialize()`.
- **Optional Pruning**: By default, previously cached models in `model_dir` are preserved so multiple projects do not interfere with one another. Pass `prune_other_models=True` to remove other cached `.gguf` files after confirming the new remote model is available.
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
├── main.py                                  # End-to-end local-LLM & compaction diagnostic example
├── pyproject.toml                           # Package metadata and dependencies
├── benchmarks/
│   ├── run_benchmark.py                     # Multi-pack performance & DB-reflection benchmark runner
│   └── scenarios/                           # 10 multi-character, multi-turn benchmark scenario packs
├── src/narrative_engine/
│   ├── engine.py                            # NarrativeEngine public facade
│   ├── config.py                            # Default model paths, language, token & length limits
│   ├── model_download.py                    # Hugging Face GGUF resolution & caching
│   ├── llama_server_manager.py              # llama-server binary discovery, CUDA matching & download
│   ├── exceptions.py                        # Domain and service exception hierarchy
│   ├── alembic.ini                          # Alembic migration configuration
│   ├── domain/
│   │   ├── database.py                      # SQLite engine, foreign keys, migrations
│   │   ├── models.py                        # SQLAlchemy ORM models & table constraints
│   │   └── schemas/                         # Pydantic CRUD & LLM I/O schemas
│   ├── prompts/
│   │   ├── base.py                          # Immutable PromptPack schema
│   │   ├── inputs.py                        # Pure, ORM-decoupled prompt input DTOs
│   │   ├── builder.py                       # Localized prompt assembly & context budgeting (PromptBuilder)
│   │   ├── registry.py                      # Language code resolution & PromptPack lookup
│   │   └── locales/                         # Built-in locale packs (en.py, ko.py)
│   ├── services/
│   │   ├── local_model_service.py           # Stream parser, priority worker queue, llama-server HTTP calls
│   │   ├── llm_service.py                   # Prompt snapshots, cutoff search & atomic DB persistence
│   │   └── *_service.py                     # Domain CRUD services
│   └── migrations/                          # Alembic schema migration scripts
└── tests/                                   # Unit tests (CRUD, constraints, error handling, prompts, LLM)
```

## Running the Example, Benchmarks & Tests

### Run the Diagnostic Example

`main.py` creates an in-memory database, seeds a sample story, characters, prior turns, and pre-cutoff summaries, streams one turn through a local GGUF model, triggers and observes background story/memory compaction, and prints timing metrics, resulting database records, and next-turn prompt token/cutoff diagnostics:

```bash
uv run python main.py
```

To preview assembled character-memory summary prompts (normal and `n_ctx`-overflow fallback) without loading a GGUF model:

```bash
uv run python main.py --test-memory-summary
```

### Run the Benchmark Suite

`benchmarks/run_benchmark.py` runs 10 multi-character, multi-turn scenario packs and records prompts, latencies (TTFT, foreground, background compaction), responses, and DB diffs:

```bash
uv run python -m benchmarks.run_benchmark
uv run python benchmarks/run_benchmark.py --packs 01_mist_harbor_noir 02_orbital_station_crisis
uv run python benchmarks/run_benchmark.py --dry-run
```

### Run the Test Suite

The test suite mocks `llama-server` and model downloads, so it runs quickly without downloading a binary or GGUF file:

```bash
uv run python -m pytest tests/ -v
```
