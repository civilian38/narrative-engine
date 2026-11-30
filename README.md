# Narrative Engine

`NarrativeEngine` downloads a GGUF model from Hugging Face on first use and
stores the selected file directly under `src/LLMs/`. The next initialization
reuses that file. `src/LLMs/` is intended to contain only one GGUF at a time.

```python
from narrative_engine.engine import NarrativeEngine

engine = NarrativeEngine(
    repo_id="organization/model",
    # Set this when the repository contains more than one GGUF file.
    model_filename="model.Q4_K_M.gguf",
    # Pin a commit hash for reproducible deployments.
    model_revision="<commit-hash>",
)
```

If the repository contains exactly one GGUF, `model_filename` can be omitted.
If it contains multiple GGUF files, select one explicitly to avoid downloading
the wrong or unnecessarily large variant. Public repositories can be downloaded
without authentication. For gated or private repositories, authenticate with a
Hugging Face token in the environment before creating the engine.

When switching models, the package first checks that the selected Hub file is
accessible. It keeps the current model if that check fails. After a successful
check, it deletes the current GGUF and downloads the selected one. Model
availability, deletion, and download events are emitted through the
`narrative_engine.model_download` logger. Configure Python logging in the host
application to send these records to the console or a log file.
