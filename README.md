# olcaps

Ollama model capability scanner. Instantly see what each local model can do: completion, vision, tools, thinking, embeddings, fill-in-middle, and code specialization.

Uses Ollama's `/api/show` capabilities field with heuristics for code detection and stale reasoning model warnings.

## Install

```bash
pip install -e .
```

## Usage

```bash
# Scan all models
olcaps

# Filter by capability
olcaps --vision
olcaps --tools
olcaps --thinking
olcaps --tools --thinking   # combined: models with BOTH

# Detail view for a specific model
olcaps qwen3.5

# JSON output (all models)
olcaps --json

# JSON output (single model)
olcaps qwen3.5 --json

# Custom Ollama host
olcaps --host http://192.168.1.100:11434

# Include errored models in output
olcaps --all
```

## Capabilities Detected

| Capability | Source | Description |
|---|---|---|
| **completion** | API | Text generation |
| **vision** | API | Image understanding (multimodal) |
| **tools** | API | Function/tool calling |
| **thinking** | API | Chain-of-thought reasoning |
| **embedding** | API | Vector embeddings |
| **insert** | API | Fill-in-the-middle code completion |
| **code** | Heuristic | Code-specialized model (name-based detection) |

### Stale Model Detection

Models like `deepseek-r1` and `qwq` are known reasoning models but may not report `thinking` if they were pulled before Ollama added thinking detection. These show `?` in the table with a re-pull suggestion.

## Output Formats

**Table** (default) — Rich terminal table with color-coded capability matrix.

**JSON** (`--json`) — Machine-readable output for scripting and integration with other tools.

## Requirements

- Python 3.11+
- Ollama running locally (or accessible via `--host`)
- `requests`, `rich`
