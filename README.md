# olcaps

Capability scanner for Ollama models — detect vision, embeddings, tool calling, code generation, and structured output.

## Install

```bash
pip install -e .
```

## Usage

Scan all local models:

```bash
olcaps
```

Scan a specific model:

```bash
olcaps scan llama3.2
```

Scan only specific capabilities:

```bash
olcaps scan llama3.2 --caps vision,tool_calling
```

JSON output:

```bash
olcaps --json scan
```

List available probes:

```bash
olcaps list
```

## Capabilities Detected

| Probe | What it tests |
|-------|---------------|
| `vision` | Sends a tiny image and checks if the model can process it |
| `embeddings` | Attempts to generate embeddings and reports dimension |
| `tool_calling` | Sends a tool spec and checks if the model returns tool_calls |
| `code` | Asks for a Python function and checks for code patterns |
| `structured_output` | Requests JSON format output and validates parsing |

## Configuration

Set `OLLAMA_HOST` to point to a remote instance:

```bash
export OLLAMA_HOST=http://192.168.1.100:11434
olcaps
```

Or use `--host`:

```bash
olcaps --host http://192.168.1.100:11434
```

## License

MIT
