"""olcaps — Capability scanner for Ollama models.

Probes local Ollama models to detect capabilities:
  vision, embeddings, tool calling, code generation, structured output.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_HOST = "http://localhost:11434"

# 1x1 red PNG pixel for vision probe
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
    b"\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00"
    b"\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
)
_TINY_PNG_B64 = base64.b64encode(_TINY_PNG).decode()

TOOL_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }
]

# Capability definitions: (key, label, emoji for detail view)
CAPABILITIES = [
    ("vision", "Vision"),
    ("embeddings", "Embeddings"),
    ("tool_calling", "Tool Calling"),
    ("code", "Code Gen"),
    ("structured_output", "JSON Output"),
]

console = Console()

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CapResult:
    """Result of probing a single capability."""

    name: str
    supported: bool | None = None  # None = inconclusive
    latency_ms: float = 0.0
    detail: str = ""
    error: str = ""


@dataclass
class ModelCaps:
    """All capability results for one model."""

    model: str
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""
    caps: list[CapResult] = field(default_factory=list)

    @property
    def score(self) -> int:
        return sum(1 for c in self.caps if c.supported is True)

    @property
    def total(self) -> int:
        return len(self.caps)

    def get(self, name: str) -> CapResult | None:
        for c in self.caps:
            if c.name == name:
                return c
        return None


# ---------------------------------------------------------------------------
# Ollama API helpers
# ---------------------------------------------------------------------------


def _host(args: argparse.Namespace) -> str:
    return getattr(args, "host", None) or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)


def _get(host: str, path: str, timeout: float = 10) -> dict:
    r = requests.get(f"{host}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def _post(host: str, path: str, payload: dict, timeout: float = 30) -> dict:
    r = requests.post(f"{host}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _post_stream(host: str, path: str, payload: dict, timeout: float = 30) -> str:
    """POST with stream=False, return assembled content."""
    payload["stream"] = False
    r = requests.post(f"{host}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    # /api/chat returns message.content, /api/generate returns response
    if "message" in data:
        return data["message"].get("content", "")
    return data.get("response", "")


def fetch_models(host: str) -> list[dict]:
    data = _get(host, "/api/tags")
    return data.get("models", [])


def fetch_model_info(host: str, model: str) -> dict:
    return _post(host, "/api/show", {"name": model})


# ---------------------------------------------------------------------------
# Capability probes
# ---------------------------------------------------------------------------


def probe_vision(host: str, model: str) -> CapResult:
    """Send a tiny image and see if the model processes it without error."""
    t0 = time.monotonic()
    try:
        resp = _post_stream(host, "/api/chat", {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "What color is this image? Reply with one word.",
                    "images": [_TINY_PNG_B64],
                }
            ],
        }, timeout=30)
        ms = (time.monotonic() - t0) * 1000
        # If we got a response without error, vision is supported
        return CapResult("vision", True, ms, detail=resp[:80])
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 400:
            return CapResult("vision", False, 0, detail="Model does not support images")
        return CapResult("vision", None, 0, error=str(e))
    except Exception as e:
        return CapResult("vision", None, 0, error=str(e))


def probe_embeddings(host: str, model: str) -> CapResult:
    """Try to generate embeddings."""
    t0 = time.monotonic()
    try:
        r = requests.post(
            f"{host}/api/embed",
            json={"model": model, "input": "test"},
            timeout=15,
        )
        ms = (time.monotonic() - t0) * 1000
        if r.status_code == 200:
            data = r.json()
            embeddings = data.get("embeddings", [])
            if embeddings and len(embeddings[0]) > 0:
                dim = len(embeddings[0])
                return CapResult("embeddings", True, ms, detail=f"dim={dim}")
            return CapResult("embeddings", False, ms, detail="Empty embeddings")
        return CapResult("embeddings", False, ms, detail=f"HTTP {r.status_code}")
    except Exception as e:
        return CapResult("embeddings", None, 0, error=str(e))


def probe_tool_calling(host: str, model: str) -> CapResult:
    """Send a tool-calling prompt and check if the model returns tool_calls."""
    t0 = time.monotonic()
    try:
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"}
            ],
            "tools": TOOL_SPEC,
            "stream": False,
        }
        r = requests.post(f"{host}/api/chat", json=payload, timeout=30)
        ms = (time.monotonic() - t0) * 1000
        if r.status_code != 200:
            return CapResult("tool_calling", False, ms, detail=f"HTTP {r.status_code}")
        data = r.json()
        msg = data.get("message", {})
        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            fn = tool_calls[0].get("function", {}).get("name", "?")
            return CapResult("tool_calling", True, ms, detail=f"called: {fn}")
        # Model responded with text instead of tool call
        content = msg.get("content", "")[:60]
        return CapResult("tool_calling", False, ms, detail=f"text response: {content}")
    except Exception as e:
        return CapResult("tool_calling", None, 0, error=str(e))


def probe_code(host: str, model: str) -> CapResult:
    """Ask for a simple function and check if it returns code."""
    t0 = time.monotonic()
    try:
        resp = _post_stream(host, "/api/chat", {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a Python function that checks if a number is prime. Reply only with code, no explanation.",
                }
            ],
        }, timeout=30)
        ms = (time.monotonic() - t0) * 1000
        has_def = "def " in resp
        has_return = "return " in resp
        if has_def and has_return:
            return CapResult("code", True, ms, detail="contains def + return")
        elif has_def or "```" in resp:
            return CapResult("code", True, ms, detail="contains code block")
        else:
            return CapResult("code", False, ms, detail="no code detected")
    except Exception as e:
        return CapResult("code", None, 0, error=str(e))


def probe_structured_output(host: str, model: str) -> CapResult:
    """Test JSON mode / structured output."""
    t0 = time.monotonic()
    try:
        resp = _post_stream(host, "/api/chat", {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": 'Return a JSON object with keys "name" and "age" for a fictional person.',
                }
            ],
            "format": "json",
        }, timeout=30)
        ms = (time.monotonic() - t0) * 1000
        try:
            parsed = json.loads(resp)
            if isinstance(parsed, dict):
                keys = list(parsed.keys())[:4]
                return CapResult("structured_output", True, ms, detail=f"keys: {keys}")
        except json.JSONDecodeError:
            pass
        return CapResult("structured_output", False, ms, detail="invalid JSON returned")
    except Exception as e:
        return CapResult("structured_output", None, 0, error=str(e))


PROBES = {
    "vision": probe_vision,
    "embeddings": probe_embeddings,
    "tool_calling": probe_tool_calling,
    "code": probe_code,
    "structured_output": probe_structured_output,
}

# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------


def scan_model(host: str, model: str, caps: list[str] | None = None) -> ModelCaps:
    """Probe a single model for all (or selected) capabilities."""
    info = {}
    try:
        info = fetch_model_info(host, model)
    except Exception:
        pass

    details = info.get("details", {})
    mc = ModelCaps(
        model=model,
        family=details.get("family", ""),
        parameter_size=details.get("parameter_size", ""),
        quantization=details.get("quantization_level", ""),
    )

    probe_list = caps or list(PROBES.keys())
    for cap_name in probe_list:
        probe_fn = PROBES.get(cap_name)
        if probe_fn:
            result = probe_fn(host, model)
            mc.caps.append(result)

    return mc


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

_YES = "[bold green]YES[/]"
_NO = "[dim red]no[/]"
_UNK = "[yellow]?[/]"


def _cap_cell(cr: CapResult | None) -> str:
    if cr is None:
        return _UNK
    if cr.supported is True:
        return _YES
    if cr.supported is False:
        return _NO
    return _UNK


def render_table(results: list[ModelCaps]) -> None:
    results.sort(key=lambda m: m.score, reverse=True)
    table = Table(title="Ollama Model Capabilities", show_lines=True)
    table.add_column("Model", style="bold cyan", min_width=20)
    table.add_column("Size", justify="right", style="dim")
    table.add_column("Quant", style="dim")
    for _, label in CAPABILITIES:
        table.add_column(label, justify="center")
    table.add_column("Score", justify="center", style="bold")

    for mc in results:
        row = [mc.model, mc.parameter_size, mc.quantization]
        for cap_key, _ in CAPABILITIES:
            row.append(_cap_cell(mc.get(cap_key)))
        row.append(f"{mc.score}/{mc.total}")
        table.add_row(*row)

    console.print()
    console.print(table)
    console.print()


def render_detail(mc: ModelCaps) -> None:
    lines = []
    lines.append(f"[bold]{mc.model}[/]  family={mc.family}  size={mc.parameter_size}  quant={mc.quantization}")
    lines.append("")
    for cr in mc.caps:
        label = next((l for k, l in CAPABILITIES if k == cr.name), cr.name)
        if cr.supported is True:
            icon = "[green]YES[/]"
        elif cr.supported is False:
            icon = "[red]NO [/]"
        else:
            icon = "[yellow] ? [/]"
        line = f"  {icon}  {label:<16}"
        if cr.latency_ms:
            line += f"  {cr.latency_ms:>7.0f}ms"
        if cr.detail:
            line += f"  [dim]{cr.detail}[/]"
        if cr.error:
            line += f"  [red]{cr.error}[/]"
        lines.append(line)
    console.print(Panel("\n".join(lines), title=f"[bold]Capabilities: {mc.model}[/]", expand=False))


def render_json(results: list[ModelCaps]) -> None:
    output = []
    for mc in results:
        entry = {
            "model": mc.model,
            "family": mc.family,
            "parameter_size": mc.parameter_size,
            "quantization": mc.quantization,
            "score": mc.score,
            "total": mc.total,
            "capabilities": {},
        }
        for cr in mc.caps:
            entry["capabilities"][cr.name] = {
                "supported": cr.supported,
                "latency_ms": round(cr.latency_ms, 1),
                "detail": cr.detail,
                "error": cr.error,
            }
        output.append(entry)
    print(json.dumps(output, indent=2))


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


def cmd_scan(args: argparse.Namespace) -> None:
    host = _host(args)

    # Determine which models to scan
    if args.model:
        model_names = [args.model]
    else:
        try:
            models = fetch_models(host)
        except requests.ConnectionError:
            console.print(f"[red]Cannot connect to Ollama at {host}[/]")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]Error fetching models: {e}[/]")
            sys.exit(1)
        model_names = [m["name"] for m in models]

    if not model_names:
        console.print("[yellow]No models found. Pull some models first.[/]")
        sys.exit(0)

    # Determine which capabilities to probe
    caps = None
    if args.caps:
        caps = [c.strip() for c in args.caps.split(",")]
        invalid = [c for c in caps if c not in PROBES]
        if invalid:
            console.print(f"[red]Unknown capabilities: {', '.join(invalid)}[/]")
            console.print(f"[dim]Available: {', '.join(PROBES.keys())}[/]")
            sys.exit(1)

    results: list[ModelCaps] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        disable=args.json,
    ) as progress:
        for name in model_names:
            task = progress.add_task(f"Probing {name}...", total=None)
            mc = scan_model(host, name, caps)
            results.append(mc)
            progress.update(task, completed=True)

    if args.json:
        render_json(results)
    elif len(results) == 1:
        render_detail(results[0])
    else:
        render_table(results)


def cmd_list(args: argparse.Namespace) -> None:
    console.print("[bold]Available capability probes:[/]\n")
    for key, label in CAPABILITIES:
        console.print(f"  [cyan]{key:<20}[/] {label}")
    console.print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="olcaps",
        description="Capability scanner for Ollama models",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"Ollama host (default: $OLLAMA_HOST or {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    subs = parser.add_subparsers(dest="command")

    # scan (default)
    scan_p = subs.add_parser("scan", help="Scan model capabilities")
    scan_p.add_argument("model", nargs="?", help="Model name (default: all models)")
    scan_p.add_argument(
        "--caps",
        default=None,
        help="Comma-separated capabilities to probe (default: all)",
    )

    # list probes
    subs.add_parser("list", help="List available capability probes")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None or args.command == "scan":
        if args.command is None:
            # Default to scan all
            args.model = None
            args.caps = None
        cmd_scan(args)
    elif args.command == "list":
        cmd_list(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
