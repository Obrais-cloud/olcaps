#!/usr/bin/env python3
"""olcaps — Ollama model capability scanner.

Detect what each local Ollama model can do: completion, vision, tools,
thinking, embeddings, insert (fill-in-middle), code specialization.
Uses the /api/show capabilities field + heuristics for code detection.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field

import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

OLLAMA_HOST = "http://localhost:11434"

console = Console()

ALL_CAPABILITIES = ["completion", "vision", "tools", "thinking", "embedding", "insert", "code"]

CODE_KEYWORDS = [
    "code", "coder", "codestral", "starcoder", "deepseek-coder",
    "codegemma", "codellama", "codeqwen", "granite-code",
]

# Models known to have reasoning/thinking but may not report it
# if pulled before Ollama added thinking detection. Suggest re-pull.
KNOWN_REASONING_PATTERNS = ["deepseek-r1", "qwq", "r1-distill"]


@dataclass
class ModelCaps:
    """Detected capabilities for a single model."""

    name: str
    family: str
    families: list[str]
    parameter_size: str
    quantization: str
    size_bytes: int
    capabilities: list[str] = field(default_factory=list)
    code: bool = False
    stale_thinking: bool = False  # likely reasoning model but missing thinking cap
    error: str | None = None


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def fetch_models(host: str) -> list[dict]:
    resp = requests.get(f"{host}/api/tags", timeout=10)
    resp.raise_for_status()
    return resp.json().get("models", [])


def show_model(host: str, name: str) -> dict:
    resp = requests.post(f"{host}/api/show", json={"model": name}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def is_code_model(name: str, model_info: dict) -> bool:
    name_lower = name.lower()
    if any(kw in name_lower for kw in CODE_KEYWORDS):
        return True
    basename = model_info.get("general.basename", "").lower()
    return any(kw in basename for kw in CODE_KEYWORDS)


def scan_model(host: str, model: dict) -> ModelCaps:
    name = model["name"]
    details = model.get("details", {})

    caps = ModelCaps(
        name=name,
        family=details.get("family", ""),
        families=details.get("families") or [],
        parameter_size=details.get("parameter_size", ""),
        quantization=details.get("quantization_level", ""),
        size_bytes=model.get("size", 0),
    )

    try:
        info = show_model(host, name)
        caps.capabilities = info.get("capabilities", [])
        caps.code = is_code_model(name, info.get("model_info", {}))

        # Detect stale reasoning models that need re-pull
        if "thinking" not in caps.capabilities:
            name_lower = name.lower()
            if any(p in name_lower for p in KNOWN_REASONING_PATTERNS):
                caps.stale_thinking = True
    except Exception as e:
        caps.error = str(e)

    return caps


def cap_icon(has: bool, stale: bool = False) -> Text:
    if has:
        return Text("YES", style="bold green")
    if stale:
        return Text("?", style="bold yellow")
    return Text("-", style="dim")


def print_table(models: list[ModelCaps], show_all: bool = False):
    table = Table(
        title="Ollama Model Capabilities",
        show_lines=True,
        header_style="bold cyan",
        title_style="bold white",
    )

    table.add_column("Model", style="bold white", min_width=20)
    table.add_column("Family", style="yellow")
    table.add_column("Params", justify="right", style="magenta")
    table.add_column("Quant", style="blue")
    table.add_column("Size", justify="right", style="white")
    table.add_column("Completion", justify="center")
    table.add_column("Vision", justify="center")
    table.add_column("Tools", justify="center")
    table.add_column("Thinking", justify="center")
    table.add_column("Embedding", justify="center")
    table.add_column("Insert", justify="center")
    table.add_column("Code", justify="center")

    for m in sorted(models, key=lambda x: x.name):
        if m.error and not show_all:
            continue

        caps = set(m.capabilities)

        table.add_row(
            m.name,
            m.family,
            m.parameter_size,
            m.quantization,
            human_size(m.size_bytes),
            cap_icon("completion" in caps),
            cap_icon("vision" in caps),
            cap_icon("tools" in caps),
            cap_icon("thinking" in caps, stale=m.stale_thinking),
            cap_icon("embedding" in caps),
            cap_icon("insert" in caps),
            cap_icon(m.code),
        )

    console.print(table)

    # Summary
    total = len(models)
    errored = sum(1 for m in models if m.error)
    all_caps = set()
    for m in models:
        all_caps.update(m.capabilities)
        if m.code:
            all_caps.add("code")

    counts = {}
    for cap in ALL_CAPABILITIES:
        if cap == "code":
            counts[cap] = sum(1 for m in models if m.code)
        else:
            counts[cap] = sum(1 for m in models if cap in m.capabilities)

    summary_parts = [f"[bold]{total}[/] models scanned"]
    if errored:
        summary_parts.append(f"[red]{errored} errors[/]")

    cap_parts = []
    for cap in ALL_CAPABILITIES:
        c = counts[cap]
        if c > 0:
            cap_parts.append(f"[green]{c}[/] {cap}")

    stale_models = [m for m in models if m.stale_thinking]

    console.print()
    body = " | ".join(summary_parts) + "\n" + " | ".join(cap_parts)
    if stale_models:
        names = ", ".join(m.name for m in stale_models)
        body += f"\n\n[yellow]?[/] = likely reasoning model, re-pull to enable: {names}"
    console.print(Panel(body, title="Summary", border_style="cyan"))


def print_detail(m: ModelCaps):
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="bold cyan")
    table.add_column("Value")

    table.add_row("Model", m.name)
    table.add_row("Family", m.family)
    table.add_row("Families", ", ".join(m.families) if m.families else "-")
    table.add_row("Parameters", m.parameter_size)
    table.add_row("Quantization", m.quantization)
    table.add_row("Size", human_size(m.size_bytes))
    table.add_row("API Capabilities", ", ".join(m.capabilities) if m.capabilities else "-")
    table.add_row("Code Specialized", "Yes" if m.code else "No")
    if m.stale_thinking:
        table.add_row(
            "Note",
            "[yellow]Likely reasoning model — re-pull to enable thinking capability[/]",
        )
    if m.error:
        table.add_row("Error", f"[red]{m.error}[/]")

    console.print(Panel(table, title=f"[bold]{m.name}[/]", border_style="cyan"))


def main():
    parser = argparse.ArgumentParser(
        prog="olcaps",
        description="Scan local Ollama models and detect their capabilities.",
    )
    parser.add_argument(
        "--host",
        default=OLLAMA_HOST,
        help=f"Ollama API host (default: {OLLAMA_HOST})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="show_all",
        help="Include models that errored during scan",
    )

    # Capability filters
    filter_group = parser.add_argument_group("capability filters")
    filter_group.add_argument("--vision", action="store_true", help="Only vision models")
    filter_group.add_argument("--tools", action="store_true", help="Only models with tool calling")
    filter_group.add_argument("--thinking", action="store_true", help="Only reasoning models")
    filter_group.add_argument("--embedding", action="store_true", help="Only embedding models")
    filter_group.add_argument("--insert", action="store_true", help="Only fill-in-middle models")
    filter_group.add_argument("--code", action="store_true", help="Only code-specialized models")
    filter_group.add_argument("--completion", action="store_true", help="Only completion models")

    parser.add_argument(
        "model",
        nargs="?",
        help="Show detailed capabilities for a specific model",
    )

    args = parser.parse_args()

    try:
        raw_models = fetch_models(args.host)
    except requests.ConnectionError:
        console.print(f"[red]Cannot connect to Ollama at {args.host}[/]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error fetching models: {e}[/]")
        sys.exit(1)

    if not raw_models:
        console.print("[yellow]No models found.[/]")
        sys.exit(0)

    # Single model detail mode
    if args.model:
        matches = [m for m in raw_models if args.model.lower() in m["name"].lower()]
        if not matches:
            console.print(f"[red]No model matching '{args.model}'[/]")
            sys.exit(1)
        for match in matches:
            result = scan_model(args.host, match)
            if args.json_output:
                print(json.dumps(asdict(result), indent=2))
            else:
                print_detail(result)
        return

    # Scan all models in parallel
    if not args.json_output:
        console.print(f"[dim]Scanning {len(raw_models)} models...[/]")
    models: list[ModelCaps] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(scan_model, args.host, m): m for m in raw_models}
        for future in as_completed(futures):
            models.append(future.result())

    # Apply capability filters
    active_filters = []
    for cap in ALL_CAPABILITIES:
        if getattr(args, cap, False):
            active_filters.append(cap)

    if active_filters:
        filtered = []
        for m in models:
            caps = set(m.capabilities)
            if m.code:
                caps.add("code")
            if all(f in caps for f in active_filters):
                filtered.append(m)
        models = filtered

        if not models:
            console.print(
                f"[yellow]No models match filters: {', '.join(active_filters)}[/]"
            )
            sys.exit(0)

    if args.json_output:
        print(json.dumps([asdict(m) for m in sorted(models, key=lambda x: x.name)], indent=2))
    else:
        print_table(models, show_all=args.show_all)


if __name__ == "__main__":
    main()
