"""m3rp: ask MIMIC-IV questions with an open model on Runpod, or run the benchmark."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from .config import load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.command()
def ask(question: str):
    """Ask one question and watch the agent work."""
    from .agent import Agent, m3_tools

    settings = load_settings()

    async def go():
        async with m3_tools(settings) as (client, specs):
            agent = Agent(settings, client, specs)
            console.print(f"[dim]{settings.model} on Runpod endpoint {settings.endpoint_id}[/]\n")
            async for ev in agent.stream(question):
                d = ev.data
                if ev.kind == "tool_call":
                    sql = d["args"].get("sql_query")
                    if sql:
                        console.print(Syntax(sql.strip(), "sql", theme="ansi_dark", word_wrap=True))
                    else:
                        console.print(f"[cyan]{d['name']}[/] {json.dumps(d['args'])}")
                elif ev.kind == "tool_result":
                    text = d["text"]
                    lines = text.splitlines()
                    preview = "\n".join(lines[:12]) + ("\n..." if len(lines) > 12 else "")
                    console.print(f"[dim]{preview}[/]\n")
                elif ev.kind == "answer":
                    console.print(Panel(d["text"], title="answer", border_style="green"))
                    console.print(
                        f"[dim]{d['steps']} steps, {d['tool_calls']} tool calls, "
                        f"{d['seconds']:.1f}s, {d['prompt_tokens'] + d['completion_tokens']} tokens[/]"
                    )

    asyncio.run(go())


@app.command()
def bench(
    out: Path = typer.Option(Path("results/gpt-oss-20b"), help="Where traces and summary go."),
    limit: int = typer.Option(None, help="Only the first N questions."),
    ids: str = typer.Option(None, help="Comma separated question ids."),
    concurrency: int = typer.Option(8, help="Questions in flight at once."),
):
    """Run the EHRSQL benchmark from the M3 paper and grade it."""
    from .bench import run_benchmark

    settings = load_settings()
    id_list = [int(x) for x in ids.split(",")] if ids else None
    summary = asyncio.run(run_benchmark(settings, out, limit, concurrency, id_list))
    console.print_json(data=summary)


@app.command("judge-check")
def judge_check_cmd(
    out: Path = typer.Option(Path("results/judge"), help="Where the agreement report goes."),
    concurrency: int = typer.Option(16),
):
    """Check the LLM judge against the 200 human labels from the M3 paper."""
    from .bench import judge_check

    settings = load_settings()
    console.print_json(data=asyncio.run(judge_check(settings, out, concurrency)))


@app.command()
def web(host: str = "127.0.0.1", port: int = 8000):
    """Start the web demo."""
    from .web import serve

    serve(host, port)


if __name__ == "__main__":
    app()
