"""The agent loop.

The model runs on a Runpod Serverless vLLM endpoint and talks the OpenAI API.
The tools are M3's MCP server, started locally over stdio, so patient data
never leaves the machine. Only the model's SQL and the rows it asks for go
back and forth.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from openai import AsyncOpenAI

from .config import Settings

SYSTEM_PROMPT = """You are a clinical data analyst with read-only access to the MIMIC-IV \
demo database through tools. Answer the user's question from the data.

How to work:
- Look at the schema and the relevant tables before writing SQL. Read table names from the schema tool.
- Treat the current time as 2100-12-31 23:59:00. "This year" means 2100, "last year" 2099, \
and so on.
- Prefer one precise query over many guesses. If a query fails, read the error and fix it.
- Diagnoses and procedures are coded. Look up long_title in the d_icd_* tables to get the code.
- Finish with a short answer that states the result plainly (numbers with units, names \
spelled as in the data). Put the final answer on its own line starting with "Answer:"."""

NUDGE = (
    "Your last message had no usable tool call and no final answer. Either call one of the "
    "tools with valid JSON arguments, or give the final answer on a line starting with 'Answer:'."
)

TOOL_RESULT_LIMIT = 6000


@dataclass
class Event:
    kind: str  # "tool_call" | "tool_result" | "answer" | "error"
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    question: str
    answer: str
    steps: int
    tool_calls: int
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    trace: list[dict[str, Any]]


def _server_transport(settings: Settings) -> StdioTransport:
    env = {**os.environ, "M3_BACKEND": "duckdb", "M3_OAUTH2_ENABLED": "false"}
    if settings.db_path:
        env["M3_DB_PATH"] = settings.db_path
    return StdioTransport(command=sys.executable, args=["-m", "m3.mcp_server"], env=env)


@asynccontextmanager
async def m3_tools(settings: Settings):
    """Start M3's MCP server and yield (client, openai_tool_specs)."""
    client = Client(_server_transport(settings))
    async with client:
        tools = await client.list_tools()
        specs = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": (t.description or "").strip()[:1024],
                    "parameters": getattr(t, "input_schema", None)
                    or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]
        yield client, specs


def _tool_text(result: Any) -> str:
    parts = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    out = "\n".join(parts) or str(getattr(result, "data", "")) or "(empty)"
    # M3 prints the backend and the local file path on every call. The model doesn't
    # need either, and the path shouldn't end up in traces or on screen.
    out = "\n".join(
        ln for ln in out.splitlines() if "Database Path" not in ln and "Current Backend" not in ln
    ).strip()
    if len(out) > TOOL_RESULT_LIMIT:
        out = out[:TOOL_RESULT_LIMIT] + f"\n... (truncated, {len(out)} chars total)"
    return out


class Agent:
    def __init__(self, settings: Settings, mcp: Client, tool_specs: list[dict], max_steps: int = 30):
        self.settings = settings
        self.mcp = mcp
        self.tool_specs = tool_specs
        self.max_steps = max_steps
        self.llm = AsyncOpenAI(
            base_url=settings.base_url, api_key=settings.api_key, timeout=600, max_retries=3
        )

    async def stream(self, question: str) -> AsyncIterator[Event]:
        """Run one question, yielding events as they happen. The last event is the answer."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        usage = {"prompt": 0, "completion": 0}
        calls = 0
        nudges = 0
        t0 = time.perf_counter()
        for step in range(1, self.max_steps + 1):
            resp = await self.llm.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                tools=self.tool_specs,
                tool_choice="auto",
                temperature=0,
                max_tokens=4096,
            )
            if resp.usage:
                usage["prompt"] += resp.usage.prompt_tokens
                usage["completion"] += resp.usage.completion_tokens
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            if not msg.tool_calls and nudges < 2 and "Answer:" not in content:
                # gpt-oss sometimes writes a half-formed tool call as plain text, or stops
                # before answering. Send it back once or twice instead of ending the run.
                nudges += 1
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": NUDGE})
                continue
            if not msg.tool_calls:
                yield Event(
                    "answer",
                    {
                        "text": (msg.content or "").strip(),
                        "steps": step,
                        "tool_calls": calls,
                        "seconds": time.perf_counter() - t0,
                        "prompt_tokens": usage["prompt"],
                        "completion_tokens": usage["completion"],
                    },
                )
                return
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
                }
            )
            for tc in msg.tool_calls:
                calls += 1
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield Event("tool_call", {"name": tc.function.name, "args": args, "step": step})
                try:
                    result = await self.mcp.call_tool(tc.function.name, args, raise_on_error=False)
                    text = _tool_text(result)
                except Exception as e:  # tool errors go back to the model, it can recover
                    text = f"Tool error: {e}"
                yield Event("tool_result", {"name": tc.function.name, "text": text, "step": step})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": text})
        # Out of steps: ask for the best answer from what it has already seen, no more tools.
        messages.append(
            {
                "role": "user",
                "content": "Stop exploring. Give your best final answer now from the results "
                "you already have, on a line starting with 'Answer:'.",
            }
        )
        final = ""
        try:
            resp = await self.llm.chat.completions.create(
                model=self.settings.model, messages=messages, temperature=0, max_tokens=4096
            )
            final = (resp.choices[0].message.content or "").strip()
            if resp.usage:
                usage["prompt"] += resp.usage.prompt_tokens
                usage["completion"] += resp.usage.completion_tokens
        except Exception as e:
            final = f"Answer: (no answer within the step budget, last call failed: {e})"
        yield Event(
            "answer",
            {
                "text": final or "Answer: (no answer within the step budget)",
                "steps": self.max_steps,
                "tool_calls": calls,
                "seconds": time.perf_counter() - t0,
                "prompt_tokens": usage["prompt"],
                "completion_tokens": usage["completion"],
            },
        )

    async def run(self, question: str) -> RunResult:
        trace: list[dict[str, Any]] = []
        async for ev in self.stream(question):
            trace.append({"kind": ev.kind, **ev.data})
            if ev.kind == "answer":
                d = ev.data
                return RunResult(
                    question=question,
                    answer=d["text"],
                    steps=d["steps"],
                    tool_calls=d["tool_calls"],
                    seconds=d["seconds"],
                    prompt_tokens=d["prompt_tokens"],
                    completion_tokens=d["completion_tokens"],
                    trace=trace,
                )
        raise RuntimeError("agent stopped without an answer")
