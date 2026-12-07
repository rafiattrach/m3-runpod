"""Web demo: ask a question, watch the agent's SQL and results stream in.

One M3 MCP session is opened at startup and shared. Requests take turns on it
through a lock, so two people asking at once just queue up.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent import Agent, m3_tools
from .config import load_settings

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
ASSETS_DIR = ROOT / "assets"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    async with AsyncExitStack() as stack:
        client, specs = await stack.enter_async_context(m3_tools(settings))
        app.state.settings = settings
        app.state.agent = Agent(settings, client, specs)
        app.state.tool_count = len(specs)
        app.state.lock = asyncio.Lock()
        yield


app = FastAPI(title="M3 on Runpod", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


def _sse(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps({'kind': kind, **data}, default=str)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request) -> dict:
    s = request.app.state.settings
    return {
        "ok": True,
        "model": s.model,
        "endpoint_id": s.endpoint_id,
        "tools": request.app.state.tool_count,
        "busy": request.app.state.lock.locked(),
    }


@app.get("/api/ask")
async def ask(request: Request, q: str = Query(..., min_length=1, max_length=2000)):
    state = request.app.state

    async def events() -> AsyncIterator[str]:
        if state.lock.locked():
            yield _sse("queued", {"text": "Another question is running. Yours is next."})
        async with state.lock:
            yield _sse("start", {"question": q})
            try:
                async for ev in state.agent.stream(q):
                    if await request.is_disconnected():
                        return
                    yield _sse(ev.kind, ev.data)
            except Exception as e:  # show the failure in the page instead of a dead stream
                yield _sse("error", {"text": f"{type(e).__name__}: {e}"})
            yield _sse("done", {})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    serve()
