"""Start M3's MCP server over stdio and list its tools. Needs the demo DuckDB file."""

import asyncio
import os
from pathlib import Path

import pytest

from m3_runpod.agent import m3_tools
from m3_runpod.config import Settings

DEFAULT_DB = Path("/Users/rafraf/Documents/code/MIT/m3/m3_data/databases/mimic_iv_demo.duckdb")
DB = Path(os.environ.get("M3_DB_PATH") or DEFAULT_DB).expanduser()

pytestmark = pytest.mark.skipif(not DB.is_file(), reason=f"MIMIC-IV demo DB not found at {DB}")


def _settings() -> Settings:
    return Settings(
        api_key="unused",
        endpoint_id="unused",
        model="gpt-oss-20b",
        judge_endpoint_id="unused",
        judge_model="gpt-oss-20b",
        db_path=str(DB),
    )


def test_server_lists_tools():
    async def go():
        async with m3_tools(_settings()) as (_client, specs):
            return specs

    specs = asyncio.run(asyncio.wait_for(go(), timeout=120))
    assert specs, "M3 exposed no tools"
    for spec in specs:
        assert spec["type"] == "function"
        assert spec["function"]["name"]
        assert isinstance(spec["function"]["parameters"], dict)
