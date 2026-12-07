from pathlib import Path

import pytest

from m3_runpod.config import load_settings


def test_missing_key_exits(clean_env):
    clean_env.setenv("M3RP_ENDPOINT_ID", "ep123")
    with pytest.raises(SystemExit, match="RUNPOD_API_KEY"):
        load_settings()


def test_missing_endpoint_exits(clean_env):
    clean_env.setenv("RUNPOD_API_KEY", "test-key")
    with pytest.raises(SystemExit, match="M3RP_ENDPOINT_ID"):
        load_settings()


def test_defaults(clean_env):
    clean_env.setenv("RUNPOD_API_KEY", "test-key")
    clean_env.setenv("M3RP_ENDPOINT_ID", "ep123")
    s = load_settings()
    assert s.model == "gpt-oss-20b"
    assert s.judge_endpoint_id == "ep123"
    assert s.judge_model == "gpt-oss-20b"
    assert s.db_path is None
    assert s.base_url == "https://api.runpod.ai/v2/ep123/openai/v1"
    assert s.judge_base_url == s.base_url


def test_overrides(clean_env):
    clean_env.setenv("RUNPOD_API_KEY", "test-key")
    clean_env.setenv("M3RP_ENDPOINT_ID", "ep123")
    clean_env.setenv("M3RP_MODEL", "other-model")
    clean_env.setenv("M3RP_JUDGE_ENDPOINT_ID", "judge456")
    clean_env.setenv("M3_DB_PATH", "~/data/demo.duckdb")
    s = load_settings()
    assert s.model == "other-model"
    assert s.judge_model == "other-model"
    assert s.judge_base_url == "https://api.runpod.ai/v2/judge456/openai/v1"
    assert s.db_path == str(Path("~/data/demo.duckdb").expanduser())
