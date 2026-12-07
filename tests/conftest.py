import pytest

ENV_VARS = [
    "RUNPOD_API_KEY",
    "M3RP_ENDPOINT_ID",
    "M3RP_MODEL",
    "M3RP_JUDGE_ENDPOINT_ID",
    "M3RP_JUDGE_MODEL",
]


@pytest.fixture
def clean_env(monkeypatch):
    """Drop settings that a local .env may have loaded, so tests start blank."""
    for name in ENV_VARS + ["M3_DB_PATH"]:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch
