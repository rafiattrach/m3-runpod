"""Settings, read from the environment (and a local .env, never committed)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    api_key: str
    endpoint_id: str
    model: str
    judge_endpoint_id: str
    judge_model: str
    db_path: str | None

    @property
    def base_url(self) -> str:
        return f"https://api.runpod.ai/v2/{self.endpoint_id}/openai/v1"

    @property
    def judge_base_url(self) -> str:
        return f"https://api.runpod.ai/v2/{self.judge_endpoint_id}/openai/v1"


def load_settings() -> Settings:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("RUNPOD_API_KEY is not set. Put it in .env or export it.")
    endpoint = os.environ.get("M3RP_ENDPOINT_ID")
    if not endpoint:
        raise SystemExit("M3RP_ENDPOINT_ID is not set. See the README for how to deploy one.")
    db = os.environ.get("M3_DB_PATH")
    if db:
        db = str(Path(db).expanduser().resolve())
    return Settings(
        api_key=key,
        endpoint_id=endpoint,
        model=os.environ.get("M3RP_MODEL", "gpt-oss-20b"),
        judge_endpoint_id=os.environ.get("M3RP_JUDGE_ENDPOINT_ID", endpoint),
        judge_model=os.environ.get("M3RP_JUDGE_MODEL", os.environ.get("M3RP_MODEL", "gpt-oss-20b")),
        db_path=db,
    )
