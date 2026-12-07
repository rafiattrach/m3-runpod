"""Create the gpt-oss-20b Serverless endpoint described in endpoint.json.

Uses the Runpod REST API v2 (POST https://api.runpod.io/v2/serverless).
Reads RUNPOD_API_KEY from the environment or .env. Prints the endpoint id.

    uv run python deploy/deploy.py            # create it
    uv run python deploy/deploy.py --dry-run  # print the request body only

Creating an endpoint is free; workers bill per second only while running.
With workersMin 0 it scales to zero when idle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

API = "https://api.runpod.io/v2/serverless"
CONFIG = Path(__file__).with_name("endpoint.json")


def request_body(cfg: dict) -> dict:
    """Map endpoint.json onto the REST v2 CreateEndpointRequest schema."""
    return {
        "name": cfg["name"] + os.environ.get("M3RP_NAME_SUFFIX", ""),
        "type": cfg["type"],
        "image": cfg["hub"]["image"],
        "disk": cfg["containerDisk"],
        "env": cfg["env"],
        "gpu": {
            "pools": cfg["gpuIds"],
            "count": cfg["gpuCount"],
            "minCudaVersion": cfg["minCudaVersion"],
        },
        "workers": {
            "min": cfg["workersMin"],
            "max": cfg["workersMax"],
            "idleTimeout": cfg["idleTimeout"],
        },
        "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4},
        "flashboot": cfg["flashboot"],
        "timeout": 600000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the body, send nothing")
    args = parser.parse_args()

    body = request_body(json.loads(CONFIG.read_text()))
    if args.dry_run:
        print(json.dumps(body, indent=2))
        return

    load_dotenv()
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set. Put it in .env or export it.")

    req = urllib.request.Request(
        API,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            endpoint = json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"Runpod API returned {e.code}: {e.read().decode(errors='replace')}")

    eid = endpoint["id"]
    print(eid)
    print(f"Add to .env: M3RP_ENDPOINT_ID={eid}", file=sys.stderr)
    print(f"OpenAI base URL: https://api.runpod.ai/v2/{eid}/openai/v1", file=sys.stderr)


if __name__ == "__main__":
    main()
