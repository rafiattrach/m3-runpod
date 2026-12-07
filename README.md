<p align="center">
  <img src="assets/m3_logo.png" alt="M3" width="180">
</p>

<h1 align="center">M3 on Runpod</h1>

<p align="center">
  <a href="https://github.com/rafiattrach/m3-runpod/actions/workflows/ci.yaml"><img src="https://github.com/rafiattrach/m3-runpod/actions/workflows/ci.yaml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <a href="https://www.runpod.io/product/serverless"><img src="https://img.shields.io/badge/Runpod-Serverless-673ab7" alt="Runpod Serverless"></a>
  <a href="https://huggingface.co/openai/gpt-oss-20b"><img src="https://img.shields.io/badge/model-gpt--oss--20b-black" alt="gpt-oss-20b"></a>
  <a href="https://arxiv.org/abs/2507.01053"><img src="https://img.shields.io/badge/arXiv-2507.01053-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  Ask MIMIC-IV questions in plain English with an open-weight model on Runpod Serverless.<br>
  The patient data never leaves your machine. Only the model runs in the cloud.
</p>

---

[M3](https://github.com/rafiattrach/m3) is an MCP server that lets a language model query MIMIC-IV.
In the [M3 paper](https://arxiv.org/abs/2507.01053) the models ran through desktop chat apps and every
answer was graded by hand. This repo moves the model onto a scale-to-zero vLLM endpoint on Runpod,
wraps M3 in a small agent loop, and reruns the paper's EHRSQL benchmark end to end with an automatic
grader that was itself checked against the paper's human labels.

<p align="center">
  <img src="assets/demo.png" alt="Web demo: question, live SQL trace and answer" width="820">
</p>

## Results

EHRSQL (NAACL 2024 shared task), the same 100 questions and the same database as the M3 paper.

<p align="center">
  <img src="assets/results.svg" alt="EHRSQL accuracy" width="720">
</p>

| Setup | Graded by | Accuracy |
|---|---|---|
| Claude Sonnet 4, desktop client (M3 paper) | humans | 94% |
| gpt-oss-20b, local desktop client (M3 paper) | humans | 93% |
| Claude Sonnet 4, desktop client (M3 paper) | gpt-oss-20b judge | 82% |
| gpt-oss-20b, local desktop client (M3 paper) | gpt-oss-20b judge | 82% |
| **gpt-oss-20b on Runpod Serverless, unattended (this repo)** | gpt-oss-20b judge | **61%** |

The Runpod run answers all 100 questions in 5.4 minutes of wall time with up to three GPU workers, 8.81 tool calls per question on average, and no human in the loop. In the paper a person sat with each conversation in a desktop app.

**The grader.** A model can't be trusted to grade until it has been checked, so `m3rp judge-check`
regrades the 200 hand-labelled answers from the paper. The judge (gpt-oss-20b on the same endpoint)
agrees with the human labels on 88.5% of them, and every disagreement goes the same way: the
judge is stricter than the human graders and never accepted an answer they had rejected. Judge
scores are a lower bound, so the fair comparison is judge against judge, which is what the
chart shows.

The published run is in [`results/published`](results/published): each question, the full tool trace, the answer, the verdict
and the judge's reason.

## How it works

<p align="center">
  <img src="assets/architecture.svg" alt="Architecture" width="820">
</p>

- **Model:** `openai/gpt-oss-20b` on the Runpod Hub [vLLM worker](https://github.com/runpod-workers/worker-vllm),
  one 48 GB GPU, 0 to 2 workers, billed per second while a request runs. Tool calls and reasoning use
  vLLM's gpt-oss parsers. The full config is in [`deploy/endpoint.json`](deploy/endpoint.json).
- **Tools:** M3's own MCP server, started locally over stdio against DuckDB. The model sees schema,
  table and SQL tools and nothing else. Queries are read-only.
- **Agent:** a plain OpenAI tool-calling loop ([`agent.py`](src/m3_runpod/agent.py)), about 200 lines.
  When gpt-oss emits a malformed tool call it gets sent back to fix it, and if it runs out of steps
  it answers from what it has already seen.

## Quickstart

```bash
git clone https://github.com/rafiattrach/m3-runpod && cd m3-runpod
uv sync
uv run python scripts/get_data.py   # EHRSQL's build of the open MIMIC-IV demo, as DuckDB
cp .env.example .env                # add RUNPOD_API_KEY
uv run python deploy/deploy.py      # creates the endpoint, prints M3RP_ENDPOINT_ID for .env
```

Then:

```bash
uv run m3rp ask "How many patients were admitted to the ICU more than once?"
uv run m3rp web                  # demo at http://127.0.0.1:8000
uv run m3rp bench                # full EHRSQL run, about 10 minutes
uv run m3rp judge-check          # grader vs the paper's human labels
uv run python scripts/plot_results.py
```

You can also deploy the endpoint from the console: Hub, vLLM, model `openai/gpt-oss-20b`, then copy the
env from `deploy/endpoint.json`.

## Repo

```
src/m3_runpod/   agent loop, judge, benchmark runner, CLI, web server
web/             the demo page (one HTML file, no build step)
benchmarks/      EHRSQL questions with gold answers, plus the paper's human labels
results/         raw traces and summaries from every run reported here
deploy/          endpoint config and a create script
```

## Team

Rafi Al Attrach, rafiaa@mit.edu

Built at the Runpod booth, NeurIPS 2026 Sydney. M3 itself and the EHRSQL answer sheets come from the
[M3 repo](https://github.com/rafiattrach/m3); everything in this repo was written for the hackathon.

## Citation

```bibtex
@article{attrach2025conversational,
  title   = {Conversational LLMs Simplify Secure Clinical Data Access, Understanding, and Analysis},
  author  = {Attrach, Rafi Al and Moreira, Pedro and Fani, Rajna and Umeton, Renato and Celi, Leo Anthony},
  journal = {arXiv preprint arXiv:2507.01053},
  year    = {2025}
}
```

MIMIC-IV demo: Johnson et al., PhysioNet, Open Data Commons ODbL. EHRSQL 2024: Lee et al., NAACL Clinical NLP shared task.

## License

MIT
