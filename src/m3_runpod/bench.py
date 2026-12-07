"""Run the EHRSQL benchmark from the M3 paper end to end on Runpod."""

from __future__ import annotations

import asyncio
import csv
import json
import time
from pathlib import Path

from openai import APIConnectionError, InternalServerError
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn

from .agent import Agent, m3_tools
from .config import Settings
from .judge import Judge

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "benchmarks" / "ehrsql" / "questions.csv"
HUMAN_LABELS = ROOT / "benchmarks" / "ehrsql" / "m3_paper_human_labels.csv"


def load_questions(limit: int | None = None, ids: list[int] | None = None) -> list[dict]:
    rows = list(csv.DictReader(QUESTIONS.open(encoding="utf-8")))
    if ids:
        rows = [r for r in rows if int(r["id"]) in ids]
    return rows[:limit] if limit else rows


async def run_benchmark(
    settings: Settings, out_dir: Path, limit: int | None, concurrency: int, ids: list[int] | None
) -> dict:
    questions = load_questions(limit, ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = out_dir / "traces.jsonl"
    done: dict[int, dict] = {}
    if traces.exists():  # resume: skip questions already answered and graded
        for line in traces.read_text().splitlines():
            r = json.loads(line)
            done[int(r["id"])] = r
    todo = [q for q in questions if int(q["id"]) not in done]

    judge = Judge(settings)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    t0 = time.perf_counter()

    async with m3_tools(settings) as (client, specs):
        agent = Agent(settings, client, specs)

        async def one(q: dict, progress, task):
            async with sem:
                try:
                    for attempt in range(3):  # network hiccups (502, dropped connection)
                        try:
                            res = await agent.run(q["question"])
                            break
                        except (APIConnectionError, InternalServerError):
                            if attempt == 2:
                                raise
                            await asyncio.sleep(5 * (attempt + 1))
                    ok, why = await judge.grade(q["question"], q["gold_answer"], res.answer)
                    row = {
                        "id": int(q["id"]),
                        "question": q["question"],
                        "gold_answer": q["gold_answer"],
                        "answer": res.answer,
                        "correct": ok,
                        "judge_reason": why,
                        "steps": res.steps,
                        "tool_calls": res.tool_calls,
                        "seconds": round(res.seconds, 2),
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "trace": res.trace,
                    }
                except Exception as e:
                    row = {
                        "id": int(q["id"]),
                        "question": q["question"],
                        "gold_answer": q["gold_answer"],
                        "answer": "",
                        "correct": False,
                        "judge_reason": f"run failed: {type(e).__name__}: {e}",
                        "error": True,
                    }
                async with lock:
                    with traces.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    done[row["id"]] = row
                progress.advance(task)

        with Progress(
            "[bold]EHRSQL[/]", BarColumn(), MofNCompleteColumn(), TimeElapsedColumn()
        ) as progress:
            task = progress.add_task("run", total=len(questions), completed=len(questions) - len(todo))
            await asyncio.gather(*(one(q, progress, task) for q in todo))

    rows = [done[int(q["id"])] for q in questions if int(q["id"]) in done]
    summary = summarize(rows, settings)
    summary["wall_seconds_this_run"] = round(time.perf_counter() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(rows: list[dict], settings: Settings) -> dict:
    ok = [r for r in rows if not r.get("error")]
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    secs = sorted(r["seconds"] for r in ok)
    return {
        "model": settings.model,
        "judge_model": settings.judge_model,
        "questions": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "errors": n - len(ok),
        "median_seconds": secs[len(secs) // 2] if secs else None,
        "mean_tool_calls": round(sum(r["tool_calls"] for r in ok) / len(ok), 2) if ok else None,
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in ok),
        "total_completion_tokens": sum(r["completion_tokens"] for r in ok),
    }


async def judge_check(settings: Settings, out_dir: Path, concurrency: int) -> dict:
    """Grade the paper's 200 human-labelled answers and measure agreement."""
    gold = {int(r["id"]): r for r in csv.DictReader(QUESTIONS.open(encoding="utf-8"))}
    labels = list(csv.DictReader(HUMAN_LABELS.open(encoding="utf-8")))
    judge = Judge(settings)
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            q = gold[int(r["id"])]
            ok, why = await judge.grade(q["question"], q["gold_answer"], r["answer"])
            return {**r, "judge_correct": ok, "judge_reason": why}

    out = await asyncio.gather(*(one(r) for r in labels))
    agree = sum(1 for r in out if (r["human_correct"] == "1") == r["judge_correct"])
    by_model = {}
    for name in sorted({r["model"] for r in out}):
        sub = [r for r in out if r["model"] == name]
        by_model[name] = {
            "human_accuracy": round(sum(r["human_correct"] == "1" for r in sub) / len(sub), 4),
            "judge_accuracy": round(sum(r["judge_correct"] for r in sub) / len(sub), 4),
            "agreement": round(
                sum((r["human_correct"] == "1") == r["judge_correct"] for r in sub) / len(sub), 4
            ),
        }
    res = {
        "judge_model": settings.judge_model,
        "labels": len(out),
        "agreement": round(agree / len(out), 4),
        "by_model": by_model,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "judge_check.json").write_text(json.dumps(res, indent=2))
    with (out_dir / "judge_check.jsonl").open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return res
