"""Grade an agent answer against the EHRSQL gold answer.

The M3 paper graded by hand. Here a model on the same Runpod endpoint grades
with the same rubric, and `m3rp judge-check` measures how often it agrees with
the paper's human labels before we trust it on new runs.
"""

from __future__ import annotations

import json
import re

from openai import AsyncOpenAI

from .config import Settings

RUBRIC = """You grade answers to clinical database questions from the EHRSQL benchmark.

You get the question, the gold answer (computed by the reference SQL) and a model's answer.
Mark the answer correct if it gives the same result as the gold answer. Be fair, the way a \
clinician reading both would be:
- Ignore formatting, wording, rounding to a sensible precision, units written differently, \
and extra explanation.
- For "top N" lists, the gold answer can contain more than N items because of ties. The \
model's items must all appear in the gold list.
- For yes/no questions, the yes or no has to match.
- If the gold answer is empty or null, the model is correct if it says no such record exists.
- Numbers must match the gold value. Small rounding differences are fine.
- A different number, a wrong item, or no answer is incorrect.

Reply with JSON only: {"correct": true or false, "reason": "<one short sentence>"}"""


class Judge:
    def __init__(self, settings: Settings):
        self.model = settings.judge_model
        self.llm = AsyncOpenAI(
            base_url=settings.judge_base_url, api_key=settings.api_key, timeout=600, max_retries=3
        )

    async def grade(self, question: str, gold: str, answer: str) -> tuple[bool, str]:
        msg = (
            f"Question:\n{question}\n\nGold answer:\n{gold or '(empty)'}\n\n"
            f"Model answer:\n{answer or '(none)'}"
        )
        messages = [{"role": "system", "content": RUBRIC}, {"role": "user", "content": msg}]
        text = ""
        # gpt-oss can spend its whole budget reasoning and return no JSON. Retry instead of
        # counting that as a wrong answer.
        for _ in range(3):
            resp = await self.llm.chat.completions.create(
                model=self.model, messages=messages, temperature=0, max_tokens=8192
            )
            text = resp.choices[0].message.content or ""
            if re.search(r"\{.*\}", text, re.DOTALL):
                break
        return parse_verdict(text)


def parse_verdict(text: str) -> tuple[bool, str]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            return bool(d.get("correct")), str(d.get("reason", ""))
        except json.JSONDecodeError:
            pass
    low = text.lower()
    return ('"correct": true' in low or "correct: true" in low), text.strip()[:200]
