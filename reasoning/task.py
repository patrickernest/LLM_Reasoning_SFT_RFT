"""A synthetic multi-step arithmetic task with an exact verifier.

Problems are generated from templates, so every answer is known and any model output can be
checked automatically. That is what makes rejection sampling possible: sample many reasoning
traces, keep only the ones whose final answer verifies, and train on them.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

ANSWER_RE = re.compile(r"<answer>\s*(-?\d+(?:\.\d+)?)\s*</answer>")


@dataclass
class Problem:
    question: str
    answer: float
    worked: str  # a reference step-by-step solution


TEMPLATES = [
    ("{name} buys {a} boxes with {b} pens each and gives away {c} pens. How many pens are left?",
     lambda a, b, c: a * b - c, "{a} * {b} = {ab}; {ab} - {c} = {ans}"),
    ("A train travels {a} km/h for {b} hours, then {c} km more. How far does it go in total?",
     lambda a, b, c: a * b + c, "{a} * {b} = {ab}; {ab} + {c} = {ans}"),
    ("{name} has {a} stickers and buys {b} packs of {c} stickers. How many stickers now?",
     lambda a, b, c: a + b * c, "{b} * {c} = {bc}; {a} + {bc} = {ans}"),
    ("A shop sells {a} items a day for {b} days and returns {c} of them. Net items sold?",
     lambda a, b, c: a * b - c, "{a} * {b} = {ab}; {ab} - {c} = {ans}"),
]
NAMES = ["Ana", "Ben", "Chen", "Dev", "Ema", "Femi"]


def make_problem(rng: random.Random) -> Problem:
    q, fn, steps = rng.choice(TEMPLATES)
    a, b = rng.randint(2, 30), rng.randint(2, 12)
    c = rng.randint(1, a)
    ans = fn(a, b, c)
    fmt = dict(name=rng.choice(NAMES), a=a, b=b, c=c, ab=a * b, bc=b * c, ans=ans)
    return Problem(q.format(**fmt), float(ans), steps.format(**fmt))


def make_dataset(n: int, seed: int = 0) -> list[Problem]:
    rng = random.Random(seed)
    return [make_problem(rng) for _ in range(n)]


def extract_answer(text: str) -> float | None:
    m = ANSWER_RE.search(text)
    return float(m.group(1)) if m else None


def is_correct(text: str, answer: float, rel_tol: float = 1e-4) -> bool:
    pred = extract_answer(text)
    return pred is not None and abs(pred - answer) <= rel_tol * max(1.0, abs(answer))


def target_text(p: Problem) -> str:
    return f"{p.worked}\n<answer>{p.answer:g}</answer>"
