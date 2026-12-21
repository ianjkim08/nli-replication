"""Regenerate the comparison table from saved predictions."""

import json
from pathlib import Path
from math import sqrt


def rows(key):
    return json.loads(Path(f"results/{key}.json").read_text())


def wilson(hits, n):
    z = 1.96
    p = hits / n
    center = p + z * z / (2 * n)
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [(center + s * half) / (1 + z * z / n) for s in (-1, 1)]


def counts(values):
    return " / ".join(str(values.count(i)) for i in range(3))


print(
    "| Configuration | Correct | Accuracy | 95% Wilson interval | Predicted E / N / C |"
)
print("|---|---:|---:|---:|---:|")
for key, display in [
    ("bowman", "Bowman LSTM"),
    ("prompted", "SmolLM2 prompted"),
    ("tuned", "SmolLM2 final block tuned"),
]:
    data = rows(key)
    n = len(data)
    hits = sum(y == p for _, y, p in data)
    lo, hi = wilson(hits, n)
    print(
        f"| {display} | {hits}/{n} | {hits/n:.1%} | {lo:.1%}–{hi:.1%} | {counts([p for _,y,p in data])} |"
    )
print(
    "\nGold E / N / C counts were "
    + counts([y for _, y, p in data])
    + ". Intervals are approximate and treat pairs as independent. They do not capture variation across training seeds or prompts."
)
