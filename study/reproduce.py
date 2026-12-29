"""Exact effect of counting repeated task rows when evaluating agent policies."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from itertools import product
from pathlib import Path

from evalintegrity.risk import distribution

ROOT = Path(__file__).resolve().parent
SOURCE = "afac5da44f5e147dfce9594f843a7066ab8eb47abf97806a160f60e5de0a8b85"
POLICIES = ("standard", "workflow")
EXAMPLE = ("GPT-4.1", "solo", "oracle")


def load():
    path = ROOT / "tasks.tsv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected input digest")
    scores = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = tuple(row[x] for x in ("agent", "control", "plan", "policy"))
            task = row["task"]
            trials = [int(row[f"trial_{i}"]) for i in range(4)]
            if (
                task in scores[key]
                or set(trials) - {0, 1}
                or sum(trials) != int(row["passed"])
            ):
                raise ValueError("Duplicate or inconsistent trial record")
            scores[key][task] = int(all(trials))
    groups = list(
        product(("GPT-4.1", "o4-mini"), ("shared", "solo"), ("none", "oracle"))
    )
    if set(scores) != {g + (p,) for g in groups for p in POLICIES}:
        raise ValueError("Unexpected comparison grid")
    ids = sorted(next(iter(scores.values())))
    if len(ids) != 114 or any(sorted(results) != ids for results in scores.values()):
        raise ValueError("Unpaired task IDs")
    return {
        g: {t: tuple(scores[g + (p,)][t] for p in POLICIES) for t in ids}
        for g in groups
    }


def totals(scores, order):
    return tuple(sum(scores[t][j] for t in order) for j in range(2))


def selected_order(scores, seed):
    if seed is None:
        return sorted(scores)

    def key(t):
        return hashlib.sha256(f"padding/{seed}/{t}".encode()).digest()

    return sorted(scores, key=key)


def examples(scores, repeat):
    """Take the first strict reversal in a deterministic order search."""
    a, b = totals(scores, list(scores))
    for seed in range(10000):
        order = selected_order(scores, seed)
        x, y = totals(scores, order + order[:repeat])
        if (a - b) * (x - y) < 0:
            return seed, order, (x, y)
    raise ValueError("No witness found")


def table(rows):
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


def outputs():
    panel = load()
    results = []
    for (agent, control, plan), scores in panel.items():
        a, b = totals(scores, list(scores))
        delta = [y - x for x, y in scores.values()]
        n = len(scores)
        for width in (2, 4, 8, 16, 32, 64, 128):
            repeat = (-n) % width
            hist = distribution(delta, repeat)
            total = sum(hist.values())
            flips = sum(count for value, count in hist.items() if value * (b - a) < 0)
            results.append(
                dict(
                    agent=agent,
                    control=control,
                    plan=plan,
                    standard=a,
                    workflow=b,
                    tasks=n,
                    global_batch=width,
                    repeats=repeat,
                    prefix_sets=total,
                    reversed_sets=flips,
                    tied_sets=hist[0],
                    reversal_pct=f"{100 * flips / total:.8f}",
                    tie_pct=f"{100 * hist[0] / total:.8f}",
                    min_gap=min(hist),
                    max_gap=max(hist),
                )
            )
    sample = panel[EXAMPLE]
    seed, order, _ = examples(sample, 14)
    example = [
        dict(
            seed=seed,
            position=i + 1,
            task=t,
            standard=sample[t][0],
            workflow=sample[t][1],
            repeated=int(i < 14),
        )
        for i, t in enumerate(order)
    ]
    return {"sensitivity.csv": table(results), "witness.csv": table(example)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the two output tables"
    )
    args = parser.parse_args()
    for name, data in outputs().items():
        if args.write:
            (ROOT / name).write_bytes(data)
        elif (ROOT / name).read_bytes() != data:
            raise SystemExit(f"Mismatch in {name}")
        print(name, hashlib.sha256(data).hexdigest())
