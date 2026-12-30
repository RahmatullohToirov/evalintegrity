"""Exact ranking counts for two workers that gather repeated scalar losses."""

import csv
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path


def agent_rows():
    """The previous padding witness, expressed as two binary failure losses."""
    with Path(__file__).with_name("witness.csv").open(encoding="utf-8") as f:
        return [
            (row["task"], 1 - int(row["standard"]), 1 - int(row["workflow"]))
            for row in csv.DictReader(f)
        ]


def rank_total(losses, batch):
    """Effective loss total after trimming a two-worker gather of local means.

    Each worker has room for batch observations. Assume complete, contiguous
    local batches padded from the start of a dataset at least one step long.
    """
    if type(batch) is not int or batch < 1 or len(losses) < 2 * batch:
        raise ValueError("expected at least one full step and positive local batch")
    tail = len(losses) % batch
    if not tail:
        return Fraction(sum(losses))
    mixed = sum(losses[-tail:]) + sum(losses[: batch - tail])
    return sum(losses[:-tail]) + Fraction(tail * mixed, batch)


def subsets(categories, size):
    """Sum, remaining category sizes and multiplicity of each selection."""
    plus, minus, zero = categories
    for p in range(min(size, plus) + 1):
        for m in range(max(0, size - p - zero), min(size - p, minus) + 1):
            z = size - p - m
            ways = comb(plus, p) * comb(minus, m) * comb(zero, z)
            yield p - m, (plus - p, minus - m, zero - z), ways


def margin_counts(differences, batch):
    """Count distinct suffix/prefix subset pairs by effective loss difference."""
    categories = Counter(differences)
    n = sum(categories.values())
    if (
        set(categories) - {-1, 0, 1}
        or type(batch) is not int
        or batch < 1
        or n < 2 * batch
    ):
        raise ValueError("expected paired binary losses and at least one full step")
    sizes = (categories[1], categories[-1], categories[0])
    base = categories[1] - categories[-1]
    tail = n % batch
    prefix = (-n) % batch
    # Choose the real suffix first. A repeated prefix can only use other IDs.
    counts = Counter()
    for t, remaining, ways in subsets(sizes, tail):
        for h, _, more in subsets(remaining, prefix):
            margin = base + Fraction(tail * h - prefix * t, batch)
            counts[margin] += ways * more
    return counts


if __name__ == "__main__":
    differences = [a - b for _, a, b in agent_rows()]
    if sum(differences) != -1:
        raise ValueError("Expected Standard to lead by one task")
    for batch in (2, 4, 8, 16):
        counts = margin_counts(differences, batch)
        total = sum(counts.values())
        flips = sum(ways for margin, ways in counts.items() if margin > 0)
        print(
            f"Local batch {batch:2}: reversals {flips}/{total} ({flips / total:.4%}), "
            f"ties {counts[0]}/{total} ({counts[0] / total:.4%})"
        )
