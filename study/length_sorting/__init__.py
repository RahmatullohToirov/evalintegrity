"""Replay length sorting on two sets of fixed GPT-2 negative log likelihoods."""

import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import fsum, isfinite
from operator import mul
from pathlib import Path
from random import Random
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
BETA = tuple(f"{i / 1000:.3f}" for i in range(800, 1301, 25))
SEED, DRAWS, BATCH = 31122026, 1000, 16
DIGESTS = {
    "scores.csv": "4d8e36573a5f4e0499183c0d47359ad86ddb119a7d37e5bcf2e7773c68a360fa",
    "recheck.csv": "bd6fcd9ae675e5147ea92198dfc38c41b1eca1222e22ae8fd2e2be297e46ea0b",
}


def _read_panel(name):
    path = ROOT / name
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{name}: scores differ from the recorded inputs")
    counts, rows = [], []
    with path.open(encoding="ascii", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != ["targets", *BETA]:
            raise ValueError(f"{name}: unexpected score columns")
        for line, row in enumerate(reader, 2):
            count = int(row[0])
            scores = tuple(map(float, row[1:]))
            if count < 1 or len(scores) != len(BETA) or not all(
                isfinite(x) and x >= 0 for x in scores
            ):
                raise ValueError(f"{name}:{line}: invalid count or loss")
            counts.append(count)
            rows.append(scores)
    return counts, tuple(zip(*rows, strict=True))


def load_scores():
    """Return target counts and two panels indexed by multiplier, then request."""
    counts, first = _read_panel("scores.csv")
    other, second = _read_panel("recheck.csv")
    if counts != other or (len(counts), sum(counts)) != (5000, 64215):
        raise ValueError("The two passes must cover the same 5,000 requests")
    return counts, first, second


def weights(counts, order, size=BATCH):
    """Weight each loss sum as if its batch mean were repeated per request."""
    n = len(counts)
    if size < 1 or len(order) != n or not n:
        raise ValueError("Expected a positive batch size and a complete order")
    seen = bytearray(n)
    coeff = [0.0] * n
    for start in range(0, n, size):
        batch = order[start : start + size]
        targets = 0
        for i in batch:
            if not 0 <= i < n or seen[i] or counts[i] < 1:
                raise ValueError("Expected each row once with positive target count")
            seen[i] = 1
            targets += counts[i]
        weight = len(batch) / (n * targets)
        for i in batch:
            coeff[i] = weight
    return coeff


class Ranking(NamedTuple):
    winner: int
    signs: tuple[int, ...]
    width: int


def rank(columns, coeff):
    """Minimize mean loss, breaking exact ties by the lower multiplier."""
    if not columns or not coeff or any(len(col) != len(coeff) for col in columns):
        raise ValueError("Each candidate requires one loss sum per request")
    scores = [fsum(map(mul, col, coeff)) for col in columns]
    signs = tuple((x > y) - (x < y) for x, y in combinations(scores, 2))
    return Ranking(min(range(len(scores)), key=scores.__getitem__), signs, len(scores))


def compare(first, second):
    """Return pairs that strictly switch order. A tie cannot be a reversal."""
    pairs = combinations(range(first.width), 2)
    return tuple(
        pair
        for pair, x, y in zip(pairs, first.signs, second.signs, strict=True)
        if x * y < 0
    )


class Summary(NamedTuple):
    file_pairs: tuple[tuple[int, int], ...]
    histogram: Counter
    winners: Counter
    frequencies: Counter
    ties: int


def replay():
    """Check every comparison against the second pass and every saved draw."""
    counts, first, second = load_scores()

    def checked_rank(order):
        coeff = weights(counts, order)
        result = rank(first, coeff)
        if result != rank(second, coeff):
            raise ValueError("Scoring passes disagree on a winner or pairwise order")
        return result

    def paired(order):
        # Each draw keeps its own relative order within tied lengths.
        before = checked_rank(order)
        after = checked_rank(sorted(order, key=counts.__getitem__))
        return before, after, compare(before, after)

    indices = list(range(len(counts)))
    a, b, original = paired(indices)
    if a.winner != 10 or b.winner != 10 or 0 in a.signs or 0 in b.signs:
        raise ValueError("File-order winners or ties differ from the reference")

    rng = Random(SEED)
    histogram, winners, frequencies = Counter(), Counter(), Counter()
    ties = 0
    with (ROOT / "draws.csv").open(encoding="ascii", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != [
            "draw", "beta_shuffled", "beta_sorted", "reversals", "reversed_pairs"
        ]:
            raise ValueError("Unexpected draw columns")
        for draw in range(1, DRAWS + 1):
            order = indices.copy()
            rng.shuffle(order)
            a, b, flips = paired(order)
            expected = [
                str(draw),
                BETA[a.winner],
                BETA[b.winner],
                str(len(flips)),
                " ".join(f"{BETA[i]}/{BETA[j]}" for i, j in flips),
            ]
            if next(reader, None) != expected:
                raise ValueError(f"Draw {draw} differs from the recorded result")
            histogram[len(flips)] += 1
            winners[a.winner, b.winner] += 1
            frequencies.update(flips)
            ties += a.signs.count(0) + b.signs.count(0)
        if next(reader, None) is not None:
            raise ValueError("Extra rows in draws.csv")
    return Summary(original, histogram, winners, frequencies, ties)
