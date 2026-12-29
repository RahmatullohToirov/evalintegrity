"""Exact counts for paired binary outcomes and cyclic prefix padding."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import comb

from .audit import Row, unique


def distribution(deltas, repeats: int):
    """Count prefix subsets by final candidate-minus-baseline score difference.

    Replaying a complete cycle adds the original margin. For long prefixes
    count the smaller excluded suffix and subtract it from a complete cycle.
    """
    categories = Counter(deltas)
    n = sum(categories.values())
    if not n or set(categories) - {-1, 0, 1} or type(repeats) is not int or repeats < 0:
        raise ValueError("expected paired binary differences and nonnegative repeats")
    cycles, r = divmod(repeats, n)
    sign = 1
    if r > n // 2:
        cycles += 1
        r = n - r
        sign = -1
    if r > 512:
        raise ValueError(
            "exact enumeration supports at most 512 rows in the shorter of the partial prefix and its complement"
        )
    base = (cycles + 1) * (categories[1] - categories[-1])
    pos, neg, same = (
        [comb(categories[d], k) for k in range(min(r, categories[d]) + 1)]
        for d in (1, -1, 0)
    )
    counts = Counter()
    for p, cp in enumerate(pos):
        for m in range(max(0, r - p - len(same) + 1), min(len(neg), r - p + 1)):
            counts[base + sign * (p - m)] += cp * neg[m] * same[r - p - m]
    return counts


@dataclass(frozen=True)
class PaddingRisk:
    scores: tuple[str, str]
    tasks: int
    global_batch: int
    repeats: int
    reference_totals: tuple[int, int]
    padded_totals_in_order: tuple[int, int]
    min_margin: int
    max_margin: int
    subsets: int
    reversals: int
    ties: int

    @property
    def reversal_probability(self):
        if self.reference_totals[0] == self.reference_totals[1]:
            return None
        return self.reversals / self.subsets

    @property
    def tie_probability(self):
        return self.ties / self.subsets

    def as_dict(self):
        data = asdict(self)
        # Counts above 2**53 lose precision if consumed as JavaScript numbers.
        for field in ("subsets", "reversals", "ties"):
            data[field] = str(data[field])
        return dict(
            **data,
            reversal_probability=self.reversal_probability,
            tie_probability=self.tie_probability,
        )


def padding_risk(
    reference: Iterable[Row],
    *,
    global_batch: int,
    key: str = "id",
    scores: tuple[str, str] = ("baseline", "candidate"),
) -> PaddingRisk:
    """Model complete batches that fill missing slots by cycling from row zero."""
    if type(global_batch) is not int or global_batch <= 0:
        raise ValueError("global_batch must be a positive integer")
    scores = tuple(scores)
    rows = list(unique(reference, key, scores).values())
    if any(x not in (0, 1) for pair in rows for x in pair):
        raise ValueError("padding risk requires binary scores (0 or 1)")
    n = len(rows)
    repeats = (-n) % global_batch
    full, partial = divmod(repeats, n)

    def totals(items):
        return tuple(sum(int(pair[i]) for pair in items) for i in (0, 1))

    base = totals(rows)
    extra = totals(rows[:partial])
    padded = tuple((1 + full) * x + y for x, y in zip(base, extra))
    counts = distribution((int(b - a) for a, b in rows), repeats)
    reversals = sum(
        k for margin, k in counts.items() if margin * (base[1] - base[0]) < 0
    )
    return PaddingRisk(
        scores,
        n,
        global_batch,
        repeats,
        base,
        padded,
        min(counts),
        max(counts),
        sum(counts.values()),
        reversals,
        counts[0],
    )
