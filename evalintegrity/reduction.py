"""Verify a reported pair of means against grouped scores and counts."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction

from .audit import Row, number, scored_rows, winner

Scalar = int | float | str | Decimal


@dataclass(frozen=True)
class Estimate:
    means: tuple[float, float]
    winner: str | None


@dataclass(frozen=True)
class ReductionReport:
    scores: tuple[str, str]
    lower_is_better: bool
    groups: int
    empty_groups: int
    total_count: int
    expected_count: int | None
    pooled: Estimate
    unweighted: Estimate
    reported: Estimate
    absolute_errors: tuple[float, float]
    atol: float
    matches_pooled: bool
    matches_unweighted: bool

    @property
    def ok(self):
        return self.matches_pooled and (
            self.expected_count is None or self.total_count == self.expected_count
        )

    @property
    def reversed(self):
        a, b = self.pooled.winner, self.reported.winner
        return a is not None and b is not None and a != b

    def as_dict(self):
        return dict(ok=self.ok, reversed=self.reversed, **asdict(self))


def _size(row, count, index):
    raw = row.get(count)
    try:
        n = number(raw)
    except ValueError:
        n = None
    if isinstance(raw, bool) or n is None or n < 0 or n.denominator != 1:
        raise ValueError(f"row {index}: expected a nonnegative integer count")
    return int(n)


def audit_reduction(
    groups: Iterable[Row],
    *,
    reported: tuple[Scalar, Scalar],
    key: str = "id",
    scores: tuple[str, str] = ("baseline", "candidate"),
    count: str = "count",
    sums: bool = False,
    expected_count: int | None = None,
    lower_is_better: bool = False,
    atol: Scalar = 0,
) -> ReductionReport:
    """Check a pooled mean against two reported values, in score column order.

    Each group has one shared count and two means, or two totals with sums=True.
    Empty groups are valid only with two zero totals. They contribute to neither
    average. An equal-group average is provided as a diagnostic. Neither a change
    of winner nor an incorrect expected_count can pass through the tolerance.
    """
    scores = tuple(scores)
    if not isinstance(count, str) or not count.strip() or count in (key, *scores):
        raise ValueError("choose a distinct count column")
    if expected_count is not None and (
        type(expected_count) is not int or expected_count < 1
    ):
        raise ValueError("expected_count must be a positive integer")
    if not isinstance(reported, (tuple, list)) or len(reported) != 2:
        raise ValueError("expected two reported means")
    observed = tuple(number(x) for x in reported)
    tolerance = number(atol)
    if tolerance < 0:
        raise ValueError("atol must be nonnegative")

    seen = set()
    empty = total = 0
    totals = [Fraction(0), Fraction(0)]
    means = [Fraction(0), Fraction(0)]
    for i, (row, label, pair) in enumerate(scored_rows(groups, key, scores), 1):
        if label in seen:
            raise ValueError(f"row {i}: duplicate group ID")
        seen.add(label)
        n = _size(row, count, i)
        if not n:
            if not sums or any(pair):
                raise ValueError(f"row {i}: empty groups require two zero sums")
            empty += 1
            continue
        total += n
        for j, value in enumerate(pair):
            totals[j] += value if sums else value * n
            means[j] += value / n if sums else value
    if not total:
        raise ValueError("expected at least one nonempty group")

    pooled = tuple(x / total for x in totals)
    unweighted = tuple(x / (len(seen) - empty) for x in means)

    def estimate(pair):
        return Estimate(
            (float(pair[0]), float(pair[1])), winner(pair, scores, lower_is_better)
        )

    def matches(pair):
        # Compare exact decimals before rounding for display.
        return winner(pair, scores, lower_is_better) == winner(
            observed, scores, lower_is_better
        ) and all(abs(x - y) <= tolerance for x, y in zip(pair, observed))

    try:
        errors = tuple(float(abs(x - y)) for x, y in zip(pooled, observed))
    except OverflowError:
        raise ValueError("absolute error exceeds floating-point range") from None

    return ReductionReport(
        scores,
        lower_is_better,
        len(seen),
        empty,
        total,
        expected_count,
        estimate(pooled),
        estimate(unweighted),
        estimate(observed),
        errors,
        float(tolerance),
        matches(pooled),
        matches(unweighted),
    )
