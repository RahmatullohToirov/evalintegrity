"""Compare one reference row per observation with a possibly padded gather."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

Row = Mapping[str, Any]


def number(value: Any) -> Fraction:
    """Read finite decimal scores. Bound exponents before exact conversion."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if not isinstance(value, (float, int, str, Decimal)):
        raise ValueError("expected a decimal score")
    try:
        x = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid score") from None
    if not x.is_finite() or not -308 <= x.adjusted() <= 307:
        raise ValueError(
            "expected a finite score in decimal exponent range -308 to 307"
        )
    return Fraction(x)


def scored_rows(rows: Iterable[Row], key: str, scores: tuple[str, str]):
    """Validate shared fields while retaining any extra columns for the caller."""
    if not key or len(scores) != 2 or not all(scores) or len({key, *scores}) != 3:
        raise ValueError("choose one ID and two distinct score columns")
    for i, row in enumerate(rows, 1):
        if not isinstance(row, Mapping) or any(k not in row for k in (key, *scores)):
            raise ValueError(f"row {i}: missing ID or score column")
        raw = row[key]
        if type(raw) not in (int, str) or not str(raw).strip():
            raise ValueError(f"row {i}: expected a nonempty string or integer ID")
        try:
            a, b = (number(row[s]) for s in scores)
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from None
        yield row, str(raw), (a, b)


def observations(rows: Iterable[Row], key: str, scores: tuple[str, str]):
    for _, label, pair in scored_rows(rows, key, scores):
        yield label, pair


def unique(rows, key, scores):
    reference = {}
    for index, (label, pair) in enumerate(observations(rows, key, scores), 1):
        if label in reference:
            raise ValueError(
                f"reference row {index}: duplicate ID, use a unique trial ID"
            )
        reference[label] = pair
    if not reference:
        raise ValueError("reference must contain at least one row")
    return reference


@dataclass(frozen=True)
class Summary:
    rows: int
    means: tuple[float, float] | None
    winner: str | None


def winner(pair, scores, lower):
    a, b = pair
    return None if a == b else scores[int((b > a) != lower)]


def summarize(count, totals, scores, lower):
    if not count:
        return Summary(0, None, None)
    a, b = totals
    return Summary(
        count, (float(a / count), float(b / count)), winner(totals, scores, lower)
    )


@dataclass(frozen=True)
class AuditReport:
    scores: tuple[str, str]
    lower_is_better: bool
    reference: Summary
    observed: Summary
    repeated_rows: int
    repeated_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    unexpected_ids: tuple[str, ...]
    changed_ids: tuple[str, ...]

    @property
    def ok(self):
        return self.reference.winner == self.observed.winner and not (
            self.repeated_rows
            or self.missing_ids
            or self.unexpected_ids
            or self.changed_ids
        )

    @property
    def reversed(self):
        a, b = self.reference.winner, self.observed.winner
        return a is not None and b is not None and a != b

    def as_dict(self, *, show_ids=False):
        data = asdict(self)
        for field in ("repeated_ids", "missing_ids", "unexpected_ids", "changed_ids"):
            if not show_ids:
                data[field] = len(data[field])
        return dict(ok=self.ok, reversed=self.reversed, **data)


def audit(
    reference: Iterable[Row],
    observed: Iterable[Row],
    *,
    key: str = "id",
    scores: tuple[str, str] = ("baseline", "candidate"),
    lower_is_better: bool = False,
    atol: float = 0,
) -> AuditReport:
    """Check the ID multiset and scores. A change within atol passes the value
    check, but a changed winner still fails. Inputs can be one-shot iterators.
    """
    scores = tuple(scores)
    tolerance = number(atol)
    if tolerance < 0:
        raise ValueError("atol must be nonnegative")
    known = unique(reference, key, scores)
    seen = Counter()
    changed = set()
    totals = [Fraction(0), Fraction(0)]
    for label, pair in observations(observed, key, scores):
        seen[label] += 1
        for j, n in enumerate(pair):
            totals[j] += n
            if label in known and abs(n - known[label][j]) > tolerance:
                changed.add(label)
    expected = [sum(pair[j] for pair in known.values()) for j in (0, 1)]
    count = sum(seen.values())
    return AuditReport(
        scores,
        lower_is_better,
        summarize(len(known), expected, scores, lower_is_better),
        summarize(count, totals, scores, lower_is_better),
        count - len(seen),
        tuple(sorted(k for k, v in seen.items() if v > 1)),
        tuple(sorted(known.keys() - seen.keys())),
        tuple(sorted(seen.keys() - known.keys())),
        tuple(sorted(changed)),
    )
