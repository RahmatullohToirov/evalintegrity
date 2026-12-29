import json
import unittest
from decimal import Decimal
from fractions import Fraction
from itertools import product

from evalintegrity import audit_reduction


def groups():
    return [
        dict(id="small", count=1, baseline=0, candidate=3),
        dict(id="large", count=9, baseline=2, candidate=1),
    ]


class Reductions(unittest.TestCase):
    def test_mean_of_means_can_reverse_a_loss_comparison(self):
        report = audit_reduction(iter(groups()), reported=(1, 2), lower_is_better=True)
        self.assertFalse(report.ok)
        self.assertTrue(report.reversed)
        self.assertTrue(report.matches_unweighted)
        self.assertEqual(report.pooled.means, (1.8, 1.2))
        self.assertEqual(report.absolute_errors, (0.8, 0.8))
        self.assertEqual(report.pooled.winner, "candidate")
        self.assertEqual(report.unweighted.winner, "baseline")
        self.assertEqual(report.total_count, 10)
        self.assertNotIn("small", json.dumps(report.as_dict()))
        self.assertTrue(audit_reduction(reversed(groups()), reported=(1.8, 1.2)).ok)

    def test_different_value_same_winner(self):
        result = audit_reduction(groups(), reported=(2, 1.2))
        self.assertFalse(result.ok)
        self.assertFalse(result.matches_unweighted)
        self.assertFalse(result.reversed)

    def test_sums_with_empty_group(self):
        rows = [
            dict(batch="a", tokens=0, x=0, y=0),
            dict(batch="b", tokens="3", x=3, y=6),
            dict(batch="c", tokens=1, x=3, y=2),
        ]
        result = audit_reduction(
            rows,
            key="batch",
            count="tokens",
            scores=("x", "y"),
            sums=True,
            reported=("1.5", 2),
            expected_count=4,
        )
        self.assertTrue(result.ok)
        self.assertEqual((result.groups, result.empty_groups), (3, 1))
        self.assertEqual(result.unweighted.means, (2, 2))
        self.assertIsNone(result.unweighted.winner)
        self.assertFalse(result.matches_unweighted)

    def test_count_is_independent_of_means(self):
        r = audit_reduction(groups(), reported=(1.8, 1.2), expected_count=11)
        self.assertTrue(r.matches_pooled)
        self.assertFalse(r.ok)
        self.assertFalse(r.as_dict()["ok"])

    def test_agreement_with_both_rules_is_ambiguous(self):
        r = audit_reduction(groups()[:1], reported=(0, 3))
        self.assertTrue(r.ok)
        self.assertTrue(r.matches_unweighted)

    def test_tolerance_cannot_hide_a_tie_or_winner_change(self):
        rows = [dict(id="x", count=2, baseline="0.1", candidate=Decimal("0.10001"))]
        for b, ok in [("0.10002", True), ("0.1", False), ("0.09999", False)]:
            r = audit_reduction(rows, reported=("0.1", b), atol="0.00002")
            self.assertEqual(r.ok, ok)
            self.assertEqual(r.reversed, b == "0.09999")
        # Exact decimals can round to the same binary float.
        r = audit_reduction(rows, reported=("0.1", "0.10001000000000000001"))
        self.assertFalse(r.ok)
        self.assertEqual(r.absolute_errors, (0, 1e-20))

    def test_invalid_counts_and_rows(self):
        first = groups()[0]
        for invalid in (-1, 1.5, "1.5", True, "", None, "NaN", "1e999"):
            with self.subTest(count=invalid), self.assertRaises(ValueError):
                audit_reduction([dict(first, count=invalid)], reported=(0, 0))
        for rows in (
            [],
            [first, first],
            [dict(first, count=0)],
            [dict(first, candidate="NaN")],
            [dict(id="private", baseline=0, candidate=1)],
            [None],
        ):
            with self.assertRaises(ValueError) as ctx:
                audit_reduction(rows, reported=(0, 0))
            self.assertNotIn("private", str(ctx.exception))
        for candidate in (0, 1):
            with self.assertRaises(ValueError):
                audit_reduction(
                    [dict(first, count=0, candidate=candidate)],
                    sums=True,
                    reported=(0, 0),
                )
        with self.assertRaises(ValueError):
            audit_reduction(
                [first, dict(first, id="empty", count=0)], sums=True, reported=(0, 3)
            )

    def test_error_outside_float_range(self):
        rows = [dict(id="x", count=1, baseline="9.9e307", candidate=1)]
        with self.assertRaisesRegex(ValueError, "absolute error"):
            audit_reduction(rows, reported=("-9.9e307", 1))

    def test_invalid_options(self):
        for opts in (
            dict(count="baseline"),
            dict(count="id"),
            dict(count=""),
            dict(scores=("id", "b")),
            dict(atol=-1),
            dict(expected_count=True),
            dict(expected_count=0),
            dict(expected_count=2.5),
        ):
            with self.assertRaises(ValueError):
                audit_reduction(groups(), reported=(1, 2), **opts)
        for pair in ((1,), (1, 2, 3), ("NaN", 1), "12", None):
            with self.assertRaises(ValueError):
                audit_reduction(groups(), reported=pair)

    def test_against_expanding_individual_examples(self):
        for sizes in product(range(1, 4), repeat=3):
            for scores in product(((0, 1), (1, 0), (1, 1)), repeat=3):
                rows = [
                    dict(id=i, count=n, baseline=a, candidate=b)
                    for i, (n, (a, b)) in enumerate(zip(sizes, scores))
                ]
                expanded = [pair for n, pair in zip(sizes, scores) for _ in range(n)]
                direct = tuple(
                    float(Fraction(sum(col), len(col))) for col in zip(*expanded)
                )
                report = audit_reduction(rows, reported=direct, atol=1e-15)
                self.assertTrue(report.ok)
                self.assertEqual(report.pooled.means, direct)
                sums = [
                    dict(
                        r,
                        baseline=r["baseline"] * r["count"],
                        candidate=r["candidate"] * r["count"],
                    )
                    for r in rows
                ]
                from_sums = audit_reduction(
                    sums, sums=True, reported=direct, atol=1e-15
                )
                self.assertEqual(report.pooled, from_sums.pooled)
                self.assertEqual(report.unweighted, from_sums.unweighted)
