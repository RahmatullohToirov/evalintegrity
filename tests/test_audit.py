import unittest
from decimal import Decimal

from evalintegrity import audit, padding_risk


def sample():
    return [
        dict(id=i, baseline=a, candidate=b)
        for i, (a, b) in enumerate([(0, 1), (0, 1), (1, 0), (1, 0), (1, 0), (1, 1)])
    ]


class Checks(unittest.TestCase):
    def test_order_does_not_matter(self):
        x = sample()
        report = audit(iter(x), reversed(x))
        self.assertTrue(report.ok)
        self.assertEqual(report.reference.means, (4 / 6, 3 / 6))
        self.assertEqual(report.reference, report.observed)

    def test_reversal(self):
        x = sample()
        report = audit(x, x + x[:2])
        self.assertEqual(report.repeated_rows, 2)
        self.assertEqual(report.repeated_ids, ("0", "1"))
        self.assertTrue(report.reversed)
        self.assertFalse(report.ok)
        self.assertEqual(report.observed.winner, "candidate")

    def test_multiple_problems_at_fixed_size(self):
        x = sample()
        y = [x[0], x[0], x[0], dict(x[3], baseline=0), dict(x[4], id=10), x[5]]
        out = audit(x, y)
        self.assertEqual(out.missing_ids, ("1", "2", "4"))
        self.assertEqual(out.changed_ids, ("3",))
        self.assertEqual(out.unexpected_ids, ("10",))
        self.assertEqual(out.repeated_rows, 2)
        self.assertEqual(out.as_dict()["repeated_ids"], 1)
        self.assertEqual(out.as_dict(show_ids=True)["repeated_ids"], ("0",))

    def test_empty_observed_fails(self):
        out = audit(sample(), [])
        self.assertFalse(out.ok)
        self.assertFalse(out.reversed)
        self.assertIsNone(out.observed.means)

    def test_losing_a_row_even_when_means_match(self):
        x = [sample()[0], dict(sample()[0], id=1)]
        out = audit(x, x[:1])
        self.assertEqual(out.reference.means, out.observed.means)
        self.assertFalse(out.ok)

    def test_lower_is_better(self):
        x = sample()
        self.assertEqual(audit(x, x, lower_is_better=True).observed.winner, "candidate")

    def test_duplicate_trial_ids_are_not_accepted(self):
        x = sample()
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            audit(x + [dict(x[0], id="0")], x)
        self.assertTrue(audit(x, [dict(r, id=str(r["id"])) for r in x]).ok)

    def test_invalid_rows(self):
        row = sample()[0]
        for data in (
            [],
            [None],
            [{}],
            [dict(row, id=" ")],
            [dict(row, id=True)],
            [dict(row, baseline="NaN")],
            [dict(row, candidate=float("inf"))],
        ):
            with self.assertRaises(ValueError):
                audit(data, sample())
        for options in (
            dict(scores=("id", "baseline")),
            dict(atol=-1),
            dict(scores=("a", "a")),
        ):
            with self.assertRaises(ValueError):
                audit(sample(), sample(), **options)

    def test_tolerance_never_hides_winner_change(self):
        x = [dict(id=3, baseline="0.001", candidate="0.002")]
        for number, ok in [(0.003, True), (0.001, False), (0, False)]:
            report = audit(x, [dict(x[0], candidate=number)], atol=0.002)
            self.assertEqual(report.changed_ids, ())
            self.assertEqual(report.ok, ok)
            self.assertEqual(report.reversed, number == 0)

    def test_decimal_tie(self):
        x = [
            dict(id=3, baseline="0.1", candidate=Decimal("0.3")),
            dict(id=7, baseline=0.2, candidate=0),
        ]
        report = audit(x, reversed(x))
        self.assertIsNone(report.observed.winner)
        self.assertTrue(report.ok)


class Risks(unittest.TestCase):
    def test_small_panel(self):
        risk = padding_risk(sample(), global_batch=8)
        self.assertEqual(risk.reference_totals, (4, 3))
        self.assertEqual(risk.padded_totals_in_order, (4, 5))
        self.assertEqual((risk.subsets, risk.reversals, risk.ties), (15, 1, 2))
        self.assertEqual(risk.as_dict()["subsets"], "15")

    def test_full_cycles(self):
        r = padding_risk(sample(), global_batch=20)
        self.assertEqual(r.repeats, 14)
        self.assertEqual(r.padded_totals_in_order, (12, 11))
        self.assertEqual(r.reversals, 0)
        self.assertEqual(r.subsets, 15)

    def test_zero_padding(self):
        r = padding_risk(sample(), global_batch=3)
        self.assertEqual((r.subsets, r.min_margin, r.max_margin), (1, -1, -1))
        self.assertEqual(r.reversal_probability, 0.0)

    def test_reference_tie(self):
        r = padding_risk(sample()[:4], global_batch=6)
        self.assertIsNone(r.reversal_probability)
        self.assertEqual(r.tie_probability, 4 / 6)

    def test_invalid_risk(self):
        with self.assertRaises(ValueError):
            padding_risk([dict(sample()[0], candidate=0.7)], global_batch=2)
        for b in [True, 0, -1, 1.5]:
            with self.assertRaises(ValueError):
                padding_risk(sample(), global_batch=b)
