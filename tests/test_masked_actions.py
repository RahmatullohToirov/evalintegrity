import unittest
from fractions import Fraction
from pathlib import Path

from evalintegrity import audit_reduction
from evalintegrity.cli import read
from study.masked_actions import LAYOUTS, all_scores, check_pair, reversals

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "action_chunks.csv"


class MaskedActions(unittest.TestCase):
    def test_six_frame_scores_from_independent_frame_weights(self):
        # Each window starts one frame later. Count how often each frame
        # contributes, adjusting for its window or local batch denominator.
        weights = {
            "position": (1, 2, 3, 4, 5, 6),
            "chunk": (10, 22, 37, 57, 87, 147),
            (1, 4): (1, 2, 3, 4, 7, 10),
            (2, 2): (4, 9, 13, 18, 28, 48),
        }
        results = all_scores(6, 6)
        self.assertEqual(len(results), 64)
        for trace, scores in results.items():
            for name, coefficients in weights.items():
                total = sum(c * int(t) for c, t in zip(coefficients, trace, strict=True))
                self.assertEqual(scores[name], Fraction(total, sum(coefficients)))
        self.assertEqual(reversals(results, 4), (1827, [("110001", "001110")]))
        self.assertEqual(reversals(results, 2), reversals(results, 4))

    def test_csv_reproduces_reversal_and_recovers_pooled_scores(self):
        groups = list(read(EXAMPLE))
        logged = tuple(
            sum(
                Fraction(int(row[key]) * n, int(row["count"]))
                for row, n in zip(groups, (2, 1, 2, 1), strict=True)
            ) / 6
            for key in ("baseline", "candidate")
        )
        self.assertEqual(logged, (Fraction(61, 120), Fraction(59, 120)))
        report = audit_reduction(
            groups, sums=True, reported=tuple(map(float, logged)), lower_is_better=True
        )
        self.assertTrue(report.reversed)
        self.assertEqual(report.total_count, 21)
        self.assertEqual(report.pooled.means, (3 / 7, 4 / 7))
        for layout in LAYOUTS:
            result = check_pair(("110001", "001110"), 6, layout, report.pooled.means)
            self.assertTrue(result.ok)

    def test_seven_frame_global_batch_control(self):
        results = all_scores(7, 3)
        self.assertEqual(len(results), 128)
        self.assertTrue(all(s[1, 4] == s[2, 2] for s in results.values()))
        self.assertEqual(reversals(results, 4), (7048, []))
        eligible, pairs = reversals(results, 2)
        self.assertEqual((eligible, len(pairs)), (7048, 6))
        for pair in pairs:
            logged = tuple(float(results[t][2, 2]) for t in pair)
            self.assertTrue(check_pair(pair, 3, (2, 2), logged).reversed)

    def test_single_position_control(self):
        for frames in (6, 7):
            for trace, scores in all_scores(frames, 1).items():
                self.assertEqual(set(scores.values()), {Fraction(trace.count("1"), frames)})
