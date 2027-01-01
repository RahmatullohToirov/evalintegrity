"""Independent controls for the fixed-score length sorting study."""

import unittest
from itertools import permutations
from math import fsum

from study.length_sorting import (
    compare,
    load_scores,
    rank,
    replay,
    weights,
)


class LengthSorting(unittest.TestCase):
    def test_partial_batches_against_literal_repetition(self):
        counts = [1, 9, 2, 4, 1]
        losses = [4, 12, 3, 17, 5]
        for order in permutations(range(len(counts))):
            for size in (1, 2, 3, 5, 9):
                repeated = []
                for start in range(0, len(order), size):
                    batch = order[start : start + size]
                    mean = sum(losses[i] for i in batch) / sum(counts[i] for i in batch)
                    repeated.extend([mean] * len(batch))
                coeff = weights(counts, order, size)
                self.assertAlmostEqual(fsum(a * b for a, b in zip(counts, coeff)), 1)
                self.assertAlmostEqual(
                    fsum(a * b for a, b in zip(losses, coeff)),
                    fsum(repeated) / len(counts),
                )

    def test_repeated_or_missing_row(self):
        for order in ([0, 0], [0], [0, -1], [0, 2]):
            with self.subTest(order=order), self.assertRaises(ValueError):
                weights([4, 3], order, 2)

    def test_misaligned_losses(self):
        with self.assertRaises(ValueError):
            rank(((1, 2), (3,)), [0.5, 0.5])

    def test_ties_keep_lower_multiplier_and_do_not_reverse(self):
        first = rank(((2, 4), (1, 5), (3, 2)), [0.5, 0.5])
        second = rank(((2, 4), (1, 5), (3, 2)), [0.75, 0.25])
        self.assertEqual(first.winner, 2)
        self.assertEqual(second.winner, 1)
        self.assertEqual(compare(first, second), ((0, 2), (1, 2)))
        tie = rank(((2,), (2,), (3,)), [1])
        self.assertEqual(tie.winner, 0)

    def test_reference_inputs(self):
        counts, first, second = load_scores()
        self.assertEqual((len(counts), sum(counts)), (5000, 64215))
        for panel in (first, second):
            pooled = [fsum(col) / sum(counts) for col in panel]
            self.assertEqual(pooled.index(min(pooled)), 10)
            self.assertAlmostEqual(min(pooled), 4.089224, places=6)

    def test_both_passes_reproduce_all_draws(self):
        summary = replay()
        self.assertEqual(summary.file_pairs, ((2, 19), (3, 18), (5, 15), (6, 14)))
        self.assertEqual(summary.histogram, {2: 972, 3: 28})
        self.assertEqual(summary.winners, {(10, 10): 1000})
        self.assertEqual(summary.frequencies, {(2, 19): 1000, (3, 18): 28, (5, 15): 1000})
        self.assertEqual(summary.ties, 0)
