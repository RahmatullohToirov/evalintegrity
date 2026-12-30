"""Cross-check the rank-local loss formula using explicit sampler slots."""

import unittest
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import comb, factorial

from study.trainer import agent_rows, margin_counts, rank_total


def simulate(values, batch):
    """Make both ranks' batches, repeat their means, then truncate to n."""
    n = len(values)
    slots = list(values) + list(values[: (-n) % (2 * batch)])
    repeated = []
    for start in range(0, len(slots), batch):
        mean = Fraction(sum(slots[start : start + batch]), batch)
        repeated.extend([mean] * batch)
    return sum(repeated[:n])


def assign_by_id(differences, batch):
    """One ID at a time, put it in the tail, the prefix or neither."""
    n = len(differences)
    r, h = n % batch, (-n) % batch
    states = Counter({(0, 0, sum(differences) * batch): 1})
    for delta in differences:
        new = states.copy()
        for (tail, head, margin), count in states.items():
            if tail < r:
                new[tail + 1, head, margin - h * delta] += count
            if head < h:
                new[tail, head + 1, margin + r * delta] += count
        states = new
    return {
        Fraction(m, batch): c for (t, p, m), c in states.items() if (t, p) == (r, h)
    }


class TrainerLoss(unittest.TestCase):
    def test_all_disjoint_subsets_against_entire_orders(self):
        for n in range(6, 9):
            values = (1, 1, -1, -1, -1) + (0,) * (n - 5)
            for batch in (1, 2, 3, 4):
                if n < 2 * batch:
                    continue
                counts = margin_counts(values, batch)
                observed = Counter()
                for order in set(permutations(values)):
                    total = simulate(order, batch)
                    self.assertEqual(rank_total(order, batch), total)
                    observed[total] += 1
                self.assertEqual(counts.keys(), observed.keys())
                for total, ways in counts.items():
                    self.assertEqual(
                        ways * sum(observed.values()),
                        observed[total] * sum(counts.values()),
                    )

    def test_five_rows(self):
        rows = [(9, 0), (0, 1), (0, 1), (0, 1), (0, 9)]
        changed = flips = 0
        for order in permutations(rows):
            a, b = (simulate(x, 2) for x in zip(*order))
            changed += (a, b) != (9, 12)
            flips += a > b
        self.assertEqual(factorial(len(rows)), 120)
        self.assertEqual((changed, flips), (84, 42))

    def test_frozen_order_and_control(self):
        data = agent_rows()
        self.assertEqual(len(data), 114)
        self.assertEqual(len({row[0] for row in data}), 114)
        _, a, b = zip(*data)
        self.assertEqual((sum(a), sum(b)), (49, 50))
        self.assertEqual((rank_total(a, 8), rank_total(b, 8)), (48.75, 48.5))
        _, a, b = zip(*sorted(data))
        self.assertEqual((rank_total(a, 8), rank_total(b, 8)), (49, 49.75))

    def test_counts_and_unbiased_mean(self):
        diff = [a - b for _, a, b in agent_rows()]
        for batch in (2, 4, 8, 16):
            counts = margin_counts(diff, batch)
            self.assertEqual(counts, assign_by_id(diff, batch))
            tail = len(diff) % batch
            prefix = (-len(diff)) % batch
            ways = comb(len(diff), tail) * comb(len(diff) - tail, prefix)
            self.assertEqual(sum(counts.values()), ways)
            self.assertEqual(sum(k * v for k, v in counts.items()), ways * sum(diff))

    def test_scope(self):
        for values, batch in (([1, 0, -1], 2), ([1, 0], 0), ([1, 3, -1, 0], 2)):
            with self.assertRaises(ValueError):
                margin_counts(values, batch)
