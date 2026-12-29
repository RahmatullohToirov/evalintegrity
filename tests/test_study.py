import csv
import unittest
from collections import Counter
from itertools import combinations, product
from math import comb

from study.reproduce import EXAMPLE, ROOT, distribution, examples, load, outputs, totals


def brute(ds, k):
    return Counter(sum(ds) + sum(subset) for subset in combinations(ds, k))


def independent(ds, k):
    # Each task may contribute an extra copy at most once.
    dp = [Counter({sum(ds): 1})] + [Counter() for _ in range(k)]
    for i, d in enumerate(ds):
        for j in range(min(k, i + 1), 0, -1):
            for margin, n in dp[j - 1].items():
                dp[j][margin + d] += n
    return dp[k]


class Audit(unittest.TestCase):
    def test_brute_force(self):
        for n in range(1, 7):
            for ds in product((-1, 0, 1), repeat=n):
                for k in range(n + 1):
                    self.assertEqual(distribution(ds, k), brute(ds, k))

    def test_all_panels(self):
        for scores in load().values():
            signs = [w - s for s, w in scores.values()]
            for k in (0, 2, 6, 14):
                hist = distribution(signs, k)
                self.assertEqual(hist, independent(signs, k))
                self.assertEqual(sum(hist.values()), comb(114, k))
                # Correct mean over permutations can conceal order-level errors.
                self.assertEqual(
                    114 * sum(x * y for x, y in hist.items()),
                    (114 + k) * sum(signs) * comb(114, k),
                )

    def test_witness(self):
        scores = load()[EXAMPLE]
        seed, order, padded = examples(scores, 14)
        self.assertEqual(seed, 0)
        self.assertEqual(totals(scores, order), (65, 64))
        self.assertEqual(padded, (71, 74))
        self.assertEqual(totals(scores, order[:14]), (6, 10))
        self.assertEqual(len(set(order)), 114)

    def test_only_one_comparison_flips(self):
        flips = []
        for setting, scores in load().items():
            ds = [w - s for s, w in scores.values()]
            hist = distribution(ds, 14)
            if any(x * sum(ds) < 0 for x in hist):
                flips.append(setting)
        self.assertEqual(flips, [EXAMPLE])

    def test_tables(self):
        for name, data in outputs().items():
            self.assertEqual((ROOT / name).read_bytes(), data)
        with (ROOT / "sensitivity.csv").open(encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 56)

    def test_invalid(self):
        for ds, k in [([], 0), ([1], 1.5), ([0], -1), ([2], 0)]:
            with self.assertRaises(ValueError):
                distribution(ds, k)


if __name__ == "__main__":
    unittest.main()
