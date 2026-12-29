import unittest
from collections import Counter
from math import comb

from evalintegrity import audit, padding_risk
from study.mmlu_prox import ROOT, SUBJECTS
from study.mmlu_prox.analysis import output, panels
from study.mmlu_prox.source import locate


class MMLUProX(unittest.TestCase):
    def test_input_and_grid(self):
        data = panels()
        self.assertEqual(len(data), 15)
        pooled = data["pooled"]
        self.assertEqual(len({r["id"] for r in pooled}), 11759)
        for b in (8, 16, 32, 64, 128):
            result = padding_risk(pooled, global_batch=b)
            self.assertEqual(result.reference_totals, (4338, 5035))
            self.assertEqual(result.reversals + result.ties, 0)
        self.assertEqual(output(), (ROOT / "sensitivity.csv").read_bytes())

    def test_biology_exact_and_in_order(self):
        rows = panels()["biology"]
        risk = padding_risk(rows, global_batch=64)
        self.assertEqual(risk.reference_totals, (453, 452))
        self.assertEqual(risk.padded_totals_in_order, (486, 486))
        self.assertEqual(risk.repeats, 51)
        report = audit(rows, rows + rows[:51])
        self.assertFalse(report.ok)
        self.assertFalse(report.reversed)
        self.assertIsNone(report.observed.winner)
        self.assertEqual(report.repeated_rows, 51)

        # Independent dynamic program over draws without replacement.
        # Count ordered draws by the number of positive and negative deltas.
        counts = Counter(r["candidate"] - r["baseline"] for r in rows)
        state = Counter({(0, 0): 1})
        for i in range(51):
            new = Counter()
            for (p, m), ways in state.items():
                new[p + 1, m] += ways * (counts[1] - p)
                new[p, m + 1] += ways * (counts[-1] - m)
                new[p, m] += ways * (counts[0] - i + p + m)
            state = new
        total = sum(state.values())
        self.assertEqual(risk.subsets, comb(717, 51))
        for pred, n in [
            (lambda d: d > 1, risk.reversals),
            (lambda d: d == 1, risk.ties),
        ]:
            favorable = sum(w for (p, m), w in state.items() if pred(p - m))
            self.assertEqual(favorable * risk.subsets, n * total)

    def test_pinned_manifest(self):
        entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(entries), 30)
        for entry in entries:
            self.assertRegex(entry, r"^[0-9a-f]{64}  mmlu_prox_en/")
        self.assertEqual(
            {line[66:] for line in entries},
            {locate(i, s) for i in (0, 1) for s in (None, *SUBJECTS)},
        )
