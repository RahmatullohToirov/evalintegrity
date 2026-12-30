import csv
import unittest
from collections import Counter
from itertools import combinations, product
from math import comb

from evalintegrity import audit, padding_risk
from study.mmlu_prox import ROOT, SUBJECTS
from study.mmlu_prox.analysis import output, panels
from study.mmlu_prox.reductions import outputs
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

    def test_subset_gathers_against_last_batch_sizes(self):
        data = panels()
        parent_size = len(data["pooled"])
        with (ROOT / "subsets.csv").open(encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        totals = Counter()
        cases = product(SUBJECTS, (8, 16, 32, 64, 128))
        for (name, width), row in zip(cases, results, strict=True):
            self.assertEqual(row.pop("subject"), name)
            r = {k: int(v) for k, v in row.items()}
            self.assertEqual(r["global_batch"], width)
            n = len(data[name])
            self.assertEqual(r["selected"], n)
            # Count full steps before the final step. A zero remainder
            # corresponds to a complete batch.
            full = (n - 1) // width
            final = parent_size % width or width
            count = full * width + final
            self.assertEqual(r["gathered"], count)
            self.assertEqual(r["missing"], max(0, n - count))
            self.assertEqual(r["repeats"], max(0, count - n))
            self.assertEqual(r["match"], int(count == n))
            for model, field in (("olmo", "baseline"), ("llama", "candidate")):
                self.assertEqual(r[model], sum(item[field] for item in data[name]))
                change = r["gathered_" + model] - r[model]
                self.assertTrue(-r["missing"] <= change <= r["repeats"])
            before = r["olmo"] - r["llama"]
            after = r["gathered_olmo"] - r["gathered_llama"]
            self.assertEqual(r["reversed"], int(before * after < 0))
            totals["extra"] += count > n
            totals["missing"] += count < n
            totals["reversed"] += r["reversed"]
            totals["ties"] += after == 0
        self.assertEqual(totals, dict(extra=50, missing=13, reversed=2, ties=3))

    def test_pinned_manifest(self):
        entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(entries), 30)
        for entry in entries:
            self.assertRegex(entry, r"^[0-9a-f]{64}  mmlu_prox_en/")
        self.assertEqual(
            {line[66:] for line in entries},
            {locate(i, s) for i in (0, 1) for s in (None, *SUBJECTS)},
        )

    def test_every_subject_pair_by_integer_cross_products(self):
        data = panels()
        for name, contents in outputs().items():
            self.assertEqual(contents, (ROOT / name).read_bytes())
        with (ROOT / "reductions.csv").open(encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 92)
        self.assertEqual(records[-1]["questions"], "11759")
        self.assertEqual(records[-1]["pooled_winner"], "llama")
        self.assertEqual(records[-1]["equal_winner"], "llama")

        def leader(delta):
            return "olmo" if delta > 0 else "llama" if delta < 0 else "tie"

        flips = []
        for (first, second), row in zip(
            combinations(SUBJECTS, 2), records[:-1], strict=True
        ):
            self.assertEqual(row["subjects"], first + "+" + second)
            a, b = data[first], data[second]
            x, y = (
                sum(r["baseline"] - r["candidate"] for r in subset) for subset in (a, b)
            )
            # The denominators n+m and 2*n*m are both positive.
            pooled = x + y
            equal = x * len(b) + y * len(a)
            self.assertEqual(row["pooled_winner"], leader(pooled))
            self.assertEqual(row["equal_winner"], leader(equal))
            self.assertEqual(int(row["reversed"]), int(pooled * equal < 0))
            if pooled * equal < 0:
                flips.append(row["subjects"])
        self.assertEqual(
            flips,
            ["business+math", "health+math", "math+philosophy", "math+psychology"],
        )
