import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evalintegrity import audit, padding_risk, pair_harness

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = {"metric": "exact_match", "filter_name": "extract"}


def sample(i, score, **changes):
    row = dict(
        doc_id=i,
        filter="extract",
        metrics=["exact_match"],
        exact_match=score,
        doc_hash=f"{i:064x}",
        prompt_hash=f"{i + 10:064x}",
        target_hash="a" * 64,
        doc={"question": "private-example"},
        resps=[["private-answer"]],
    )
    return {**row, **changes}


class Harness(unittest.TestCase):
    def test_join_by_id_preserves_baseline_order_and_drops_text(self):
        a = [sample(4, 0), sample(2, 1), sample(9, 1)]
        b = [sample(2, 0), sample(9, 0), sample(4, 1, doc_id="4")]
        rows = pair_harness(iter(a), iter(b), expected_rows=3, **OPTIONS)
        self.assertEqual(
            rows,
            [
                dict(id="4", baseline=0, candidate=1),
                dict(id="2", baseline=1, candidate=0),
                dict(id="9", baseline=1, candidate=0),
            ],
        )
        self.assertTrue(audit(rows, reversed(rows)).ok)
        risk = padding_risk(rows, global_batch=4)
        self.assertEqual(risk.padded_totals_in_order, (2, 2))
        self.assertEqual(risk.tie_probability, 1 / 3)

    def test_filter_selection_cannot_silently_drop_documents(self):
        a = [sample(1, 0), sample(1, 1, filter="other")]
        self.assertEqual(pair_harness(a, a, **OPTIONS)[0]["baseline"], 0)
        for subset in ([], a[1:], a + [sample(2, 1, filter="other")]):
            with self.assertRaisesRegex(ValueError, "filter"):
                pair_harness(a, subset, **OPTIONS)

    def test_wrong_documents_same_count(self):
        with self.assertRaisesRegex(ValueError, "1 baseline-only, 1 candidate-only"):
            pair_harness([sample(1, 0)], [sample(2, 0)], **OPTIONS)

    def test_missing_in_both_runs(self):
        a = [sample(1, 0)]
        with self.assertRaisesRegex(ValueError, "expected 2 documents"):
            pair_harness(a, a, expected_rows=2, **OPTIONS)

    def test_duplicate_in_either_run(self):
        a = [sample(1, 1)]
        for left, right in ((a * 2, a), (a, a * 2)):
            with self.assertRaisesRegex(ValueError, "duplicate doc_id"):
                pair_harness(left, right, **OPTIONS)

    def test_same_id_different_content(self):
        a = sample(1, 0)
        for field in ("doc_hash", "target_hash", "prompt_hash"):
            for value in ("b" * 64, "invalid", None):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaisesRegex(ValueError, field),
                ):
                    pair_harness([a], [{**a, field: value}], **OPTIONS)

    def test_reject_malformed_records_and_metric(self):
        a = sample(1, 1)
        for value in (None, [], "NaN", 0.25, 2):
            with self.assertRaises(ValueError):
                pair_harness([a], [sample(1, value)], **OPTIONS)
        for row in [
            None,
            {},
            dict(a, metrics=[]),
            dict(a, doc_id=True),
            dict(a, filter=None),
        ]:
            with self.assertRaises(ValueError):
                pair_harness([a], [row], **OPTIONS)
        for opt in [
            {"metric": ""},
            {"filter_name": None},
            {"expected_rows": True},
            {"expected_rows": -1},
        ]:
            with self.assertRaises(ValueError):
                pair_harness([a], [a], **{**OPTIONS, **opt})

    def test_cli_compares_files_and_keeps_logs_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.jsonl", "b.jsonl"))
            a.write_text(json.dumps(sample(1, True)), encoding="utf-8")
            b.write_text(json.dumps(sample(1, False)), encoding="utf-8")

            def run():
                return subprocess.run(
                    [
                        sys.executable,
                        "-S",
                        "-m",
                        "evalintegrity",
                        "harness",
                        a,
                        b,
                        "--metric",
                        "exact_match",
                        "--filter",
                        "extract",
                        "--global-batch",
                        "4",
                        "--expected-rows",
                        "1",
                        "--json",
                    ],
                    text=True,
                    capture_output=True,
                    cwd=ROOT,
                )

            valid = run()
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)["padded_totals_in_order"], [4, 0])
            self.assertNotIn("private", valid.stdout + valid.stderr)
            b.write_text(
                json.dumps(sample(1, False, doc_id="private-id")), encoding="utf-8"
            )
            mismatch = run()
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("doc_id sets differ", mismatch.stderr)
            self.assertNotIn("private", mismatch.stdout + mismatch.stderr)
            self.assertNotIn("Traceback", mismatch.stderr)
