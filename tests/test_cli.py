import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Cli(unittest.TestCase):
    def run_cli(self, *args, exit_code=0):
        p = subprocess.run(
            [sys.executable, "-S", "-m", "evalintegrity", *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(p.returncode, exit_code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return p

    def test_demo(self):
        result = self.run_cli("demo")
        self.assertIn("Ranking reversed.", result.stdout)
        self.assertIn("PASS", result.stdout)
        self.assertIn("winner baseline", result.stdout)
        self.assertIn("winner candidate", result.stdout)

    def test_example_fails_as_expected(self):
        p = self.run_cli(
            "check",
            "examples/reference.csv",
            "examples/gathered.csv",
            "--json",
            exit_code=1,
        )
        data = json.loads(p.stdout)
        self.assertTrue(data["reversed"])
        self.assertEqual(data["repeated_ids"], 2)

    def test_clean_mixed_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            x = Path(temp) / "truth.tsv"
            y = Path(temp) / "results.jsonl"
            x.write_text("key\ta\tb\n1\t0.5\t0.3\n", encoding="utf-8-sig")
            y.write_text('{"key":1,"a":0.5,"b":0.3}\n', encoding="utf-8")
            p = self.run_cli(
                "check",
                x,
                y,
                "--id",
                "key",
                "--scores",
                "a",
                "b",
                "--lower-is-better",
                "--json",
            )
            self.assertEqual(json.loads(p.stdout)["observed"]["winner"], "b")

    def test_rejects_malformed_files(self):
        with tempfile.TemporaryDirectory() as temp:
            for ext, body in [
                ("jsonl", '{"id":"secret","id":"duplicate"}'),
                ("jsonl", "{secret"),
                ("csv", "id,x,x\nsecret,1,2"),
                ("csv", "id,x,y\nsecret,0"),
                ("txt", "secret"),
            ]:
                path = Path(temp) / ("bad." + ext)
                path.write_text(body, encoding="utf-8")
                proc = self.run_cli(
                    "check", "examples/reference.csv", path, exit_code=2
                )
                self.assertNotIn("secret", proc.stderr)

    def test_private_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            y = Path(temp) / "items.csv"
            y.write_text(
                "id,baseline,candidate\nprivate-92,0,1\nprivate-92,0,1\n",
                encoding="utf-8",
            )
            args = ("check", "examples/reference.csv", y)
            self.assertNotIn("private-92", self.run_cli(*args, exit_code=1).stdout)
            self.assertIn(
                "private-92", self.run_cli(*args, "--show-ids", exit_code=1).stdout
            )

    def test_tiny_risk_is_distinct_from_impossibility(self):
        from evalintegrity.cli import percentage

        self.assertEqual(percentage(0), "0.000000%")
        self.assertEqual(percentage(1e-40), "<0.000001%")
        self.assertEqual(percentage(1 - 1e-11), ">99.999999%")
        self.assertEqual(percentage(1), "100.000000%")

    def test_witness(self):
        p = self.run_cli(
            "risk",
            "study/witness.csv",
            "--id",
            "task",
            "--scores",
            "standard",
            "workflow",
            "--global-batch",
            "16",
            "--json",
        )
        data = json.loads(p.stdout)
        self.assertEqual(data["subsets"], "312629484400483356")
        self.assertEqual(data["reversals"], "64995944684204937")
        self.assertEqual(data["padded_totals_in_order"], [71, 74])
        self.assertAlmostEqual(data["reversal_probability"], 0.2079008792)

    def test_reduce_from_means(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "means.jsonl"
            path.write_text(
                '{"id": "private", "count": 1, "baseline": 0, "candidate": 3}\n'
                '{"id": "second", "count": 9, "baseline": 2, "candidate": 1}\n',
                encoding="utf-8",
            )
            args = ("reduce", path, "--lower-is-better", "--reported")
            p = self.run_cli(*args, "1", "2", exit_code=1)
            self.assertIn("Ranking reversed", p.stdout)
            self.assertIn("equal-group average", p.stdout)
            self.assertNotIn("private", p.stdout)
            p = self.run_cli(*args, "1.8", "1.2", "--json")
            data = json.loads(p.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["pooled"]["winner"], "candidate")
            self.assertNotIn("private", p.stdout)
            p = self.run_cli(*args, "1.8", "1.2", "--expected-count", "12", exit_code=1)
            self.assertIn("Expected total count 12", p.stdout)

    def test_reduce_from_sums(self):
        args = (
            "reduce",
            "study/mmlu_prox/subjects.csv",
            "--sums",
            "--scores",
            "olmo",
            "llama",
            "--id",
            "subject",
            "--count",
            "questions",
            "--atol",
            "1e-12",
            "--json",
            "--reported",
        )
        pooled = self.run_cli(*args, "0.368908920827", "0.428182668594")
        self.assertEqual(json.loads(pooled.stdout)["total_count"], 11759)
        other = self.run_cli(*args, "0.371154297677", "0.441498729651", exit_code=1)
        report = json.loads(other.stdout)
        self.assertTrue(report["matches_unweighted"])
        self.assertFalse(report["matches_pooled"])
        self.assertFalse(report["reversed"])

    def test_reduce_input_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "groups.csv"
            for body in (
                "private,0,0,0",
                "private,1,0,0\nprivate,2,1,0",
                "private,2,NaN,1",
            ):
                path.write_text(
                    "id,count,baseline,candidate\n" + body, encoding="utf-8"
                )
                p = self.run_cli("reduce", path, "--reported", "1", "0", exit_code=2)
                self.assertNotIn("private", p.stderr)
                self.assertFalse(p.stdout)
