"""Run the composite action's Python entry point in a separate consumer workspace."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "ci" / "check.py"
CSV = "id,baseline,candidate\nsecret-A,9,0\nB,0,1\nC,0,1\nD,0,1\nE,0,9\n"


class ActionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.root / "trusted scores.csv"
        self.obs = self.root / "gathered.csv"
        for file in (self.ref, self.obs):
            file.write_text(CSV, encoding="utf-8")
        # A separate consumer project might have a module with this name.
        (self.root / "evalintegrity.py").write_text(
            "raise RuntimeError()", encoding="utf-8"
        )

    def run_action(self, expected, **inputs):
        code = {"pass": 0, "mismatch": 1, "invalid": 2}[expected]
        env = dict(
            os.environ,
            GITHUB_WORKSPACE=str(self.root),
            GITHUB_OUTPUT=str(self.root / "outputs"),
            GITHUB_STEP_SUMMARY=str(self.root / "summary"),
            PYTHONPATH=str(self.root),
        )
        options = dict(
            REFERENCE=self.ref.name,
            OBSERVED=self.obs.name,
            KEY="id",
            FIRST="baseline",
            SECOND="candidate",
            LOWER="true",
            ATOL="0",
            REPORTED="skip",
        )
        options.update(inputs)
        env.update({"EI_" + k: v for k, v in options.items()})
        for key in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
            Path(env[key]).write_text("", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(ENTRY)],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        out = Path(env["GITHUB_OUTPUT"]).read_text(encoding="utf-8")
        summary = Path(env["GITHUB_STEP_SUMMARY"]).read_text(encoding="utf-8")
        self.assertIn("EvalIntegrity", summary)
        self.assertNotIn("secret", out + summary + result.stdout + result.stderr)
        fields = dict(line.split("=", 1) for line in out.splitlines())
        self.assertEqual(fields["status"], expected)
        return fields

    def test_collected_rows_match_but_reported_ranking_is_wrong(self):
        result = self.run_action("mismatch", REPORTED="[2.7, 1.5]")
        self.assertEqual(result["rows_match"], "true")
        self.assertEqual(result["reported_match"], "false")
        self.assertEqual(result["ranking_reversed"], "true")
        self.assertEqual(
            self.run_action("pass", REPORTED="[1.8, 2.4]")["reported_match"], "true"
        )

    def test_duplicate_and_missing_id_despite_equal_score(self):
        self.obs.write_text(CSV.replace("C,0,1", "B,0,1"), encoding="utf-8")
        result = self.run_action("mismatch", REPORTED="[1.8, 2.4]")
        self.assertEqual(result["rows_match"], "false")
        self.assertEqual(result["reported_match"], "true")
        self.assertEqual(result["ranking_reversed"], "false")

    def test_mixed_formats_and_untrusted_column_names(self):
        self.obs = self.root / "results.jsonl"
        fields = ["id", "secret $(echo bad)", "y"]
        self.ref.write_text(
            CSV.replace("id,baseline,candidate", ",".join(fields)), encoding="utf-8"
        )
        self.obs.write_text(
            "".join(
                json.dumps(dict(zip(fields, line.split(",")))) + "\n"
                for line in reversed(CSV.splitlines()[1:])
            ),
            encoding="utf-8",
        )
        result = self.run_action("pass", FIRST=fields[1], SECOND="y")
        self.assertEqual(result["reported_match"], "skipped")

    def test_decimal_tolerance_and_tie(self):
        self.run_action("pass", REPORTED="[1.80001, 2.4]", ATOL="0.00001")
        self.run_action("mismatch", REPORTED="[1.80001, 2.4]", ATOL="0.0000099")
        self.run_action("mismatch", REPORTED="[2, 2]", ATOL="1")

    def test_fail_closed_without_leaking_inputs(self):
        for invalid in (
            dict(REPORTED=""),
            dict(REPORTED="[1]"),
            dict(REPORTED="[NaN,1]"),
            dict(REPORTED='["secret",2]'),
            dict(REPORTED="[true, 2]"),
            dict(LOWER="maybe"),
            dict(OBSERVED="secret.csv"),
            dict(ATOL="-1"),
            dict(OBSERVED=self.ref.name),
            dict(KEY="missing"),
        ):
            with self.subTest(invalid=invalid):
                self.run_action("invalid", **invalid)
        self.obs.write_text(
            "id,baseline,candidate\nsecret-A,1,not-a-number\n", encoding="utf-8"
        )
        self.run_action("invalid")

    def test_malformed_json_record_and_empty_observation(self):
        self.obs = self.root / "private.jsonl"
        self.obs.write_text('["secret"]\n', encoding="utf-8")
        self.run_action("invalid", REPORTED="[1,2]")
        self.obs.write_text("", encoding="utf-8")
        self.run_action("mismatch")

    def test_higher_is_better_with_custom_schema(self):
        self.ref = self.root / "first.tsv"
        self.obs = self.root / "second.tsv"
        self.ref.write_text("key\tx\ty\nsecret\t0\t1\n", encoding="utf-8")
        self.obs.write_text("key\tx\ty\nsecret\t1\t0\n", encoding="utf-8")
        result = self.run_action(
            "mismatch", KEY="key", FIRST="x", SECOND="y", LOWER="false"
        )
        self.assertEqual(result["ranking_reversed"], "true")

    def test_cannot_read_an_external_file(self):
        with tempfile.TemporaryDirectory() as other:
            path = Path(other) / "secret.csv"
            path.write_text(CSV, encoding="utf-8")
            self.run_action("invalid", OBSERVED=str(path))
            if os.name != "nt":
                (self.root / "link.csv").symlink_to(path)
                self.run_action("invalid", OBSERVED="link.csv")
