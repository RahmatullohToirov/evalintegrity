# EvalIntegrity

[![Tests](https://github.com/RahmatullohToirov/evalintegrity/actions/workflows/checks.yml/badge.svg)](https://github.com/RahmatullohToirov/evalintegrity/actions/workflows/checks.yml)
[Study](study/README.md) · [Example data](examples) · [Python API](#use-it-in-python) · [Contributing](CONTRIBUTING.md)

**Would the same model win if each test case counted exactly once?**

EvalIntegrity compares paired scores before and after a distributed evaluation. It flags repeated, missing, unexpected and changed rows, checks whether the winner changed and returns a failure code for CI. For binary scores it can also calculate the exact chance that padding would reverse a ranking under a uniform shuffle.

Runs locally with Python 3.10+ and no runtime dependencies.

## Try it in 30 seconds

```sh
git clone https://github.com/RahmatullohToirov/evalintegrity.git
cd evalintegrity
python -m evalintegrity demo
```

The demo starts with six tasks. Baseline wins 4 to 3. Filling eight slots repeats two tasks that only Candidate solved. Candidate now leads 5 to 4. Removing those two known padding slots restores the original result.

To install the command in a virtual environment, run `python -m pip install .` from the checkout. You can also install the wheel from [GitHub Releases](https://github.com/RahmatullohToirov/evalintegrity/releases).

## A replay with real agent scores

I replayed frozen [τ²-bench](https://arxiv.org/abs/2506.07982) simulation results on two CPU processes. Each of 114 tasks counted as a success only if the agent solved it on all four attempts. Two policies for GPT-4.1 differed by a single task.

| How the rows were counted | Rows | Standard | Workflow | Leader |
|---|---:|---:|---:|---|
| Each task once | 114 | 65 | 64 | Standard |
| Raw gather, selected order | 128 | 71 | 74 | Workflow |
| Same order, gather for metrics | 114 | 65 | 64 | Standard |

![Under uniform task ordering with 14 repeats, Standard leads in 62.24 percent of cases, 16.97 percent tie, and Workflow leads in 20.79 percent.](docs/margins.svg)

**One of eight** policy comparisons could reverse under this padding scheme. The 20.79% applies to that close comparison when the evaluator counts all padding and every task order is equally likely. I deliberately reproduced a counting mistake on stored results. The original benchmark results are unchanged.

```sh
python -m evalintegrity risk study/witness.csv --id task --scores standard workflow --global-batch 16
```

[Read the methods and limitations](study/README.md) · [Inspect the 114 tasks](study/witness.csv) · [Compare all 56 settings](study/sensitivity.csv)

## Check your results

Export the same paired columns from a trusted evaluation and the gathered rows before reducing them to a mean. Use one stable ID per intended observation. When multiple trials count separately, give each task and trial pair its own ID.

```csv
id,baseline,candidate
a,0,1
b,0,1
c,1,0
```

```sh
# This example intentionally exits 1. Add --show-ids to locate the two repeats.
python -m evalintegrity check examples/reference.csv examples/gathered.csv

# Use custom column names for a loss metric. Smaller means are better.
python -m evalintegrity check reference.jsonl gathered.jsonl --id trial_id --scores loss_a loss_b --lower-is-better --atol 1e-6 --json
```

| Exit | Meaning |
|---:|---|
| 0 | Check passed, risk calculation completed, or demo finished |
| 1 | The observed rows or the winner differ from the reference |
| 2 | Invalid input, option or file |

CSV, TSV and JSON Lines files can be mixed. Every ID must be a nonempty string or integer. Integer 7 and string `"7"` match. Reference IDs must be unique. Observations can arrive in any order. Empty observed results fail. Numeric score differences use absolute tolerance, zero by default. Changing the winner or turning a tie into a win still fails within tolerance. Extra fields are ignored.

By default the CLI prints counts. Use `--show-ids` only where the affected IDs can safely enter logs. The tool reads local files and never sends data to a service.

## Use it in Python

```python
from evalintegrity import audit, padding_risk

rows = [
    {"id": "a", "baseline": 0, "candidate": 1},
    {"id": "b", "baseline": 1, "candidate": 0},
    {"id": "c", "baseline": 1, "candidate": 0},
]
report = audit(rows, rows + rows[:1])
assert report.repeated_ids == ("a",)
assert report.observed.winner is None  # a tie
assert not report.ok
risk = padding_risk(rows, global_batch=4)
assert risk.tie_probability == 1 / 3
```

`audit` accepts iterables of mappings. Use `report.as_dict()` for counts and `report.as_dict(show_ids=True)` for ID lists. `risk.as_dict()` returns exact subset counts as decimal strings for JSON consumers. A tied reference has no strict reversal probability.

## What this checks

- **Row integrity.** The comparison assumes equally weighted paired means. A reference with a different model seed or different inputs can produce legitimate changes. Inspect the rows before assigning a cause. EvalIntegrity never silently removes duplicates.
- **Padding sensitivity.** Risk uses paired binary scores and cycles through the start of a uniformly shuffled list to fill the last global batch. Global batch size is the total across workers. The exact calculation supports up to 512 rows in the smaller of the partial prefix and its complement. See the [counting rule](study/README.md#how-often-could-this-happen).
- **Scope.** These checks do not establish the quality of the labels, identify the cause of a changed prediction or recompute nonlinear metrics such as AUROC. A raw gather can be appropriate when the caller accounts for padding. See [Accelerate’s metric gathering](https://huggingface.co/docs/accelerate/en/package_reference/accelerator#accelerate.Accelerator.gather_for_metrics) and the [TorchMetrics discussion of distributed sampling](https://lightning.ai/docs/torchmetrics/stable/user-guide/overview).

## Development

```sh
python -S -m unittest discover -v
python -S -m study.reproduce
python -S -m study.figure
```

[Two-process replay](study/README.md#reproduce) · [Test coverage and contribution guide](CONTRIBUTING.md) · [Citation](CITATION.cff)

MIT licensed. The derived study data retain the [Sierra Research](study/SOURCE-LICENSE.txt) and [Gatecheck](study/GATECHECK-LICENSE.txt) notices. Future work includes unequal token weights and samplers that repeat different rows on each worker.
