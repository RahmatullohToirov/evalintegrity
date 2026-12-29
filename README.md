# EvalIntegrity

[![Tests](https://github.com/RahmatullohToirov/evalintegrity/actions/workflows/checks.yml/badge.svg)](https://github.com/RahmatullohToirov/evalintegrity/actions/workflows/checks.yml)
[Integrations](docs/integrations.md) · [MMLU-ProX](study/mmlu_prox/README.md) · [Agent study](study/README.md) · [Python API](#use-it-in-python) · [Contributing](CONTRIBUTING.md)

**Would the same model win if each test case counted exactly once?**

EvalIntegrity compares paired scores before and after a distributed evaluation. It flags repeated, missing, unexpected and changed rows, checks whether the winner changed and returns a failure code for CI. For binary scores it can also calculate the exact chance that padding would reverse a ranking under a uniform shuffle.

Runs locally with Python 3.10+ and no runtime dependencies.

## Try it in 30 seconds

```sh
python -m pip install evalintegrity-audit
python -m evalintegrity demo
```

The demo starts with six tasks. Baseline wins 4 to 3. Filling eight slots repeats two tasks that only Candidate solved. Candidate now leads 5 to 4. Removing those two known padding slots restores the original result.

Install [`evalintegrity-audit` from PyPI](https://pypi.org/project/evalintegrity-audit/) in a fresh virtual environment. The command and Python module are both named `evalintegrity`. For an offline install, download the wheel from [GitHub Releases](https://github.com/RahmatullohToirov/evalintegrity/releases).

To run the studies and examples below, clone the repository and work from its root.

```sh
git clone https://github.com/RahmatullohToirov/evalintegrity.git
cd evalintegrity
```

## Check an existing evaluation

| What you have | Where to start |
|---|---|
| Two lm-eval sample logs | [Pair matching documents and measure padding risk](docs/integrations.md#eleutherai-lm-evaluation-harness) |
| Cross-validation predictions | [Check scikit-learn folds for missing or repeated examples](docs/integrations.md#scikit-learn) |
| Distributed scores | [Compare raw and corrected gathers on two CPU workers](study/mmlu_prox/README.md#two-cpu-workers) |
| CSV, TSV or JSONL exports | [Fail a CI job if the gathered rows differ](#check-your-results) |

## Can padding the last batch change the result?

On the English Biology split of MMLU-ProX, Olmo led Llama **453 to 452**. In a controlled two-worker replay, counting 51 repeated rows turned that lead into a **486 to 486 tie**. Removing the padding restored the original scores.

![On 717 Biology questions, uniform ordering with 51 repeated rows gives Olmo a 56.65 percent chance to lead, a tie in 11.11 percent and Llama a lead in 32.24 percent.](study/mmlu_prox/biology.svg)

I verified **23,518 extracted answers** against their targets across all 14 subjects. Both overall scores matched the [runs published by gililior](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions/tree/7ed529332cc75dfa3700ee35cbfb802d54f779a3). The overall winner stayed the same at all five tested batch sizes. The chart shows hypothetical uniform shuffles of the close Biology comparison. In the 42 file-order replays I observed one tie and no reversals.

[Reproduce the results](study/mmlu_prox/README.md) · [Check the source logs](study/mmlu_prox/README.md#verify-against-the-source-logs) · [Inspect all 75 settings](study/mmlu_prox/sensitivity.csv)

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
python -S -m study.mmlu_prox
```

[Two-process replay](study/README.md#reproduce) · [Test coverage and contribution guide](CONTRIBUTING.md) · [Citation](CITATION.cff)

The code is MIT licensed. The [MMLU-ProX score pairs and analysis](study/mmlu_prox/README.md#attribution) use CC BY 4.0. The agent study data retain the [Sierra Research](study/SOURCE-LICENSE.txt) and [Gatecheck](study/GATECHECK-LICENSE.txt) notices. Future work includes unequal token weights and samplers that repeat different rows on each worker.
