# Contributing to EvalIntegrity

The most useful issue is a small example where the audit disagrees with an independently computed result. Include the Python and library versions, expected and observed counts, and the command you ran. Replace private examples with invented IDs and scores. Keep credentials and real user data out of logs.

To propose a change, add a failing test and a short explanation of the evaluation rule it protects. Run these commands at the repository root with Python 3.10 or later.

```sh
python -S -m unittest discover -v
python -S -m study.reproduce
python -S -m study.figure
python -S -m study.mmlu_prox
```

For changes to the lm-eval adapter, test with invented records before running the [optional source check](study/mmlu_prox/README.md#verify-against-the-source-logs). Keep full logs out of pull requests. For cross-validation changes, run the [scikit-learn example](docs/integrations.md#scikit-learn).

For changes to the Trainer hooks, run the [two-version token loss example](docs/trainer.md#reproduce-in-a-clean-environment). Keep model initialization and inputs local. A change in upstream averaging should be investigated before updating expected rankings.

Run the [next-token checks](docs/causal-lm.md#reproduce-the-checks) on one and two CPU workers. Compare both label masks to the same prediction targets. The optional pretrained case uses a cached checkpoint.

For changes to distributed loss aggregation, run the [one-worker and two-worker replay](study/trainer.md#reproduce). Compare the local forward calls, post-gather rows and scalar loss separately.

The core library uses only the standard library. The optional [distributed replay](study/README.md#reproduce) uses PyTorch and Accelerate. If changing the counting rule, compare against direct enumeration on small samples. Include ties and cases where the batch exceeds the dataset. If an output changes, explain the difference before regenerating any study tables.

## Data flow

1. The CLI parses each input into rows. The API also accepts mappings directly.
2. The audit indexes one reference pair per observation and scans the observed rows once. It retains counts by ID and a set of changed IDs. Time and memory scale with row count and distinct ID count respectively for fixed precision scores.
3. The risk calculation groups per-row binary differences by sign. It counts repeated subsets using exact integer arithmetic. Work is quadratic in the smaller of the partial prefix and complement lengths, plus one pass over the rows.
4. The reduction check uses exact ratios for pooled and equal-group means. Test against expanding small groups into individual items. For the optional PyTorch check, run `python -m examples.token_loss` with the replay dependencies.
5. The study reconstructs the comparison grid from a pinned input and checks its own derived CSV files and figure.

The tests compare the counting rule with direct enumeration on small panels and an independent dynamic program on each of the eight full panels. CLI tests run the package in a separate interpreter without site packages.

[Release instructions](docs/releasing.md) cover the source archive, wheel and PyPI verification.
