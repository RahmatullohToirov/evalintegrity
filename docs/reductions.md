# Check a reported average

A **pooled mean** gives each scored item the same weight. An **equal-group mean** gives each nonempty group the same weight. They answer different questions. Use `reduce` when your intended result is the pooled mean of two models on the same items.

## Two batches, ten targets

The [example](../examples/batches.csv) uses invented losses. Smaller is better.

| Batch | Scored targets | Baseline mean loss | Candidate mean loss |
|---|---:|---:|---:|
| Short | 1 | 0 | 3 |
| Long | 9 | 2 | 1 |

Averaging the two batch means gives 1 and 2. Baseline wins. Counting each target once gives (0 + 9 × 2) / 10 = 1.8 and (3 + 9 × 1) / 10 = 1.2. Candidate wins.

Run from the repository root with EvalIntegrity 0.3 or newer.

```sh
# Deliberately fails with exit 1. The logged values match equal batch weighting.
python -m evalintegrity reduce examples/batches.csv --reported 1 2 --lower-is-better

# Exits 0. The logged values and total number of targets agree.
python -m evalintegrity reduce examples/batches.csv --reported 1.8 1.2 --lower-is-better --expected-count 10 --json
```

The first command displays the pooled average, the equal-group average and the reported scores. A match with equal weighting is a clue. Several computations can give the same result, especially with equal group sizes.

## Use the Python API

```python
from evalintegrity import audit_reduction

groups = [
    {"id": "short", "count": 1, "baseline": 0, "candidate": 3},
    {"id": "long", "count": 9, "baseline": 2, "candidate": 1},
]
result = audit_reduction(
    groups, reported=(1, 2), expected_count=10, lower_is_better=True,
)
assert result.reversed and result.matches_unweighted
assert result.pooled.means == (1.8, 1.2)
assert result.absolute_errors == (0.8, 0.8)
assert not result.ok
```

Use `result.as_dict()` to serialize the report. No group IDs appear in reports. The input iterable is scanned once. Its unique group IDs are retained to detect duplicates.

## Which values to export

| Field or option | Meaning |
|---|---|
| `--id` | Unique group key, default `id`. Include worker and step when both are needed for uniqueness. |
| `--count` | Column containing the number of scored items shared by both models, default `count`. Use finite, nonnegative integer counts. |
| `--scores A B` | Two group means in order, default `baseline candidate`. With `--sums` supply the two group totals instead. |
| `--reported A B` | The two overall means your evaluator actually logged. These remain means even with `--sums`. |
| `--expected-count N` | Optional positive total from an independent source. A mismatch fails the audit even when both scores agree. |
| `--atol T` | Maximum absolute error per reported mean, default zero. Set this for rounded logs. A changed winner or tie always fails. |

For means, multiply each value by its count, sum the products and divide by the total count. For sums, divide the sum of all totals by the total count. Empty groups are allowed only with `--sums` and two zero totals. They are excluded from both averages. A file with no scored items is invalid.

The comparisons use exact ratios of the supplied decimal values. Reported values, errors and displayed averages use floating point. A rounded display can hide a small difference. Check the absolute errors and use a tolerance consistent with the precision of your logs. The CLI accepts CSV, TSV and JSONL. It exits 0 on agreement, 1 on mismatch and 2 on invalid input.

## Token losses in PyTorch

For ordinary unweighted token cross-entropy, count the labels that contribute to the loss after masking and any causal shift. Store the loss **sum** before dividing, so a batch with every label ignored contributes zero. Use both models on identical target positions. Compute perplexity only after pooling the losses.

```sh
# With the optional PyTorch dependency from study/requirements.txt
python -m examples.token_loss
```

The [CPU example](../examples/token_loss.py) checks three patterns of target counts, all 120 orders of five synthetic sequences and batch sizes 1 through 5. Every pooled result matches the full-batch PyTorch cross-entropy within 1e-12. The comparison uses synthetic logits designed to make the two models disagree. Equal-batch results are logged to 12 decimal places.

| Valid targets per sequence | Pooled checks passed | Equal-batch mismatches | Strict reversals among mismatches |
|---|---:|---:|---:|
| 1, 1, 1, 8, 8 | 600 | 480 | 252 |
| 0, 1, 1, 8, 8 | 600 | 392 | 88 |
| 3, 3, 3, 3, 3 | 600 | 360 | 48 |

In the last row every sequence has the same number of targets. The final batch can still be shorter than the others. These counts apply only to the controlled example.

## Masked action losses

The [six-frame example](../study/masked_actions.md) checks how two policies can switch places when the same four-chunk global batch is split between workers. Use the [four-row CSV](../examples/action_chunks.csv) to compare the logged losses with an average over valid positions.

## Limits

Use the [row audit](../README.md#check-your-results) first when possible. Group counts alone cannot reveal one missing item replaced by another. The same denominator must apply to both models. Class-weighted loss, distinct tokenizations with unequal target counts and nonlinear metrics such as F1 need other aggregation rules. When the goal is equal weighting across subjects, the unweighted mean may be exactly what you want. The exit status of `reduce` always tests the pooled rule.

[Inspect the 91 MMLU-ProX subject pairs](../study/mmlu_prox/README.md#does-each-subject-get-one-vote)
