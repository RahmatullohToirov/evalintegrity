# Is the validation loss weighted by scored tokens?

Five sequences contain 19 scored tokens. The first three sequences each have one target. The last two have eight each. Two fixed token classifiers make opposite predictions. Which one has lower loss?

| Evaluation on the same five sequences | Baseline loss | Candidate loss | Lower loss |
|---|---:|---:|---|
| Trainer `eval_loss`, batch size 1 | 1.24859 | 1.84859 | Baseline |
| Trainer `eval_loss`, batch size 5 | 2.57490 | 0.52227 | Candidate |
| Per-token metric, every batch size tested | 2.57490 | 0.52227 | Candidate |

The baseline does better on three sequences. The candidate does better on 16 tokens. A change in the evaluation batch size can change the answer even with a single CPU worker, fixed labels and no sampling.

For equal target counts on multiple workers, see [the separate padding replay](../study/trainer.md). It checks scalar losses and the gathered predictions for all 120 orders of five examples.

## Reproduce in a clean environment

Clone the repository and run these commands from its root with Python 3.11. The integration uses the [published package](https://pypi.org/project/evalintegrity-audit/0.3.0/) and a [standalone example](../examples/trainer_loss.py). PyTorch, Accelerate and Transformers are optional.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install evalintegrity-audit==0.3.0 torch==2.8.0 accelerate==1.16.0 transformers==5.27.1
HF_HUB_OFFLINE=1 python examples/trainer_loss.py
```

To compare versions, use a second environment with `transformers==4.57.6`. Once installed, the example runs locally with no model or dataset downloads. [CI runs both versions](../.github/workflows/checks.yml) against the repository package.

## Add a per-token metric to Trainer

Use this for unweighted cross-entropy on token classification or masked language modeling. Each position in `labels` aligns with the same position in `logits`. Labels of −100 are ignored. The functions below live in the repository's example file. Run from a checkout or copy the two functions into your project.

```python
from transformers import Trainer
from examples.trainer_loss import pooled_loss, token_stats

trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=validation_data,
    preprocess_logits_for_metrics=token_stats,
    compute_metrics=pooled_loss,
)
scores = trainer.evaluate()
print(scores["eval_token_loss"], scores["eval_target_count"])
```

The preprocessing hook keeps a sum and target count for each sequence. The metric adds those sums and counts separately, then divides once. This avoids storing the full set of vocabulary logits across batches. It leaves `eval_loss` available for comparison. Check the target count against your data before relying on the metric.

Use default concatenation, `prediction_loss_only=False` and `batch_eval_metrics=False`. The example expects one logits tensor of shape `[batch, positions, classes]`. It replaces the predictions passed into `compute_metrics`, so other metrics needing logits must preserve what they need. For next-token prediction, use [`causal_stats` with unshifted labels](causal-lm.md). Label smoothing, class weights, custom loss functions and distributed sampling need separate validation.

## Compare the scores independently

The two classifiers use logits 3 and 0, in opposite orders. For each scored target the correct class has loss `log(1 + exp(-3))` or `log(1 + exp(3))`. The script computes both values with Python's math library. [EvalIntegrity](reductions.md) multiplies each sequence's value by its valid target count, divides the sum by the total count and compares each logged pair to this reference with absolute tolerance 0.000001. A change of winner also fails the check.

In these two versions the evaluation loop [repeats a scalar batch loss](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/trainer.py#L4696) for the batch's examples. See also the [5.27.1 loop](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/trainer.py#L3055). In the fixture, the model itself averages across valid tokens within each batch. The script separately verifies that the default score agrees with weighting those batch means by the number of sequences in each batch.

There are ten ways to place the two eight-target sequences among the five positions. I tested every placement at each batch size. Both version runs produced the counts below.

| Batch size | Pairs tested | Default loss differs from pooled mean | Strict ranking reversals | Per-token metric matches |
|---:|---:|---:|---:|---:|
| 1 | 10 | 10 | 10 | 10 |
| 2 | 10 | 10 | 2 | 10 |
| 3 | 10 | 10 | 1 | 10 |
| 4 | 10 | 10 | 0 | 10 |
| 5 | 10 | 0 | 0 | 10 |
| **Total** | **50** | **40** | **13** | **50** |

**Control.** With three valid targets in every sequence, both metrics matched the reference in all 50 configurations. The synthetic cases deliberately make model performance depend on target count. The reversal rate describes only this fixture.

**Masked language model.** Two tiny DistilBERT models use randomly initialized weights and a fixed mask with 0, 1, 2, 4 and 8 targets per sequence. The script indexes the actual target log probabilities from a full forward pass for each model. The new metric matched those 15-target averages at all five batch sizes. The zero-target sequence contributes zero to both totals. Evaluating only that sequence raises a clear error.

**Related work.** Transformers discussions [#24839](https://github.com/huggingface/transformers/issues/24839) and [#39241](https://github.com/huggingface/transformers/issues/39241) already discuss dependence on batch size. This example tests the effect on a paired ranking and supplies a separate per-token metric. It uses one CPU worker. The [distributed sampler discussion](https://github.com/huggingface/transformers/issues/49979) concerns a different source of error.
