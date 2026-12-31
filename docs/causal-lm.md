# Does the reported loss count next-token predictions?

Five tokens give a decoder-only model four predictions. A useful check is to mask the first label without changing the input. The model never predicts that label, so the loss should stay the same.

On the pretrained [GPT-2 checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e), I ran “The capital of France is” through Trainer on CPU. I kept the input IDs fixed at `[464, 3139, 286, 4881, 318]` and changed only the labels. Lower loss is better.

| Labels | Targets | Trainer 5.27.1 | Trainer with [proposed change](https://github.com/huggingface/transformers/pull/52517) | Independent per-target loss |
|---|---:|---:|---:|---:|
| All supplied | 4 | 3.602528 | 4.503160 | 4.503181 |
| First ignored | 4 | 4.503160 | 4.503160 | 4.503181 |
| Middle ignored | 3 | 4.051530 | 5.402040 | 5.402059 |

Dividing the first row's summed loss by five instead of four lowers it by 20%. Ignoring the middle label leaves three scored targets and a denominator of four, a 25% difference. The smaller differences in the last two columns come from computing cross-entropy in float32 and float64 respectively. The proposed change is [one registry entry and a test](https://github.com/huggingface/transformers/pull/52517/files). The table compares local source builds and makes no claim about a future release.

## Check your own Trainer run

From a checkout of EvalIntegrity, use the [two functions in the example](../examples/trainer_loss.py) with an existing model and validation dataset. The hooks are part of the repository examples. The core package has no PyTorch dependency.

```python
from transformers import Trainer
from examples.trainer_loss import causal_stats, pooled_loss

trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=validation_data,
    preprocess_logits_for_metrics=causal_stats,
    compute_metrics=pooled_loss,
)
metrics = trainer.evaluate()
print(metrics["eval_loss"], metrics["eval_token_loss"], metrics["eval_target_count"])
```

1. Supply ordinary unshifted integer labels with shape `[batch, positions]`. Set excluded targets to `-100`, including padding, prompt tokens and any boundaries that should contribute no loss. The hook sees the labels and logits only. An attention mask by itself does not exclude a target.
2. Check `eval_target_count` against the total number of valid labels after dropping position zero **from each sequence**. A row with zero targets contributes zero loss and zero count. An entire evaluation with zero targets raises an error.
3. Compare the original `eval_loss` with `eval_token_loss`. Repeat with a different batch size. A difference is a reason to inspect how the model and evaluator weight examples. It does not identify the cause by itself.

The hook pairs `logits[:, :-1]` with `labels[:, 1:]`. It returns the sum of negative log probabilities and the target count per row. Trainer gathers those pairs before the metric divides the total loss by the total count. A scalar mean computed too early can hide repeated examples or unequal batch weights. The metric changes neither the training loss nor the default evaluation loss.

Use a single floating logits tensor shaped `[batch, positions, vocabulary]`, standard concatenation, `prediction_loss_only=False` and `batch_eval_metrics=False`. The hooks replace the predictions passed to other metrics. The audit assumes ordinary unweighted next-token cross-entropy. Pre-shifted labels, label smoothing, packed sequences with custom attention rules, and custom objectives need their own alignment checks. For same-position prediction, use [the masked LM example](trainer.md).

The hook calculates cross-entropy in float64 in blocks of up to 128 positions. It targets 32 MiB of converted logits per block, with a minimum of one position. The original logits and intermediate operations require additional memory. This is an accuracy check for devices with float64 support. I tested CPU execution.

## Reproduce the checks

Run from the repository root with Python 3.11. After installing the dependencies, the default example runs offline. It initializes tiny GPT-2 and Llama models locally.

```sh
python -m pip install --no-deps .
python -m pip install torch==2.8.0 accelerate==1.16.0 transformers==5.27.1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 ACCELERATE_USE_CPU=true
python -m unittest -v tests.test_token_stats
python -m examples.causal_lm
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29784 --nproc-per-node=2 --module examples.causal_lm
```

[CI](../.github/workflows/checks.yml) runs the tiny models with Transformers 4.57.6 and 5.27.1. To reproduce the pretrained table, run `python -m examples.causal_lm --cached-gpt2` on one worker with the pinned snapshot already in the Hugging Face cache. The command uses `local_files_only=True`. I also ran the example on [upstream ecff27c](https://github.com/huggingface/transformers/commit/ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6) and [the patch e0de21d](https://github.com/RahmatullohToirov/transformers/commit/e0de21d649b04cfcd0aa54d6c96695470ff8f71c) by setting `PYTHONPATH` to each checkout's `src` directory.

### What would make the check fail?

The [replay](../examples/causal_lm.py) takes a separate forward pass without labels, reads the log probability of each next token and adds the results with `math.fsum`. It compares the gathered labels, per-row sums and counts, pooled losses and ranking to this reference. A pooled discrepancy above 0.000001 or a ranking change fails the comparison. The script prints differences in Trainer's default loss as diagnostics so an upstream fix can pass the same check.

- **Unequal counts.** Five rows contain 4, 1, 3, 2 and 4 targets. Both global batch sizes, 2 and 4, leave a partial final batch. On one CPU worker in 5.27.1 with batch size 2, Trainer reported 2.551163 for GPT-2 and 3.479299 for Llama. The 14-target calculation gave 3.487209 and 3.474775, reversing the order. These randomly initialized models test the scoring rule. The result says nothing about which trained model is better.
- **Known answer.** With every output logit set to zero, both models assign probability 1/32 to every token. Their losses must tie at `ln(32)`, about 3.465736. With all labels supplied, Trainer 5.27.1 reported 2.772589 for GPT-2 and 3.465736 for Llama. Both pooled losses matched the known answer.
- **Precision.** A [unit test](../tests/test_token_stats.py) gives the correct token a logit of 16 and 50,256 alternatives a logit of zero. The exact loss is `log1p(50256 * exp(-16))`. Converting a rounded loss to float64 after summing the vocabulary can miss this value.

The replay checks one and two workers with the ordinary Trainer sampler. The single-batch GPT-2 correction alone cannot guarantee correct weighting across batches. For other samplers, [audit the gathered IDs separately](../README.md#check-your-results).
