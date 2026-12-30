# Correct predictions, reversed ranking

I evaluated two fixed regressors on five rows. Both workers returned the same five IDs and predictions after gathering. The scalar loss reported by Hugging Face Trainer picked a different winner from the mean squared error of those predictions.

| Same five rows, global batch of four | First model | Second model | Lower loss |
|---|---:|---:|---|
| One CPU worker, `eval_loss` | **1.8** | 2.4 | First |
| Two CPU workers, `eval_loss` | 2.7 | **1.5** | Second |
| Two CPU workers, recomputed from predictions | **1.8** | 2.4 | First |

I ran all 120 permutations of the five distinct IDs. With two workers, at least one scalar differed in **84 orders** and the ranking reversed in **42**. With one worker both counts were zero. The per-example calculation matched the reference in every run. Transformers 4.57.6, 5.27.1 and the [December 30 source revision](https://github.com/huggingface/transformers/commit/ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6) gave the same counts.

This controlled example follows [Transformers #49979](https://github.com/huggingface/transformers/issues/49979), closed on December 30, 2026. The [linked PR](https://github.com/huggingface/transformers/pull/50524) closed without merging. The [source tested after closure](https://github.com/huggingface/transformers/blob/ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6/src/transformers/trainer.py#L3121-L3123) still repeats each local batch loss before gathering. Each row has one target, which isolates padding from [unequal target counts](../docs/trainer.md).

## Which checkpoint does Trainer restore?

With two CPU workers and five evaluation rows, `load_best_model_at_end=True` restored **checkpoint 2**. On the five distinct rows its MSE was 2.4. Selecting by the mean of the gathered squared errors restored **checkpoint 1**, whose MSE was 1.8.

| Evaluation setup | Selection metric | Step 1 | Step 2 | Restored weight |
|---|---|---:|---:|---|
| Five rows, one worker | Default loss | 1.8 | 2.4 | 0 (step 1) |
| Five rows, two workers | Default loss | 2.7 | 1.5 | 1 (step 2) |
| Five rows, two workers | Per-example MSE | 1.8 | 2.4 | 0 (step 1) |
| Eight rows, one or two workers | Either metric | 1.125 | 1.5 | 0 (step 1) |

The [training example](../examples/trainer_checkpoints.py) runs two real SGD updates with one trainable scalar. On each training example it predicts the weight `w` against target 2. Starting at −2, a learning rate of 0.25 gives weights 0 and 1. For each validation pair `(a, b)` in the [table below](#how-a-repeated-row-survives-trimming), the input encodes an offset and slope so the prediction is `a + w × (b − a)`. This deliberately recreates the five-row comparison. The control adds three rows with zero error for both checkpoints, making two complete global batches.

I ran each configuration without a metric callback, with a callback and explicit `eval_loss` selection, and with `eval_row_mse` selection. Adding the callback alone never changed the result. The script checks both saved weight files, the selected checkpoint path and the model's final parameter. In the callback runs it also checks every gathered ID and squared error. The checkpoints are temporary and all workers run on one machine.

**For scalar regression**, pass the [per-example metric](#how-a-repeated-row-survives-trimming) as `compute_metrics`, set `metric_for_best_model="eval_row_mse"` and set `greater_is_better=False`. This changes checkpoint selection. Trainer still logs its original `eval_loss`. This experiment uses synthetic inputs and does not measure how frequently real training runs choose a different checkpoint.

## Reproduce

For a single order, [run the standalone prediction check](../docs/action.md#replay-the-five-rows). It uses `Trainer.predict` and exports the squared errors and both sets of means without importing EvalIntegrity. The full experiment below uses `Trainer.evaluate` and tests all 120 orders.

From the repository root, use Python 3.11. The [arithmetic](trainer.py) and [independent checks](../tests/test_trainer.py) need only the standard library.

```sh
python3.11 -S -m study.trainer
python3.11 -S -m unittest tests.test_trainer -v
```

To exercise [Trainer.evaluate](trainer_replay.py) itself, run the following in an isolated environment. Repeat with `transformers==4.57.6` in a second environment to compare releases. The runs use local data and CPU workers on the same machine. No model weights, credentials or remote dataset are needed.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 accelerate==1.16.0 transformers==5.27.1
export HF_HUB_OFFLINE=1 ACCELERATE_USE_CPU=true OMP_NUM_THREADS=1
case "$(uname -s)" in
  Darwin) export GLOO_SOCKET_IFNAME=lo0 TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1 ;;
  Linux) export GLOO_SOCKET_IFNAME=lo ;;
esac
python -m study.trainer_replay
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29774 --nproc-per-node=2 --module study.trainer_replay
```

Each run checks the row IDs sent to every worker, the IDs and losses recovered after gathering, the mean computed by `compute_metrics`, and the scalar against the expected aggregation rule. The tolerance is 0.000001. The two-version [CI workflow](../.github/workflows/checks.yml) pins the observed behavior. A future change in Trainer may require updating the expected counts after reviewing the new results.

To verify checkpoint selection, run these commands in the same environment.

```sh
python -m examples.trainer_checkpoints
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29791 --nproc-per-node=2 --module examples.trainer_checkpoints --expect-reversal
```

The flag requires the observed reversal on the five-row example and correct selection on the eight-row control. **Omit the flag to check a candidate fix.** In that mode both metrics must match the direct MSE, so the two-worker command intentionally fails on the tested revisions.

To reproduce the source check, use a separate Transformers checkout at the revision below and run both sets of commands again. The replay reports the imported module version, which can differ from the installed wheel. I ran this snapshot locally with PyTorch 2.8.0 and Accelerate 1.16.0. CI uses the two released Transformers versions.

```sh
git clone --filter=blob:none --no-checkout https://github.com/huggingface/transformers.git .work/transformers-source
git -C .work/transformers-source sparse-checkout set src/transformers
git -C .work/transformers-source checkout --detach ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6
export PYTHONPATH="$PWD/.work/transformers-source/src"
python -c 'import transformers; print(transformers.__version__, transformers.__file__)'
```

## How a repeated row survives trimming

All labels are zero. The model selects one of two fixed prediction columns. The first input column carries an ID with coefficient zero.

| ID | First prediction | Second prediction | First squared error | Second squared error |
|---:|---:|---:|---:|---:|
| 0 | 3 | 0 | 9 | 0 |
| 1 | 0 | 1 | 0 | 1 |
| 2 | 0 | 1 | 0 | 1 |
| 3 | 0 | 1 | 0 | 1 |
| 4 | 0 | 3 | 0 | 9 |

| Evaluation step | Worker 0 sees | Worker 1 sees | IDs retained after gathering |
|---|---|---|---|
| First | 0, 1 | 2, 3 | 0, 1, 2, 3 |
| Last | 4, 0 | 1, 2 | 4 |

Worker 0 averages rows 4 and 0, giving 4.5 for each model. Trainer repeats each local mean for each position before gathering ([4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/trainer.py#L4696), [5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/trainer.py#L3055)). Trimming the last three slots leaves one copy of 4.5 where row 4 alone should contribute 0 or 9. The resulting scores are (9 + 4.5) / 5 and (3 + 4.5) / 5.

**Practical check.** For ordinary regression with one scalar target per row, compare `eval_loss` with a separate mean squared error computed after gathering.

```python
def compute_metrics(prediction):
    estimates = prediction.predictions.reshape(-1).astype("float64")
    labels = prediction.label_ids.reshape(-1).astype("float64")
    if estimates.shape != labels.shape or not len(labels):
        raise ValueError("Expected paired scalar predictions and targets")
    return {"row_mse": float(((estimates - labels) ** 2).mean())}
```

Pass this function as `compute_metrics` and compare `eval_row_mse` with `eval_loss`. Check row identity too. The [replay](trainer_replay.py) uses `include_for_metrics=["inputs"]` to keep IDs and checks them with `audit`. The snippet assumes aligned, unmasked scalar predictions and labels. Other objectives need their own per-example computation.

## Replay on 114 saved tasks

I reused the [original agent study](README.md) and its [frozen task order](witness.csv). A failure is 1 if the agent missed any of its four attempts, otherwise 0. Squaring a binary failure flag preserves it. The two regressors simply replay these recorded flags. The smaller loss wins.

Standard failed on 49 tasks and Workflow on 50. Their one-worker losses were **0.429825 and 0.438596**. These were also the per-row results for every two-worker run. The table shows the two-worker scalar loss, in Standard / Workflow order.

| Global batch | Selected order | Lower loss | Sorted by task ID | Lower loss |
|---:|---:|---|---:|---|
| 4 | 0.429825 / 0.438596 | Standard | 0.429825 / 0.438596 | Standard |
| 8 | 0.429825 / 0.429825 | Tie | 0.434211 / 0.438596 | Standard |
| 16 | 0.427632 / 0.425439 | Workflow | 0.429825 / 0.436404 | Standard |
| 32 | 0.430921 / 0.427632 | Workflow | 0.428728 / 0.437500 | Standard |

The selected order was originally chosen to demonstrate a reversal when all padding was counted. This replay uses the same order with a different aggregation rule. It does not show that the original benchmark used Trainer or that its published results were wrong. See [source and license details](README.md).

## How often under a uniform shuffle?

Let `b` be the local batch size, `n` the number of rows and `r = n % b`. With an even sampler filling from the start, a wholly padded worker batch disappears after trimming. If `r = 0`, every retained worker batch is complete and its scalar mean gives the right aggregate here.

Otherwise the mixed batch contains the last `r` real rows and the first `b − r` repeated rows. Let their respective loss sums be `T` and `H`. The correct total includes `T`. Trimming leaves `r` copies of the mixed mean, so the total changes by

```text
r × (T + H) / b − T  =  (r × H − (b − r) × T) / b
```

Apply the same formula to paired loss differences. For a uniformly shuffled list of at least one global batch, the two sets are disjoint. There are `choose(n, r) × choose(n − r, b − r)` equally likely set pairs when `r > 0`. The [exact count](trainer.py) groups binary loss differences by sign. A [second calculation](../tests/test_trainer.py) assigns each individual ID to the suffix, the prefix or neither and checks every margin count.

| Global batch | Local batch | Strict reversal | Tie |
|---:|---:|---:|---:|
| 4 | 2 | 0.0000% | 0.0000% |
| 8 | 4 | 1.2164% | 7.6135% |
| 16 | 8 | 5.2974% | 5.5099% |
| 32 | 16 | 7.7534% | 4.0013% |

These are conditional probabilities for this particular pair of policies. At global batch 16, only six repeated rows share a local mean with the last two real rows. Eight other repeated slots are discarded together. The earlier [raw gather calculation](README.md#how-often-could-this-happen) counts all 14 repeats, so its probability answers a different question.

The calculation assumes two workers, contiguous local batches, one equally weighted additive loss per example and cyclic prefix padding. It excludes variable token weights, rank-dependent model outputs, custom samplers and reduction across devices inside the model.
