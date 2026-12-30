# Same global batch, different winner

Two policies predict actions for the same six frames. The same six chunks enter evaluation exactly once. At global batch size four, switching from one CPU worker to two changes which policy has the smaller loss.

This constructed example explores the masked-loss limitation documented in [LeRobot PR #5561](https://github.com/huggingface/lerobot/pull/5561) at [`ac436a8`](https://github.com/huggingface/lerobot/commit/ac436a8afd1ebcdf5aa7368addfcbe7116f212f4). The proposed helper weights each local batch loss by its number of real chunks. That works for a mean over chunks. The ACT policy computes a mean over **valid action positions within each batch**. A chunk near the end of an episode can have fewer valid positions.

| Scoring rule | Policy A | Policy B | Lower loss |
|---|---:|---:|---|
| One vote per chunk | 179/360 | 181/360 | A |
| One vote per valid position | 9/21 | 12/21 | A |
| One worker × four chunks | 13/27 | 14/27 | A |
| Two workers × two chunks each | 61/120 | 59/120 | B |

## Reproduce with Python alone

Run from the EvalIntegrity repository root with Python 3.10 or newer.

```sh
python -S -m study.masked_actions
python -S -m unittest tests.test_masked_actions -v
```

To check a report intended to weight each valid scalar equally, use the [four local sums and counts](../examples/action_chunks.csv). The first command exits 1 for a reversed ranking. The second exits 0 for the pooled totals.

```sh
python -m evalintegrity reduce examples/action_chunks.csv --sums --expected-count 21 --lower-is-better --atol 1e-9 --reported 0.5083333333 0.4916666667
python -m evalintegrity reduce examples/action_chunks.csv --sums --expected-count 21 --lower-is-better --atol 1e-9 --reported 0.4285714286 0.5714285714
```

## Where the weights change

Use one scalar per frame, zero targets and fixed absolute errors `110001` for A and `001110` for B. A chunk starts at every frame and looks ahead up to six positions, including its start. The valid lengths are 6, 5, 4, 3, 2 and 1. Overlapping predictions intentionally count as separate positions. Padded positions contribute nothing.

With one worker, the first four chunks contain 18 valid positions and the last two contain three. A has error sums 7 and 2. Weighting each batch mean by the number of chunks gives `(4 × 7/18 + 2 × 2/3) / 6 = 13/27`.

With two workers, chunk starts are assigned by stride. Each worker executes two real forwards. No extra forward is needed to balance the workers.

| Worker | Step | Chunk starts | Real chunks | Valid positions | A error sum | B error sum |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 0 | 0, 2 | 2 | 10 | 4 | 6 |
| 0 | 1 | 4 | 1 | 2 | 1 | 1 |
| 1 | 0 | 1, 3 | 2 | 8 | 3 | 5 |
| 1 | 1 | 5 | 1 | 1 | 1 | 0 |

A now scores `(2 × 4/10 + 1/2 + 2 × 3/8 + 1) / 6 = 61/120`. The last position on worker 1 has as much weight as both positions on worker 0's final step combined.

**Choose the denominator before reducing.** For a mean per valid scalar, sum the masked absolute errors and valid scalar counts across workers, then divide once. For a mean per chunk, divide within each chunk first, then average those values. Either choice preserves its own result across these layouts. A scalar batch loss and a chunk count alone cannot recover the valid-position mean.

## How often in this small search?

I enumerated all binary frame-error traces for two episode lengths, comparing each unordered pair of distinct traces once. The denominator keeps pairs where the per-chunk and per-position means agree on a strict winner. A reversal here requires one worker to agree with that winner and two workers to favor the other policy. Ties are excluded from the reversal count.

| Frames | Horizon | All pairs | Reference agreement | 1×4 → 2×2 | 1×2 → 2×2 |
|---:|---:|---:|---:|---:|---:|
| 6 | 6 | 2,016 | 1,827 | 1 | 1 |
| 7 | 3 | 8,128 | 7,048 | 0 | 6 |

Only the first comparison holds global batch size fixed. For seven frames, switching one worker from batch two to batch four already reproduces the two-worker result for every trace. This control separates the effects of batch size and worker count. I selected the six-frame example after searching for a reversal. These counts describe synthetic inputs and do not estimate how often trained policies change rank.

## Check the proposed implementation

I ran the pinned [ACT forward method](https://github.com/huggingface/lerobot/blob/ac436a8afd1ebcdf5aa7368addfcbe7116f212f4/src/lerobot/policies/act/modeling_act.py#L140-L167), [evaluation helper](https://github.com/huggingface/lerobot/blob/ac436a8afd1ebcdf5aa7368addfcbe7116f212f4/src/lerobot/scripts/lerobot_train.py#L327-L376) and [rank plan](https://github.com/huggingface/lerobot/blob/ac436a8afd1ebcdf5aa7368addfcbe7116f212f4/src/lerobot/utils/eval_plan.py) in isolation on CPU with Python 3.11, PyTorch 2.8.0 and Accelerate 1.16.0. The predictor returned fixed values and the VAE term was disabled. I used the actual PyTorch data loader and Accelerate reductions, including two Gloo processes.

Each of the 192 traces ran in three layouts, once with masks and once with a horizon of one as an unmasked control. All **1,152 scalar losses** agreed with the corresponding calculation within `1e-7`. This checks the implemented weighting rule. The full LeRobot package, training loop, real robot data and accelerator hardware were outside the test.

The [optional adapter](../examples/lerobot_loss.py) also has an entry point for an existing LeRobot environment with the PR revision and training dependencies installed (Python 3.12+). The commands below use those package imports. My isolated run passed the reviewed functions directly to `check`. The [standard library tests](../tests/test_masked_actions.py) run in CI without fetching or executing pull request code.

```sh
export HF_HUB_OFFLINE=1 ACCELERATE_USE_CPU=true OMP_NUM_THREADS=1
case "$(uname -s)" in
  Darwin) export GLOO_SOCKET_IFNAME=lo0 TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1 ;;
  Linux) export GLOO_SOCKET_IFNAME=lo ;;
esac
python -m examples.lerobot_loss
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29778 --nproc-per-node=2 --module examples.lerobot_loss
```
