# Can repeated rows change which agent policy wins?

Rahmatulloh Toirov, 29 December 2026
Evaluation experiment using public trial outcomes

With 114 tasks, one policy led 65 to 64. When I replayed the rows in one particular order across two CPU workers and counted every position, the other policy led 74 to 71. The question is whether an evaluator can detect that change without running either agent again.

[Follow-up with Hugging Face Trainer](trainer.md) checks a second case. The gathered predictions contain all 114 tasks exactly once, yet the reported scalar loss can retain part of a repeated task.

## What changed

I used [Gatecheck’s frozen task table](https://github.com/RahmatullohToirov/gatecheck-agent-reliability/blob/65765e92a0a6dedd35325c2b336e48268252e024/reports/reliability/tasks.tsv), derived from [Sierra Research’s τ²-bench release](https://github.com/sierra-research/tau2-bench/tree/37199f36924c8896f5e048360691f8476cd89ba1/data/tau2/results/final). A task gets one point when the agent solves it on all four attempts. Each row carries one task ID and both policies’ scores. Pairing happens before distribution. The inputs to this replay are the published outcomes of 7,296 simulated attempts. No model was queried.

Two CPU processes take eight rows each per step. Seven complete steps consume 112 tasks. The eighth has two remaining tasks, so the even-batch sampler fills 14 positions with earlier rows. The deliberately naive implementation sums everything returned by raw gather. The control calls gather_for_metrics before reducing to totals and checks its task IDs against the original sequence. The change to the workflow ranking comes from the aggregation in this replay. This experiment makes no claim of an error in the published τ²-bench results or in Accelerate.

## A reproducible example

GPT-4.1 operated alone with a supplied solution plan. The benchmark calls this the solo, oracle configuration. Both policies saw exactly the same selected tasks. The workflow policy adds instructions for how to handle the type of issue.

| Evaluation | Task rows counted | Standard | Workflow |
|---|---:|---:|---:|
| One vote per task | 114 | 65 | 64 |
| Raw gather, sorted task IDs | 128 | 73 | 72 |
| Raw gather, example order | 128 | 71 | 74 |
| Corrected gather, either order | 114 | 65 | 64 |

The first 14 rows in the example include six successes for Standard and ten for Workflow. Adding them a second time shifts the difference by four. The file `witness.csv` lists the entire order. I looked for a reversal after inspecting the data. The first ordering tried, obtained by sorting SHA-256 digests of `padding/0/{task ID}`, exhibited one. This is an illustration. The exact calculation below uses every possible choice of repeated rows.

## How often could this happen?

Suppose every ordering of the 114 distinct tasks is equally likely. The set of 14 repeated rows is then uniform over all 312,629,484,400,483,356 possible subsets. A repeated row can add +1, 0 or −1 to Workflow minus Standard. There are 18 Workflow-only successes, 19 Standard-only successes and 77 ties. For each possible pair of counts p and m, multiply the numbers of ways to choose p of the 18 positive tasks, m of the 19 negative tasks and the remaining rows from the 77 ties. The padded difference is −1 + p − m. Separate strict reversals from ties.

| Global batch size | Repeated tasks | Reversal | Tie |
|---|---:|---:|---:|
| 2 | 0 | 0.00% | 0.00% |
| 4 | 2 | 2.38% | 21.52% |
| 8 | 6 | 12.26% | 21.71% |
| 16 | 14 | 20.79% | 16.97% |

At 14 repeats, 64,995,944,684,204,937 subsets reverse the decision. Only one of eight policy comparisons can reverse in the tested grid. Global batches of 32, 64 or 128 also produce 14 repeated tasks in this calculation. The table `sensitivity.csv` gives all 56 combinations. The two-process replay directly exercises global batches 2, 4, 8 and 16.

The 20.79% is conditional on the fixed narrow margin, uniform matched ordering and deliberately counting repeats. It does not estimate how often published benchmarks misrank agents. Sorting or bucketing can change which tasks repeat. Equal weighting of tasks is part of the scoring definition. The four attempts per task are legitimate trials and must stay in the score.

## Reproduce

Use Python 3.11. The exact calculation needs no installation, credentials, network access or accelerator. From the repository root run

```sh
python3.11 -S -m study.reproduce
python3.11 -S -m study.figure
python3.11 -S -m unittest -v
```

The reproduction script validates the input digest, task alignment, trial bits and totals, then compares both output tables byte for byte. Use `--write` to regenerate the tables. Six tests cover small exhaustive panels, the complete dataset via independent dynamic programming, signs, the mean over orderings, invalid inputs and the recorded example.

For the optional two-process check on macOS or Linux, install the pinned requirements in an isolated environment. Use an available local port. The code binds to the loopback interface.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r study/requirements.txt
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export GLOO_SOCKET_IFNAME=lo
if [ "$(uname -s)" = "Darwin" ]; then
  export GLOO_SOCKET_IFNAME=lo0 TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
fi
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29764 --nproc-per-node=2 --module study.replay
```

I checked 64 paired comparisons on macOS with Python 3.11, PyTorch 2.8.0 and Accelerate 1.16.0. For both orders, all eight comparisons and four local batch sizes, the control recovered all 114 rows in order. The raw outputs matched the expected padding pattern. Two raw reversals in this selected grid are a test result, not a random sample.

### When the global batch exceeds the dataset

The command also handles a last batch that needs multiple passes over the input. Every complete extra cycle adds the original signed margin. If the partial cycle repeats more than half the dataset, count the excluded suffix instead and subtract its margin from a full cycle. A uniform shuffle makes all subsets of that size equally likely. Reversals require opposite strict signs before and after padding. The replay above needs only a single partial cycle.

## Sources

The experimental replay uses fixed [τ²-bench](https://arxiv.org/abs/2506.07982) outcomes through [Gatecheck](https://github.com/RahmatullohToirov/gatecheck-agent-reliability/blob/65765e92a0a6dedd35325c2b336e48268252e024/RELIABILITY.md). The two source MIT notices are included. The optional replay uses [Accelerate’s gather_for_metrics](https://huggingface.co/docs/accelerate/en/package_reference/accelerator#accelerate.Accelerator.gather_for_metrics).
