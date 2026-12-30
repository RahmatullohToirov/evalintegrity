# Check evaluation results in GitHub Actions

Five predictions can arrive exactly once and still produce the wrong winner. This action checks the gathered rows against a trusted file, then checks the two means your evaluator reported against the same reference.

## Try it without a model

Copy [try-evalintegrity.yml](../.github/workflows/try-evalintegrity.yml) into `.github/workflows/` on your default branch. In **Actions → Try EvalIntegrity**, select **Run workflow**. The job writes five pairs of squared errors in opposite row orders. It needs no checkout, package installation or secrets.

| Reported losses in the example | Rows match | Means match | Result |
|---|---|---|---|
| `[1.8, 2.4]` | Yes | Yes | Pass. Baseline wins. |
| `[2.7, 1.5]` | Yes | No | Fail. The report favors Candidate. |

To reproduce the failure, change only `reported` to `'[2.7, 1.5]'`. The input files stay identical between runs.

## Use your own results

Export one row per intended observation from a trusted run, such as a single-worker evaluation. Keep that reference separate from the new gather. Use the same models, examples, seeds and scoring rule. Deriving both files from the same gather can hide mistakes.

The following steps expect Bash, Python 3.10+ on `PATH` as `python`, and three files in the job workspace. Have your evaluator save its two logged means as a JSON array in `reported.json`, in baseline then candidate order.

```yaml
- name: Read the evaluator's reported losses
  id: metrics
  shell: python
  run: |
    import json, os
    from pathlib import Path
    raw = Path("reported.json").read_text(encoding="utf-8")
    if not isinstance(json.loads(raw), list):
        raise ValueError("Expected a JSON array")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print("means=" + " ".join(raw.splitlines()), file=out)
- name: Check predictions and means
  id: audit
  uses: RahmatullohToirov/evalintegrity@e6b44452700652a1c464cae0b3f8b0083b959883
  with:
    reference: reference.csv
    observed: observed.csv
    lower-is-better: 'true'
    reported: ${{ steps.metrics.outputs.means }}
    atol: '1e-6'
```

- **Files.** `reference` and `observed` must be distinct files inside the workspace. CSV, TSV and JSONL can be mixed. Reference IDs must be unique. Row order is irrelevant.
- **Columns.** The defaults for `id-column`, `first-column` and `second-column` are `id`, `baseline` and `candidate`. Higher scores win by default. Use `lower-is-better: 'true'` for losses.
- **Means.** Omit `reported` or set it to `skip` for a row check alone. An empty value is invalid. Each reference row has equal weight. Use [the reduction check](reductions.md) for group means with different counts.
- **Tolerance.** `atol` defaults to zero and applies to each score and reported mean. A change of winner or tie status always fails.

### Read the result

The job summary shows counts and decisions. The action omits individual IDs and scores from its summary. Workflow inputs can appear in logs, so keep sensitive values out of them.

| Step output | Meaning |
|---|---|
| `status` | `pass` (exit 0), `mismatch` (exit 1) or `invalid` (exit 2) |
| `rows_match` | `true` if each expected ID appears once, scores agree and the winner is unchanged |
| `reported_match` | `true`, `false` or `skipped` |
| `ranking_reversed` | `true` if either comparison changes one strict winner to the other |

Only `status` is set for invalid input. To inspect a failed step in a later step, use `if: failure()` and read `steps.audit.outputs.status`. Keep the default failure behavior to block downstream jobs on a mismatch.

## Replay the five rows

The [standalone script](../examples/verify_trainer.py) uses `Trainer.predict` on a fixed order with a global batch of four. Each target doubles as a unique ID. The script computes squared errors directly from the returned predictions and checks them against five hand-calculated pairs. It runs without EvalIntegrity or downloaded model weights.

Run these commands from the repository root in a fresh Python 3.11 environment. Repeat with `transformers==4.57.6` in a separate environment to compare versions.

```sh
python -m pip install torch==2.8.0 accelerate==1.16.0 transformers==5.27.1
export HF_HUB_OFFLINE=1 ACCELERATE_USE_CPU=true OMP_NUM_THREADS=1
case "$(uname -s)" in
  Darwin) export GLOO_SOCKET_IFNAME=lo0 TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1 ;;
  Linux) export GLOO_SOCKET_IFNAME=lo ;;
esac
python -I examples/verify_trainer.py --output .work/single
python -I -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29775 --nproc-per-node=2 examples/verify_trainer.py --output .work/double
cmp .work/single/observed.csv .work/double/observed.csv
cat .work/single/reported.json .work/double/reported.json .work/double/recomputed.json
```

`cmp` should be silent. Rounded to one decimal place, the two `test_loss` pairs are `[1.8, 2.4]` and `[2.7, 1.5]`. The two-worker per-example means are `[1.8, 2.4]`. Each directory also contains `reference.csv` with the expected squared errors.

The script asserts the behavior of these pinned releases. Review any changed result before updating the expectations. The [full study](../study/trainer.md) covers all 120 input orders with `Trainer.evaluate`. The [CI tests](../.github/workflows/checks.yml) check that the action rejects the reversed loss pair and accepts the recomputed means on both versions.
