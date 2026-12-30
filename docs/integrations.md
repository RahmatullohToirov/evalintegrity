# Using EvalIntegrity with evaluation libraries

## Hugging Face Trainer

[Run the token loss example](trainer.md) to compare a model's reported loss with a metric that preserves the number of valid targets. Two fixed classifiers switch places when the batch size changes. A separate check uses tiny DistilBERT models with a fixed mask, including one sequence with no scored targets.

## Agent reliability exports

[Gatecheck's export audit](https://github.com/RahmatullohToirov/gatecheck-agent-reliability/blob/307ddd67d0cde950712edf611e42fe7da571941b/checks/audit_reliability.py) runs the published EvalIntegrity wheel in a separate CI job. It reads 7,296 recorded rewards from two JSONL files, pairs policies by task and attempt, and checks two tabular exports. It also enumerates trial subsets to verify all 128 reported success estimates. [Run the audit](https://github.com/RahmatullohToirov/gatecheck-agent-reliability/blob/307ddd67d0cde950712edf611e42fe7da571941b/RELIABILITY.md#audit-the-exported-rewards-and-curves) or inspect the [six negative controls](https://github.com/RahmatullohToirov/gatecheck-agent-reliability/blob/307ddd67d0cde950712edf611e42fe7da571941b/checks/test_exports.py). I maintain both projects. The checks use a separate implementation on the same recorded outcomes.

## Batch losses and grouped scores

Use [the reduction guide](reductions.md) to compare reported losses to full-batch PyTorch cross-entropy, or check a pooled accuracy from per-subject counts. This tests the averaging step separately from the identity of each example.

## EleutherAI lm-evaluation-harness

Use [`--log_samples` with `--output_path`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md) to retain per-document scores. Choose two `samples_*.jsonl` files for the same task, prompt and dataset version. Use a binary metric such as `acc` or `exact_match` and the filter name in the file. This example assumes 717 documents and the `custom-extract` filter.

```sh
python -m evalintegrity harness baseline.jsonl candidate.jsonl \
  --metric exact_match --filter custom-extract --expected-rows 717 \
  --global-batch 64 --json
```

[Try the command with public samples](../study/mmlu_prox/README.md#verify-against-the-source-logs). The adapter runs entirely locally. Its CLI reports totals and risks without printing IDs, prompts or model outputs.

- The join is by `doc_id` within one task. Keep subjects in separate files. Their local IDs may start at zero again.
- Each document must appear exactly once for the requested filter on each side. Other filters are ignored for scoring. A document present only under another filter fails validation.
- Each selected record needs a `metrics` list, the named binary score and three matching 64-character lowercase hex fields (`doc_hash`, `target_hash`, `prompt_hash`). Legitimate prompt changes, including some chat templates, will fail this strict check. The adapter compares the recorded hashes and trusts the exporter.
- The reference order is the baseline file order, which may differ from the original sampler order. The risk describes hypothetical cyclic prefix padding. It does not establish that the harness used that sampler.
- Pass `--expected-rows` from a trusted split size. Without it, identical truncation in both files can pass. Even a matching count cannot prove the intended documents were used if both runs share the same substitutions.
- Exit 0 means the two files could be paired and scored. A nonzero reversal probability is a sensitivity result. Invalid input exits 2. Use `check` with a trusted reference and an actual gather for a CI gate.

Use `pair_harness` with iterators of parsed sample records when you already have the results in memory.

```python
import json
from evalintegrity import pair_harness, padding_risk

with open("baseline.jsonl", encoding="utf-8") as first, open(
    "candidate.jsonl", encoding="utf-8"
) as second:
    pairs = pair_harness(
        map(json.loads, first), map(json.loads, second),
        metric="exact_match", filter_name="custom-extract", expected_rows=717,
    )
risk = padding_risk(pairs, global_batch=64)
print(risk.reference_totals, risk.padded_totals_in_order)
```

## scikit-learn

[The example](../examples/sklearn_cv.py) checks out-of-fold accuracy on Iris, Wine and Digits. It fits two decision trees using the same five stratified folds. [`cross_val_predict`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html) returns predictions in input order. A second pass with [`cross_validate`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html) collects estimators and held-out indices in fold order. Stable IDs let `audit` compare the two streams without sorting.

```sh
# In a Python 3.11 virtual environment, from the repository root
python -m pip install -r examples/requirements.txt
python -m examples.sklearn_cv
```

The clean comparison must pass for each dataset. The example then replaces one observation with a duplicate having the same pair of correctness bits. The row count and both accuracies stay exactly the same. EvalIntegrity must identify the missing and repeated IDs or the script fails. The injected error tests the collection step. The models' relative performance is incidental.

## PyTorch and Hugging Face Accelerate

Keep IDs alongside scores until the last gather. Compare the resulting observations with an unpadded reference before reducing to a scalar. See the [two-worker example](../study/mmlu_prox/replay.py) for the difference between `gather` and `gather_for_metrics` when the last batch has extra positions. The [Accelerate documentation](https://huggingface.co/docs/accelerate/en/package_reference/accelerator#accelerate.Accelerator.gather_for_metrics) describes the intended use of each operation.

### Evaluating a subset

Accelerate 1.16.0 can trim the last batch using the size of the full dataset when a sampler selects fewer examples. The [upstream fix](https://github.com/huggingface/accelerate/pull/4683) passed [all 70 replay cases](../study/mmlu_prox/README.md#before-and-after-the-upstream-fix). For environments still on 1.16.0, the following approach also passed every case.

If each selected example should count once, give every worker the same ordered list of indices. Keep the original IDs in the dataset. With the selection represented by a PyTorch `Subset`, the loader can see the intended evaluation length.

```python
import torch
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler


def evaluation_loader(accelerator, dataset, indices, batch_size):
    generator = torch.Generator().manual_seed(0)
    order = list(SubsetRandomSampler(indices, generator=generator))
    loader = DataLoader(Subset(dataset, order), batch_size=batch_size, shuffle=False)
    return accelerator.prepare_data_loader(loader)
```

Here `batch_size` is per worker with `split_batches=False`. Use unique indices in the same starting order on every worker. The helper materializes one fixed order for a single evaluation. For a new shuffle each epoch, build a new order with a shared epoch seed. Gather IDs alongside both models' scores and [check them against a trusted reference](action.md#use-your-own-results) before reporting the means.

See the [70-case replay](../study/mmlu_prox/README.md#when-the-sampler-selects-a-subset) for the comparison with passing `SubsetRandomSampler` directly to `DataLoader` in Accelerate 1.16.0.
