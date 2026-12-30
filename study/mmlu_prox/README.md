# When a one-question lead becomes a tie

Olmo 3 7B Instruct answered **453 of 717** Biology questions correctly. Llama 3.1 8B Instruct answered **452**. In a two-worker replay, I deliberately counted every slot in the final padded batch. The result became **486 to 486**. Counting each document once restored the original lead.

This test reuses [published predictions](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions/tree/7ed529332cc75dfa3700ee35cbfb802d54f779a3) for **all 14 English subjects** of [MMLU-ProX](https://huggingface.co/datasets/li-lab/MMLU-ProX). I checked the stored scores before introducing padding. Both runs agree with the published aggregates. I did not query either model.

| English panel | Questions | Olmo correct | Llama correct | Raw gather at global batch 64 |
|---|---:|---:|---:|---|
| Biology | 717 | 453 | 452 | Tie, 486 each |
| Computer science | 410 | 206 | 195 | Olmo leads, 224 to 211 |
| All subjects pooled | 11,759 | 4,338 | 5,035 | Llama leads, 5,046 to 4,350 |

The pooled row is a separate calculation in which all items form one sequence. The 697-question margin exceeds the number of possible extra rows at every tested batch size. The subject-level finding leaves the overall winner unchanged.

## Reproduce offline

From the repository root, use Python 3.10 or newer.

```sh
python -S -m study.mmlu_prox
python -S -m unittest tests.test_mmlu_prox -v
python -S -m evalintegrity risk study/mmlu_prox/paired.csv --global-batch 64
```

The first command verifies [75 settings](sensitivity.csv) and the figure below against the frozen [score pairs](paired.csv). The last command checks the pooled comparison. Each ID combines the subject with its local `doc_id`. The baseline column is Olmo and the candidate column is Llama. The order within each subject matches the source file.

## Does each subject get one vote?

All 11,759 questions are present exactly once in the source table. I grouped them into the [14 subject totals](subjects.csv) and compared two ways of computing accuracy.

- **Equal questions** gives each item one vote. Sum the correct answers and divide by the total question count.
- **Equal subjects** gives each subject one vote. Average the per-subject accuracies.

Llama led on all 14 subjects combined under either rule. Pooled accuracies were 36.89% for Olmo and 42.82% for Llama. The equal-subject averages were 37.12% and 44.15%. These are different evaluation goals. The original runs report the pooled accuracies.

I checked all 91 unordered pairs of subjects with the same predictions. These are the four pairs that changed winners. The scores in each column are **Olmo / Llama**.

| Subjects | Questions | Equal questions | Equal subjects |
|---|---:|---:|---:|
| Business + Math | 2,140 | **44.02%** / 43.46% | 42.56% / **44.15%** |
| Health + Math | 2,038 | **45.24%** / 44.06% | 43.85% / **45.29%** |
| Math + Philosophy | 1,850 | **44.38%** / 41.84% | 41.19% / **42.11%** |
| Math + Psychology | 2,149 | **49.56%** / 48.12% | 50.06% / **50.40%** |

For example, Olmo led by 89 correct answers in Math and trailed by 77 in Business. Its pooled lead was 12 questions. Dividing each margin by the corresponding subject size gives +6.59 and −9.76 percentage points. Their average favors Llama by 1.59 points.

The pairs overlap and all four include Math. The fraction 4/91 describes this grid only. This analysis uses no padding or resampling. The [generator](reductions.py) derives [all 92 rows](reductions.csv), including the full panel. An [independent test](../../tests/test_mmlu_prox.py) checks each pair's winners using integer cross-products on the individual predictions.

```sh
# Check the pooled scores logged to 12 decimal places.
python -m evalintegrity reduce study/mmlu_prox/subjects.csv --sums --count questions --id subject --scores olmo llama --expected-count 11759 --reported 0.368908920827 0.428182668594 --atol 1e-12

# The equal-subject scores fail a pooled check even though the winner agrees.
python -m evalintegrity reduce study/mmlu_prox/subjects.csv --sums --count questions --id subject --scores olmo llama --reported 0.371154297677 0.441498729651 --atol 1e-12
```

## Where the tie comes from

Eleven batches of 64 cover 704 questions. The last batch has 13 new items and 51 extra positions. Of the first 51 questions, both models solved 27, Olmo alone solved six and Llama alone solved seven. Adding the prefix a second time gives Olmo 33 extra successes and Llama 34.

![Probability of a lead for Olmo, a tie or a lead for Llama for 3, 19 and 51 repeated questions](biology.svg)

The chart asks a different question. Suppose the questions were uniformly shuffled and the evaluator still counted the repeated rows. Of all 717 questions, 89 favor Olmo, 88 favor Llama and 540 contribute no difference. Every subset of 51 is equally likely to repeat. A tie requires one more Llama-only success than Olmo-only successes in the subset. A strict reversal requires at least two more.

The exact probabilities are **11.11% for a tie** and **32.24% for a reversal** with 51 repeats. A [second count](../../tests/test_mmlu_prox.py) tracks ordered draws without replacement and checks both probabilities against the subset calculation using integer arithmetic. Global batch sizes 8 and 16 each add three rows, 32 adds 19, and 64 and 128 each add 51.

Biology was selected for explanation after inspecting the subject results. The percentages describe this panel under the stated ordering assumption. They do not estimate a failure rate for deployed evaluators.

## Verify against the source logs

The optional first command downloads about 170 MiB into `.work/harness`. Subsequent checks work from the cache. The code reads JSON data only. It needs no model weights, API key or third-party Python packages.

```sh
python -S -m study.mmlu_prox.source --download
python -S -m study.mmlu_prox.source
```

The [source checker](source.py) verifies [30 file digests](SHA256SUMS.txt). It independently compares each of 23,518 extracted answers to the recorded target, then checks the logged `exact_match` bit. It matches runs by document ID, verifies document, prompt and target hashes, and reproduces 28 subject scores and both pooled scores within 1e-12. This procedure trusts the logged answer extraction and gold labels.

The files come from lm-evaluation-harness 0.4.11. To run the adapter on Biology after downloading the logs, use a shell with glob expansion.

```sh
base=.work/harness/mmlu_prox_en
python -m evalintegrity harness \
  "$base"/allenai__Olmo-3-7B-Instruct/samples_mmlu_prox_en_biology_*.jsonl \
  "$base"/meta-llama__Llama-3.1-8B-Instruct/samples_mmlu_prox_en_biology_*.jsonl \
  --metric exact_match --filter custom-extract --expected-rows 717 --global-batch 64
```

## Two CPU workers

Use the [PyTorch and Accelerate setup](../README.md#reproduce) with Python 3.11, then run this command from the repository root.

```sh
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29765 --nproc-per-node=2 --module study.mmlu_prox.replay
```

The [replay](replay.py) uses the source order, with no shuffle, for 14 subjects and global batch sizes 16, 32 and 64. I checked both raw `gather` and `gather_for_metrics` in all 42 cases. Counting padding produced the one tie above and zero strict reversals. The corrected gather recovered the exact original rows every time. This is a controlled change to aggregation on saved scores. It does not show a defect in either library or in the published results.

## When the sampler selects a subset

What happens when the loader sees the entire 11,759-question dataset but a sampler selects only Biology? With Accelerate 1.16.0, two CPU workers and a global batch of 64, `gather_for_metrics` returned **751 rows for 717 questions**. The 34 extra votes changed which model won.

| Selection method at global batch 64 | Rows | Olmo correct | Llama correct | Leader |
|---|---:|---:|---:|---|
| One vote per selected ID | 717 | 453 | 452 | Olmo |
| `SubsetRandomSampler` on the full dataset | 751 | 477 | 479 | Llama |
| `Subset` in the same shuffled order | 717 | 453 | 452 | Olmo |

This replay tests [Accelerate #4588](https://github.com/huggingface/accelerate/issues/4588) on frozen predictions. Both paths call `gather_for_metrics`. The first uses a sampler to select the IDs. The second gives the loader a dataset whose length equals the number selected. I reset the CPU generator to seed 0 for each subject and batch size. The control must return the exact chosen order and scores.

In the sampler path, the [final batch calculation in 1.16.0](https://github.com/huggingface/accelerate/blob/v1.16.0/src/accelerate/data_loader.py#L393-L400) uses the parent length. The first 11 batches contribute 704 real questions. The last batch keeps 47 rows (11,759 modulo 64) although only 13 are new (717 modulo 64). The extra 34 rows contain 24 Olmo successes and 27 Llama successes. Trimming can also drop valid rows. In Business at batch 32, it retains 15 of the last 21 questions.

Across [all 70 settings](subsets.csv), the sampler path returned repeats in 50, missed IDs in 13 and matched in 7. The control matched in all 70. Biology tied at batches 8, 16 and 32. It switched leaders at 64 and 128, which repeated the same 34 rows. These settings share one ordering per subject. The counts describe this replay only. The published benchmark results remain unchanged.

### Before and after the upstream fix

Hugging Face merged [Accelerate PR #4683](https://github.com/huggingface/accelerate/pull/4683) on December 28, 2026. The change uses the element sampler's length when available in this configuration. I ran the same 70 comparisons on each side of that change with PyTorch 2.8.0 and two CPU workers. A match requires every selected ID exactly once and both scores unchanged.

| Accelerate revision | Sampler matches | Strict reversals | `Subset` control matches |
|---|---:|---:|---:|
| [1.16.0 release](https://github.com/huggingface/accelerate/releases/tag/v1.16.0) | 7/70 | 2 | 70/70 |
| [Parent of the fix](https://github.com/huggingface/accelerate/commit/e1610e24b7f892f6976c6b53796adb9acdefd26b) | 7/70 | 2 | 70/70 |
| [Merged fix](https://github.com/huggingface/accelerate/commit/59f2c553f4a77fad463524627c1692577e1798bd) | 70/70 | 0 | 70/70 |
| [December 30 snapshot of main](https://github.com/huggingface/accelerate/commit/5134e14970eec00742ec4b3bf11327aa97eaa699) | 70/70 | 0 | 70/70 |

The [CI workflow](../../.github/workflows/checks.yml) checks the release, the parent and the merged fix. The last row is a separate local verification. All three source revisions identify themselves as `1.17.0.dev0`, so the commit IDs distinguish them. The upstream change fixes the sampler case here. It does not change what happens when a caller explicitly counts raw padding in the [earlier experiment](#two-cpu-workers).

### Check another version

Use the same two-worker setup as above. The first command verifies the full [recorded table](subsets.csv) with Accelerate 1.16.0 or the parent commit. The second checks for correct results and intentionally fails on 1.16.0. Use it with the merged commit or another version.

```sh
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29777 --nproc-per-node=2 --module study.mmlu_prox.subsets
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29777 --nproc-per-node=2 --module study.mmlu_prox.subsets --require-clean
```

To test a specific source revision without changing the installed package, set `PYTHONPATH` to the `src` directory of an Accelerate checkout for that command. For example, with the merged fix checked out at `../accelerate`, run

```sh
test "$(git -C ../accelerate rev-parse HEAD)" = "59f2c553f4a77fad463524627c1692577e1798bd" &&
PYTHONPATH="$PWD/../accelerate/src" python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29777 --nproc-per-node=2 --module study.mmlu_prox.subsets --require-clean
```

The [script](subsets.py) uses map-style data, selection without replacement, even batches, no batch splitting and `drop_last=False`. It checks actual gathered IDs and both score columns. The [standard library test](../../tests/test_mmlu_prox.py) independently reconstructs the row counts from the expected last batch sizes. For your own data, see the [selection example](../../docs/integrations.md#evaluating-a-subset).

## Attribution

The derived scores, table and chart use [MMLU-ProX Multilingual Model Predictions by gililior](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions/tree/7ed529332cc75dfa3700ee35cbfb802d54f779a3), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit also goes to the [MMLU-ProX benchmark authors](https://huggingface.co/datasets/li-lab/MMLU-ProX). I selected two English runs, removed all prompts and answers, paired the binary scores and calculated padding and aggregation effects. The derived data and figure retain CC BY 4.0. The repository's MIT license covers the code.
