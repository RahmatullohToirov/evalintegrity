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

## Attribution

The derived scores, table and chart use [MMLU-ProX Multilingual Model Predictions by gililior](https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions/tree/7ed529332cc75dfa3700ee35cbfb802d54f779a3), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit also goes to the [MMLU-ProX benchmark authors](https://huggingface.co/datasets/li-lab/MMLU-ProX). I selected two English runs, removed all prompts and answers, paired the binary scores and calculated padding effects. The derived data and figure retain CC BY 4.0. The repository's MIT license covers the code.
