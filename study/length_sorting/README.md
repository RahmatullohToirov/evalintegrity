# Does sorting by length change the winning temperature?

Sorting 5,000 BANKING77 requests by length reversed **four pairs** of GPT-2 temperature settings when the requests started in file order. Starting from 1,000 random shuffles, sorting reversed **two or three pairs** every time. The same setting won every comparison, including the one in file order.

The best logit multiplier was **β = 1.050** (temperature 1/β ≈ 0.9524). The reversals all occurred between other settings. Counting reversals alone would miss that distinction.

## Reproduce the comparison

Run this from the repository root with Python 3.10+ and the standard library.

~~~sh
python -S -m study.length_sorting
~~~

The [replay](./__init__.py) checks both input files, regenerates each shuffle and compares the winners and reversed pairs with [all 1,000 recorded draws](draws.csv). It also checks all 210 pairwise comparisons in both layouts against a second scoring pass. That gives 420,000 sign checks across the shuffles. No network connection, model download or GPU is needed.

| Pairs reversed by sorting | Shuffles | Winner changes |
|---|---:|---:|
| 2 | 972 | 0 |
| 3 | 28 | 0 |
| 4 | 0 | 0 |

The file-order comparison is separate from the 1,000 shuffles. Only four pairs reversed in any comparison.

| Multipliers β | Reversed from file order? | Reversals across 1,000 shuffles |
|---|:---:|---:|
| 0.850 and 1.275 | Yes | 1,000 |
| 0.875 and 1.250 | Yes | 28 |
| 0.925 and 1.175 | Yes | 1,000 |
| 0.950 and 1.150 | Yes | 0 |

## Why the order matters

Each batch has a mean loss per valid prediction target. Repeating that mean once per request gives a batch with 16 short requests the same total weight as a batch with 16 long requests. Sorting changes which requests share that weight.

For a batch of `b` requests with `t` valid targets, each request's **summed** loss gets weight `b / (5000 × t)`. The final batch has eight requests. Pooling over all 64,215 targets instead gives each summed loss the same weight, `1 / 64215`, independent of order. The pooled loss also selects β = 1.050.

1. Start with the 5,000 rows in file order. For each draw, shuffle a fresh copy using one continuous CPython `random.Random(31122026)` stream.
2. Compare that shuffle with its own stable ascending sort by valid target count. Equal-length requests keep their order within that draw.
3. In each layout, form consecutive batches of 16 and minimize loss across 21 logit multipliers from 0.800 to 1.300 in steps of 0.025.
4. Count a pair only when its strict order reverses. A tie for best would favor the smaller multiplier. No pair tied in these comparisons.

[Tests](../../tests/test_length_sorting.py) compare the weights with literal repetition of batch means across all 120 orders of a five-row example, including partial batches. They also check ties, invalid orders, the pooled reference and the full replay.

## Inputs and scope

- [scores.csv](scores.csv) contains valid target counts and per-request negative log likelihood sums in nats, one column per β. The first pass used a PyTorch implementation of [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) and a float64 log-sum-exp calculation.
- [recheck.csv](recheck.csv) contains the same measurements from a separate pass using Transformers `GPT2LMHeadModel` and direct float64 cross-entropy. Both passes use the same checkpoint and requests. Each token after the first is predicted from its preceding context.
- The source is the English training split of [BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6), PolyAI, [Casanueva et al. (2020)](https://arxiv.org/abs/2003.04807), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sort the 10,003 zero-based row indices by the SHA-256 digest of the ASCII string `temperature-1/` followed by the unpadded decimal index. Take the first 5,000 and restore ascending index order. The files contain derived counts and losses only.

This exploratory replay isolates aggregation by holding predictions fixed. It measures sensitivity to starting order for this model, selection set, grid and batch size. The two scoring passes check the same draws. The observed frequencies cannot estimate how often sorting changes the winner on other tasks or grids.

## Related work

[Transformers issue #39241](https://github.com/huggingface/transformers/issues/39241) discusses batch-dependent evaluation loss. [PR #52510](https://github.com/huggingface/transformers/pull/52510) examines length sorting and proposes weighting by valid prediction targets. [PR #52517](https://github.com/huggingface/transformers/pull/52517) addresses a separate question about which shifted GPT-2 targets enter the denominator. This replay uses valid target counts throughout and asks which pairwise changes affect the final choice.
