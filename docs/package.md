# EvalIntegrity

Check whether every intended observation contributed exactly once to a comparison of two models. EvalIntegrity runs offline on Python 3.10 or newer and has no third-party runtime dependencies.

```sh
python -m pip install evalintegrity-audit
python -m evalintegrity demo
```

The distribution name is `evalintegrity-audit`. Use `evalintegrity` for the command and Python import.

The demo deliberately counts two tasks twice and then removes the extra slots. The first audit fails, the second passes, and the winner changes.

## Check a gathered evaluation

Use one ID per observation. Include a trial identifier if different runs of a task should count separately. Both files need an `id` column and two scores named `baseline` and `candidate` by default.

```sh
evalintegrity check reference.csv gathered.csv --json
```

The CLI reads CSV, TSV and JSON Lines. A missing, repeated, unexpected or changed row causes exit code 1, even if the averages stay the same. Invalid input returns 2. The CLI hides IDs unless you pass `--show-ids`.

```python
from evalintegrity import audit

reference = [
    {"id": "a", "baseline": 1, "candidate": 0},
    {"id": "b", "baseline": 0, "candidate": 1},
    {"id": "c", "baseline": 1, "candidate": 0},
]
report = audit(reference, reference + [reference[1]])
assert not report.ok
assert report.repeated_ids == ("b",)
assert report.observed.winner is None  # the repeated case creates a tie
```

## Check a logged loss

One batch has a single scored token. Another has nine. Giving each batch one vote can change the winner. The `reduce` command and `audit_reduction` API check a pooled mean against the scores you logged.

```python
from evalintegrity import audit_reduction

groups = [
    {"id": "short", "count": 1, "baseline": 0, "candidate": 3},
    {"id": "long", "count": 9, "baseline": 2, "candidate": 1},
]
result = audit_reduction(groups, reported=(1, 2), lower_is_better=True)
assert result.pooled.means == (1.8, 1.2)
assert result.reversed and result.matches_unweighted
```

Both scores must share the same count of valid items in each group. Use `--sums` for additive totals and `--atol` for rounded logs. [See the CLI, a PyTorch example and limitations](https://github.com/RahmatullohToirov/evalintegrity/blob/main/docs/reductions.md).

## Measure sensitivity to padding

For paired binary scores, `risk` counts how often a uniformly shuffled prefix would reverse the winner if repeated entries were included in the final batch. `harness` also accepts two lm-evaluation-harness logs for the same task and checks their document, prompt and target hashes.

```sh
evalintegrity risk reference.csv --global-batch 64
evalintegrity harness first.jsonl second.jsonl --metric acc --filter none --global-batch 64
```

These calculations assume equally weighted observations and cyclic prefix padding. A positive probability describes a hypothetical sampler. To verify a specific run, compare the actual gathered rows to a trusted reference.

[CLI and Python guide](https://github.com/RahmatullohToirov/evalintegrity#check-your-results) · [Integration examples](https://github.com/RahmatullohToirov/evalintegrity/blob/main/docs/integrations.md) · [MMLU-ProX replay](https://github.com/RahmatullohToirov/evalintegrity/tree/main/study/mmlu_prox) · [Agent evaluation](https://github.com/RahmatullohToirov/evalintegrity/tree/main/study)

The Python package is MIT licensed. The source archive includes the studies and their separate [data attribution](https://github.com/RahmatullohToirov/evalintegrity/tree/main/study/mmlu_prox#attribution).
