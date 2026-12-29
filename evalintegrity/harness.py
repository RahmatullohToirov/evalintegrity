"""Pair binary scores from two lm-evaluation-harness sample streams."""

import re
from collections.abc import Iterable, Mapping

from .audit import Row, number

_HASHES = ("doc_hash", "target_hash", "prompt_hash")


def _index(samples, side, metric, filter_name):
    # Retain only identity fields and the score, never the prompts or responses.
    selected = {}
    ids = set()
    for index, row in enumerate(samples, 1):
        where = f"{side} row {index}"
        if not isinstance(row, Mapping):
            raise ValueError(f"{where}: expected a sample object")
        raw = row.get("doc_id")
        if type(raw) not in (int, str) or not str(raw).strip():
            raise ValueError(f"{where}: invalid doc_id")
        label = str(raw)
        ids.add(label)
        if not isinstance(row.get("filter"), str) or not row["filter"].strip():
            raise ValueError(f"{where}: missing filter")
        if row["filter"] != filter_name:
            continue
        if label in selected:
            raise ValueError(f"{where}: duplicate doc_id for selected filter")
        hashes = tuple(row.get(key) for key in _HASHES)
        for key, value in zip(_HASHES, hashes):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError(f"{where}: missing or invalid {key}")
        metrics = row.get("metrics")
        if not isinstance(metrics, list) or metric not in metrics or metric not in row:
            raise ValueError(f"{where}: requested metric is missing")
        try:
            score = number(row[metric])
        except ValueError:
            raise ValueError(f"{where}: invalid metric value") from None
        if score not in (0, 1):
            raise ValueError(f"{where}: expected a binary metric")
        selected[label] = hashes, int(score)
    if not selected:
        raise ValueError(f"{side}: no samples for selected filter")
    if len(selected) != len(ids):
        raise ValueError(f"{side}: selected filter is missing for some documents")
    return selected


def pair_harness(
    baseline: Iterable[Row],
    candidate: Iterable[Row],
    *,
    metric: str,
    filter_name: str,
    expected_rows: int | None = None,
) -> list[dict[str, str | int]]:
    """Join two runs of one task by doc_id, in baseline order.

    Require matching document, target and prompt hashes. Pass the known split
    size to also catch shared truncation. The returned rows work with both
    audit() and padding_risk(). No text from the evaluated samples is returned.
    """
    if not all(isinstance(s, str) and s.strip() for s in (metric, filter_name)):
        raise ValueError("choose a metric and filter name")
    if expected_rows is not None and (
        type(expected_rows) is not int or expected_rows < 1
    ):
        raise ValueError("expected_rows must be a positive integer")
    left = _index(baseline, "baseline", metric, filter_name)
    right = _index(candidate, "candidate", metric, filter_name)
    if left.keys() != right.keys():
        raise ValueError(
            f"doc_id sets differ: {len(left.keys() - right.keys())} baseline-only, "
            f"{len(right.keys() - left.keys())} candidate-only"
        )
    if expected_rows is not None and len(left) != expected_rows:
        raise ValueError(f"expected {expected_rows} documents, found {len(left)}")
    pairs = []
    for label, (identity, a) in left.items():
        other, b = right[label]
        for key, x, y in zip(_HASHES, identity, other):
            if x != y:
                raise ValueError(f"{key} mismatch for a shared doc_id")
        pairs.append({"id": label, "baseline": a, "candidate": b})
    return pairs
