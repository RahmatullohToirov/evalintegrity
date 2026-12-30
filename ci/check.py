"""GitHub Actions entry point. Emit only aggregate counts and fixed labels."""

import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

# Use the action's own checkout even when the caller also has evalintegrity.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalintegrity import audit, audit_reduction  # noqa: E402
from evalintegrity.cli import read  # noqa: E402


def workspace_file(name):
    root = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    path = (root / os.environ[name]).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError
    return path


def logged_means():
    value = os.environ["EI_REPORTED"]
    if value == "skip":
        return None
    pair = json.loads(value, parse_float=Decimal, parse_int=Decimal)
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(x, Decimal) and x.is_finite() for x in pair)
    ):
        raise ValueError
    return tuple(pair)


def publish(outputs, details, code):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, value in outputs.items():
            print(f"{key}={value}", file=output)
    title = f"EvalIntegrity {outputs['status']}"
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(f"### {title}\n\n{details}\n", file=summary)
    print(("::error::" if code else "") + title)
    print(details)
    return code


def main():
    # Avoid echoing untrusted paths, IDs or column names in workflow commands.
    stage = "Check input paths and use two distinct files inside the workspace."
    try:
        reference = workspace_file("EI_REFERENCE")
        observed = workspace_file("EI_OBSERVED")
        if reference.samefile(observed):
            raise ValueError
        stage = (
            "Use true or false for lower-is-better and two JSON numbers for reported."
        )
        lower = {"true": True, "false": False}[os.environ["EI_LOWER"].lower()]
        pair = logged_means()
        key = os.environ["EI_KEY"]
        first, second = os.environ["EI_FIRST"], os.environ["EI_SECOND"]
        options = dict(lower_is_better=lower, atol=os.environ["EI_ATOL"])
        stage = "Check file format, ID and score columns, unique reference IDs and tolerance."
        rows = read(reference)
        if pair is not None:
            # The second pass only needs three columns, even for large JSONL logs.
            rows = [{k: row[k] for k in (key, first, second)} for row in rows]
        result = audit(rows, read(observed), key=key, scores=(first, second), **options)
        reduction = None
        if pair is not None:
            # Equal weight for each trusted observation. Keep decimal precision.
            groups = (
                dict(id=r[key], count=1, baseline=r[first], candidate=r[second])
                for r in rows
            )
            stage = "Check the range and precision of the reported means."
            reduction = audit_reduction(groups, reported=pair, **options)
    except (
        KeyError,
        TypeError,
        OSError,
        ValueError,
        RuntimeError,
        InvalidOperation,
        OverflowError,
    ):
        return publish({"status": "invalid"}, stage, 2)

    ok = result.ok and (reduction is None or reduction.ok)
    flipped = result.reversed or (reduction is not None and reduction.reversed)
    outputs = dict(
        status="pass" if ok else "mismatch",
        rows_match=str(result.ok).lower(),
        reported_match="skipped" if reduction is None else str(reduction.ok).lower(),
        ranking_reversed=str(flipped).lower(),
    )
    details = (
        "| Reference rows | Observed rows | Extra copies | Missing IDs | Unexpected IDs | Changed IDs |\n"
        "|---:|---:|---:|---:|---:|---:|\n"
        f"| {result.reference.rows} | {result.observed.rows} | {result.repeated_rows} | "
        f"{len(result.missing_ids)} | {len(result.unexpected_ids)} | {len(result.changed_ids)} |\n\n"
        f"Row agreement: **{outputs['rows_match']}**. "
        f"Reported mean agreement: **{outputs['reported_match']}**. "
        f"Ranking reversed: **{outputs['ranking_reversed']}**"
    )
    return publish(outputs, details, 0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
