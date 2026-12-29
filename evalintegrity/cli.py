"""Command-line interface. Input values never leave the local process."""

import argparse
import csv
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import __version__, audit, audit_reduction, padding_risk, pair_harness


def object_row(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON field")
    return row


def read(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if path.suffix.lower() == ".jsonl":
                for i, line in enumerate(stream, 1):
                    try:
                        yield json.loads(
                            line, parse_float=Decimal, object_pairs_hook=object_row
                        )
                    except (ValueError, InvalidOperation):
                        raise ValueError(
                            f"{path.name} line {i}: invalid JSON or duplicate field"
                        ) from None
            elif path.suffix.lower() in (".csv", ".tsv"):
                reader = csv.reader(
                    stream,
                    delimiter="\t" if path.suffix.lower() == ".tsv" else ",",
                    strict=True,
                )
                names = next(reader, [])
                if (
                    not names
                    or len(names) != len(set(names))
                    or any(not k.strip() for k in names)
                ):
                    raise ValueError(f"{path.name}: expected distinct nonempty headers")
                for row in reader:
                    if len(row) != len(names):
                        raise ValueError(
                            f"{path.name} line {reader.line_num}: wrong field count"
                        )
                    yield dict(zip(names, row))
            else:
                raise ValueError("use .csv, .tsv or .jsonl files")
    except csv.Error as exc:
        raise ValueError(f"{path.name}: invalid delimited input") from exc


def show_check(report, show_ids):
    print("PASS" if report.ok else "FAIL", " / ".join(report.scores))
    for name, summary in [
        ("Reference", report.reference),
        ("Observed", report.observed),
    ]:
        if summary.rows:
            a, b = summary.means
            print(
                f"{name:10} {summary.rows} rows   means {a:.8g} / {b:.8g}   winner {summary.winner or 'tie'}"
            )
        else:
            print(f"{name:10} no rows")
    if report.reversed:
        print("Ranking reversed.")
    elif report.reference.winner != report.observed.winner and report.observed.rows:
        print("Tie status changed.")
    print(
        f"Repeated rows: {report.repeated_rows}. Missing IDs: {len(report.missing_ids)}. "
        f"Unexpected IDs: {len(report.unexpected_ids)}. Changed IDs: {len(report.changed_ids)}."
    )
    if show_ids:
        for attr in ("repeated_ids", "missing_ids", "unexpected_ids", "changed_ids"):
            if values := getattr(report, attr):
                print(attr, json.dumps(values))


def show_reduction(report):
    print("PASS" if report.ok else "FAIL", " / ".join(report.scores))
    print(
        f"{report.groups} groups ({report.empty_groups} empty), total count {report.total_count}"
    )
    if (
        report.expected_count is not None
        and report.total_count != report.expected_count
    ):
        print(f"Expected total count {report.expected_count}.")
    for label, estimate in (
        ("Pooled", report.pooled),
        ("Equal groups", report.unweighted),
        ("Reported", report.reported),
    ):
        a, b = estimate.means
        print(f"{label:12} {a:.10g} / {b:.10g}   winner {estimate.winner or 'tie'}")
    if report.reversed:
        print("Ranking reversed.")
    elif report.pooled.winner != report.reported.winner:
        print("Tie status changed.")
    if not report.matches_pooled:
        print("Reported scores differ from the pooled result.")
        a, b = report.absolute_errors
        print(f"Absolute errors {a:.6g} / {b:.6g} at tolerance {report.atol:.6g}.")
        if report.matches_unweighted:
            print("Reported scores match the equal-group average.")


def percentage(value):
    if 0 < value < 1e-8:
        return "<0.000001%"
    if 1 - 1e-8 < value < 1:
        return ">99.999999%"
    return f"{value:.6%}"


def show_risk(report):
    print(
        f"{report.tasks} rows + {report.repeats} repeats at global batch {report.global_batch}"
    )
    print(" / ".join(report.scores))
    print("Reference totals:", *report.reference_totals)
    print("Padded totals in file order:", *report.padded_totals_in_order)
    p = report.reversal_probability
    print(
        "Strict reversal under uniform ordering:",
        percentage(p) if p is not None else "undefined (reference tie)",
    )
    print("Tie after padding:", percentage(report.tie_probability))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="evalintegrity",
        description="Check paired scores against a trusted reference.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="try a six-row ranking reversal without files")
    check = sub.add_parser(
        "check", help="audit a gathered result and fail CI on mismatch"
    )
    reduce = sub.add_parser(
        "reduce",
        help="check two reported means against group scores and counts",
        description="Check pooled means. Each input row needs a unique group ID, "
        "a count shared by both scores, and two group means or sums.",
    )
    risk = sub.add_parser(
        "risk", help="count possible reversals for paired binary scores"
    )
    for p in (check, risk, reduce):
        p.add_argument("reference", type=Path)
        p.add_argument(
            "--id", default="id", help="unique observation key (default: id)"
        )
        p.add_argument(
            "--scores",
            nargs=2,
            metavar=("FIRST", "SECOND"),
            default=("baseline", "candidate"),
        )
        p.add_argument(
            "--json", action="store_true", help="print a machine-readable report"
        )
    check.add_argument("observed", type=Path)
    check.add_argument(
        "--show-ids", action="store_true", help="include affected IDs in output"
    )
    for p in (check, reduce):
        p.add_argument(
            "--lower-is-better", action="store_true", help="prefer smaller mean scores"
        )
        p.add_argument(
            "--atol", default="0", help="absolute per-score tolerance (default: 0)"
        )
    reduce.add_argument(
        "--count", default="count", help="group size column (default: count)"
    )
    reduce.add_argument(
        "--sums", action="store_true", help="read group sums instead of means"
    )
    reduce.add_argument(
        "--reported",
        nargs=2,
        required=True,
        metavar=("FIRST", "SECOND"),
        help="reported overall means in the same order as --scores",
    )
    reduce.add_argument(
        "--expected-count", type=int, help="fail if the counts do not sum to this total"
    )
    harness = sub.add_parser(
        "harness", help="pair two lm-eval sample logs and calculate padding risk"
    )
    harness.add_argument("baseline", type=Path, help="baseline samples_*.jsonl")
    harness.add_argument("candidate", type=Path, help="candidate samples_*.jsonl")
    harness.add_argument("--metric", required=True, help="binary per-document metric")
    harness.add_argument("--filter", required=True, help="exact lm-eval filter name")
    harness.add_argument("--expected-rows", type=int, help="known task size per run")
    harness.add_argument("--json", action="store_true", help="print a JSON report")
    for p in (risk, harness):
        p.add_argument(
            "--global-batch",
            type=int,
            required=True,
            help="total number of slots per step",
        )
    args = parser.parse_args(argv)
    if args.command == "demo":
        sample = [
            dict(id=k, baseline=a, candidate=b)
            for k, a, b in zip("abcdef", (0, 0, 1, 1, 1, 1), (1, 1, 0, 0, 0, 1))
        ]
        print("Synthetic example: the first two rows are counted twice.")
        show_check(audit(sample, sample + sample[:2]), True)
        print("After removing the two known padding slots:")
        show_check(audit(sample, sample), False)
        return 0
    try:
        if args.command == "reduce":
            report = audit_reduction(
                read(args.reference),
                key=args.id,
                scores=tuple(args.scores),
                count=args.count,
                sums=args.sums,
                reported=tuple(args.reported),
                expected_count=args.expected_count,
                lower_is_better=args.lower_is_better,
                atol=args.atol,
            )
            if args.json:
                print(json.dumps(report.as_dict(), allow_nan=False))
            else:
                show_reduction(report)
            return 0 if report.ok else 1
        if args.command == "check":
            report = audit(
                read(args.reference),
                read(args.observed),
                key=args.id,
                scores=tuple(args.scores),
                lower_is_better=args.lower_is_better,
                atol=args.atol,
            )
            if args.json:
                print(
                    json.dumps(report.as_dict(show_ids=args.show_ids), allow_nan=False)
                )
            else:
                show_check(report, args.show_ids)
            return 0 if report.ok else 1
        if args.command == "harness":
            if any(
                p.suffix.lower() != ".jsonl" for p in (args.baseline, args.candidate)
            ):
                raise ValueError("expected two lm-eval .jsonl files")
            rows = pair_harness(
                read(args.baseline),
                read(args.candidate),
                metric=args.metric,
                filter_name=args.filter,
                expected_rows=args.expected_rows,
            )
            report = padding_risk(rows, global_batch=args.global_batch)
        else:
            report = padding_risk(
                read(args.reference),
                key=args.id,
                scores=tuple(args.scores),
                global_batch=args.global_batch,
            )
        if args.json:
            print(json.dumps(report.as_dict(), allow_nan=False))
        else:
            show_risk(report)
        return 0
    except (ValueError, OSError) as exc:
        print(f"evalintegrity: {exc}", file=sys.stderr)
        return 2
