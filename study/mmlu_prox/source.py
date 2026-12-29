"""Optional source check. Only --download accesses the network."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from evalintegrity import pair_harness
from evalintegrity.cli import read
from study.reproduce import table

from . import MODELS, ROOT, SUBJECTS

REVISION = "7ed529332cc75dfa3700ee35cbfb802d54f779a3"
HUB = "https://huggingface.co/datasets/gililior/mmlu-prox-eval-predictions"
TIMES = ("2026-03-14T08-20-51.073439", "2026-03-13T04-48-56.360780")
METRIC = "exact_match,custom-extract"


def locate(run, subject=None):
    folder = MODELS[run].replace("/", "__")
    stamp = TIMES[run]
    name = (
        f"samples_mmlu_prox_en_{subject}_{stamp}.jsonl"
        if subject
        else f"results_{stamp}.json"
    )
    return f"mmlu_prox_en/{folder}/{name}"


def check_files(cache, download):
    sums = (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii")
    hashes = {line[66:]: line[:64] for line in sums.splitlines()}
    for i in (0, 1):
        for subject in (None, *SUBJECTS):
            name = locate(i, subject)
            path = cache / name
            if download and not path.exists():
                print(f"Fetching {name}")
                with urlopen(f"{HUB}/resolve/{REVISION}/{name}", timeout=120) as resp:
                    data = resp.read()
                if hashlib.sha256(data).hexdigest() != hashes[name]:
                    raise ValueError(f"Unexpected download for {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"Invalid input digest for {name}")


def checked_samples(path):
    for i, record in enumerate(read(path)):
        if i != record["doc_id"]:
            raise ValueError("Original sample order changed")
        # Re-score the extracted answers independently of the stored metric.
        (answer,) = record["filtered_resps"]
        if (answer == record["target"]) != record["exact_match"]:
            raise ValueError("Logged exact match disagrees with the extracted answer")
        yield record


def verify(cache):
    runs = [json.loads((cache / locate(i)).read_bytes()) for i in (0, 1)]
    for model, run in zip(MODELS, runs):
        if run["model_name"] != model or run["lm_eval_version"] != "0.4.11":
            raise ValueError("Unexpected model or harness version")
        if set(run["n-samples"]) != {"mmlu_prox_en_" + s for s in SUBJECTS}:
            raise ValueError("Subject list changed")
    all_rows = []
    for subject in SUBJECTS:
        task = "mmlu_prox_en_" + subject
        n = runs[0]["n-samples"][task]["original"]
        if any(r["n-samples"][task] != {"original": n, "effective": n} for r in runs):
            raise ValueError(f"Inconsistent split size for {subject}")
        rows = pair_harness(
            checked_samples(cache / locate(0, subject)),
            checked_samples(cache / locate(1, subject)),
            metric="exact_match",
            filter_name="custom-extract",
            expected_rows=n,
        )
        check_totals(task, rows, runs)
        for row in rows:
            row["id"] = f"{subject}/{row['id']}"
        all_rows.extend(rows)
    check_totals("mmlu_prox_en", all_rows, runs)
    print(
        f"Verified {2 * len(all_rows):,} responses, 28 subject scores and 2 overall scores."
    )
    return table(all_rows)


def check_totals(task, rows, runs):
    for col, run in zip(("baseline", "candidate"), runs):
        rate = sum(r[col] for r in rows) / len(rows)
        if abs(run["results"][task][METRIC] - rate) > 1e-12:
            raise ValueError(f"Published rate mismatch for {task} {col}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".work/harness"))
    parser.add_argument("--download", action="store_true", help="fetch missing logs")
    parser.add_argument("--write", action="store_true", help="regenerate paired.csv")
    args = parser.parse_args()
    check_files(args.cache, args.download)
    data = verify(args.cache)
    output = ROOT / "paired.csv"
    if args.write:
        output.write_bytes(data)
    if output.read_bytes() != data:
        raise ValueError("Derived table differs from paired.csv")
    print("paired.csv matches the pinned source logs.")


if __name__ == "__main__":
    main()
