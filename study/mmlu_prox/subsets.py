"""Compare two ways to select the same questions with Accelerate on two CPUs."""

import argparse

import accelerate
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from evalintegrity import audit
from study.reproduce import table

from . import ROOT, SUBJECTS
from .analysis import BATCHES, panels
from .replay import records


def gather(acc, loader):
    prepared = acc.prepare_data_loader(loader)
    return torch.cat([acc.gather_for_metrics(part) for part in prepared])


def compare(acc, parent, rows, indices, batch, require_clean):
    # Reset both generators for every case so only the selection method changes.
    sampler = SubsetRandomSampler(indices, generator=torch.Generator().manual_seed(0))
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(0))
    selected = [indices[i] for i in order.tolist()]
    local = batch // acc.num_processes
    sampled = gather(acc, DataLoader(parent, batch_size=local, sampler=sampler))
    control = gather(acc, DataLoader(Subset(parent, selected), batch_size=local))
    reference = [rows[i] for i in indices]
    if not torch.equal(control, parent[selected]) or not audit(
        reference, records(rows, control)
    ).ok:
        raise ValueError("Subset control failed to recover the intended examples")

    report = audit(reference, records(rows, sampled))
    if not require_clean:
        # In Accelerate 1.16.0 the last batch is trimmed using the parent length.
        padding = -len(selected) % batch
        padded = selected + selected[:padding]
        keep = len(padded) - (-len(parent) % batch)
        if not torch.equal(sampled, parent[padded[:keep]]):
            raise ValueError("Gather differs from the pinned trimming rule")

    olmo, llama = control[:, 1:].sum(0).tolist()
    observed_olmo, observed_llama = sampled[:, 1:].sum(0).tolist()
    return dict(
        global_batch=batch,
        selected=len(indices),
        gathered=len(sampled),
        repeats=report.repeated_rows,
        missing=len(report.missing_ids),
        olmo=olmo,
        llama=llama,
        gathered_olmo=observed_olmo,
        gathered_llama=observed_llama,
        reversed=int(report.reversed),
        match=int(report.ok),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true", help="Rebuild the pinned table")
    modes.add_argument(
        "--require-clean",
        action="store_true",
        help="Test a candidate Accelerate version. Fail if any selected rows differ.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    acc = Accelerator(cpu=True)
    if acc.num_processes != 2 or not acc.even_batches or acc.split_batches:
        raise RuntimeError("Use two CPU workers with even batches and no splitting")
    acc.print(f"PyTorch {torch.__version__}, Accelerate {accelerate.__version__}")
    rows = panels()["pooled"]
    parent = torch.tensor(
        [(i, r["baseline"], r["candidate"]) for i, r in enumerate(rows)]
    )
    results = []
    for subject in SUBJECTS:
        indices = [i for i, row in enumerate(rows) if row["id"].startswith(subject + "/")]
        for batch in BATCHES:
            entry = compare(acc, parent, rows, indices, batch, args.require_clean)
            results.append(dict(subject=subject, **entry))
    failures = [r for r in results if not r["match"]]
    reversals = sum(r["reversed"] for r in results)
    acc.print(
        f"Subset controls passed: {len(results)}. SubsetRandomSampler matches: "
        f"{len(results) - len(failures)}/{len(results)}. Strict reversals: {reversals}."
    )
    main_process = acc.is_main_process
    acc.end_training()
    if args.require_clean:
        if failures:
            case = failures[0]
            raise SystemExit(
                f"First mismatch in {case['subject']} at global batch "
                f"{case['global_batch']}: selected {case['selected']}, "
                f"gathered {case['gathered']}, repeated {case['repeats']}, "
                f"missing {case['missing']}"
            )
    elif main_process:
        path = ROOT / "subsets.csv"
        if args.write:
            path.write_bytes(table(results))
        elif path.read_bytes() != table(results):
            raise ValueError("Unexpected subset replay results")


if __name__ == "__main__":
    main()
