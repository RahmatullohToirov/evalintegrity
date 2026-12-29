"""Exercise accelerate's actual two-worker sampler on all 14 subject splits."""

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from evalintegrity import audit, padding_risk

from . import SUBJECTS
from .analysis import panels


def records(rows, tensor):
    for index, a, b in tensor.tolist():
        yield dict(id=rows[index]["id"], baseline=a, candidate=b)


def run(acc, rows, batch):
    expected = padding_risk(rows, global_batch=batch)
    tensor = torch.tensor(
        [(i, r["baseline"], r["candidate"]) for i, r in enumerate(rows)]
    )
    loader = acc.prepare_data_loader(
        DataLoader(tensor, batch_size=batch // 2, shuffle=False)
    )
    raw, corrected = [], []
    for part in loader:
        raw.append(acc.gather(part))
        corrected.append(acc.gather_for_metrics(part))
    raw, corrected = torch.cat(raw), torch.cat(corrected)
    if not torch.equal(corrected, tensor):
        raise ValueError("Corrected rows differ from source")
    if not torch.equal(raw, torch.cat([tensor, tensor[: expected.repeats]])):
        raise ValueError("Raw gather disagrees with cyclic prefix model")
    if tuple(raw[:, 1:].sum(0).tolist()) != expected.padded_totals_in_order:
        raise ValueError("Wrong in-order padded scores")
    report = audit(rows, records(rows, raw))
    clean = audit(rows, records(rows, corrected))
    if (
        report.ok != (expected.repeats == 0)
        or report.repeated_rows != expected.repeats
        or not clean.ok
    ):
        raise ValueError("Unexpected audit outcome")
    return report


def main():
    torch.set_num_threads(1)
    acc = Accelerator(cpu=True)
    if acc.num_processes != 2 or not acc.even_batches or acc.split_batches:
        raise RuntimeError("Use two workers with even batches and no splitting")
    data = panels()
    checks = ties = reversals = 0
    for name in SUBJECTS:
        for batch in (16, 32, 64):
            report = run(acc, data[name], batch)
            checks += 1
            ties += report.observed.winner is None
            reversals += report.reversed
            if report.reference.winner != report.observed.winner:
                acc.print(
                    f"{name} at batch {batch}: {report.reference.winner} -> {report.observed.winner or 'tie'}"
                )
    acc.print(
        f"{checks} raw and corrected gathers verified. Raw ties: {ties}. Raw reversals: {reversals}."
    )
    acc.end_training()


if __name__ == "__main__":
    main()
