"""Check raw gather versus gather_for_metrics on two CPU workers, offline."""

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from evalintegrity import audit

from .reproduce import EXAMPLE, examples, load, selected_order, totals


def main():
    torch.set_num_threads(1)
    acc = Accelerator(cpu=True)
    if acc.num_processes != 2 or not acc.even_batches or acc.split_batches:
        raise RuntimeError("Run with two CPU processes, even batches and no splitting")
    panel = load()
    seed, _, _ = examples(panel[EXAMPLE], 14)
    checks = 0
    reversals = 0
    for setting, scores in panel.items():
        for order_seed in (None, seed):
            for batch in (1, 2, 4, 8):
                order = selected_order(scores, order_seed)
                rows = torch.tensor([(i, *scores[t]) for i, t in enumerate(order)])
                loader = acc.prepare_data_loader(
                    DataLoader(rows, batch_size=batch, shuffle=False)
                )
                naive, valid = [], []
                for chunk in loader:
                    naive.append(acc.gather(chunk))
                    valid.append(acc.gather_for_metrics(chunk))
                raw = torch.cat(naive)
                clean = torch.cat(valid)
                pad = (-len(order)) % (batch * 2)
                if not torch.equal(raw, torch.cat([rows, rows[:pad]])):
                    raise ValueError("Unexpected raw sampler order")
                if not torch.equal(clean, rows):
                    raise ValueError("Corrected gather differs from reference")
                baseline = totals(scores, order)
                padded = tuple(raw[:, 1:].sum(dim=0).tolist())
                if tuple(clean[:, 1:].sum(dim=0).tolist()) != baseline:
                    raise ValueError("Wrong cleaned totals")

                def as_records(tensor):
                    return (
                        dict(id=i, baseline=a, candidate=b)
                        for i, a, b in tensor.tolist()
                    )

                gathered = audit(as_records(rows), as_records(raw))
                corrected = audit(as_records(rows), as_records(clean))
                if (
                    gathered.ok != (pad == 0)
                    or gathered.repeated_rows != pad
                    or not corrected.ok
                ):
                    raise ValueError("Audit failed to distinguish raw from corrected")
                if gathered.reversed != (
                    (padded[0] - padded[1]) * (baseline[0] - baseline[1]) < 0
                ):
                    raise ValueError("Incorrect direction of policy change")
                checks += 1
                reversals += (padded[0] - padded[1]) * (baseline[0] - baseline[1]) < 0
                if setting == EXAMPLE and batch == 8:
                    acc.print(
                        f"seed={order_seed} raw={padded}/{len(raw)} corrected={baseline}/{len(clean)}"
                    )
    acc.print(
        f"{checks} paired comparisons matched the expected rows. Raw reversals: {reversals}."
    )
    acc.end_training()


if __name__ == "__main__":
    main()
