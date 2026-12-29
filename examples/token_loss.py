"""CPU check of pooled token loss using synthetic logits and ignored labels."""

from itertools import permutations

import torch
from torch.nn.functional import cross_entropy

from evalintegrity import audit_reduction


def check(counts):
    # The first model favors class 0 on the first three sequences. The second
    # favors class 0 on the last two. Each valid target is class 0.
    labels = torch.zeros((5, 8), dtype=torch.long)
    labels[torch.arange(8) >= torch.tensor(counts)[:, None]] = -100
    scores = torch.tensor([3, 3, 3, -3, -3], dtype=torch.float64)
    logits = torch.stack((scores, torch.zeros_like(scores)), dim=1)
    first = logits[:, :, None].expand(-1, -1, 8)
    models = (first, -first)
    reference = tuple(cross_entropy(m, labels).item() for m in models)
    runs = disagreements = reversals = 0
    for order in permutations(range(5)):
        for batch in range(1, 6):
            groups = []
            for start in range(0, 5, batch):
                idx = list(order[start : start + batch])
                targets = labels[idx]
                a, b = (
                    cross_entropy(m[idx], targets, reduction="sum").item()
                    for m in models
                )
                groups.append(
                    dict(
                        id=start,
                        count=(targets != -100).sum().item(),
                        baseline=a,
                        candidate=b,
                    )
                )
            options = dict(
                sums=True, expected_count=sum(counts), lower_is_better=True, atol=1e-12
            )
            good = audit_reduction(groups, reported=reference, **options)
            if not good.ok:
                raise ValueError(
                    f"Pooled loss mismatch at batch {batch}, order {order}"
                )
            # Deliberately give every nonempty batch the same weight.
            sizes = [g for g in groups if g["count"]]
            # Simulate 12-place logging so roundoff in a tie cannot flip a winner.
            equal = tuple(
                round(sum(g[k] / g["count"] for g in sizes) / len(sizes), 12)
                for k in ("baseline", "candidate")
            )
            result = audit_reduction(groups, reported=equal, **options)
            runs += 1
            disagreements += not result.ok
            reversals += result.reversed
    print(
        f"Targets {counts}: {runs} pooled checks passed. Equal batch weights "
        f"changed {disagreements} results, including {reversals} strict reversals."
    )
    return runs, disagreements, reversals


if __name__ == "__main__":
    torch.set_num_threads(1)
    for counts, expected in (
        ([1, 1, 1, 8, 8], (600, 480, 252)),
        ([0, 1, 1, 8, 8], (600, 392, 88)),
        ([3, 3, 3, 3, 3], (600, 360, 48)),
    ):
        if check(counts) != expected:
            raise ValueError(f"Unexpected result for target counts {counts}")
