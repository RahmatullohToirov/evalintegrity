"""Reproduce the five-row loss discrepancy without installing EvalIntegrity."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Trainer, TrainingArguments


class Lookup(torch.nn.Module):
    """Row i has target i. The lookup returns the model's fixed prediction."""

    def __init__(self, predictions):
        super().__init__()
        weights = torch.tensor(predictions, dtype=torch.float32).reshape(-1, 1)
        self.values = torch.nn.Embedding.from_pretrained(weights)

    def forward(self, input_ids, labels):
        y = self.values(input_ids.flatten())
        return {"logits": y, "loss": (y - labels).square().mean()}


def write_rows(path, pairs):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "baseline", "candidate"))
        for i, pair in enumerate(pairs):
            writer.writerow((i, *pair))


def check(folder, export):
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    if workers not in (1, 2):
        raise ValueError("Run with one or two CPU workers")
    args = TrainingArguments(
        output_dir=folder,
        use_cpu=True,
        per_device_eval_batch_size=4 // workers,
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )
    if args.world_size != workers:
        raise RuntimeError("Unexpected number of Trainer workers")
    rows = [dict(input_ids=[i], labels=[float(i)]) for i in range(5)]
    observed, reported = [], []
    for values in ([3, 1, 2, 3, 4], [0, 2, 3, 4, 7]):
        trainer = Trainer(model=Lookup(values), args=args)
        output = trainer.predict(rows)
        ids = output.label_ids.flatten().tolist()
        if ids != [0, 1, 2, 3, 4]:
            raise ValueError("Unexpected target IDs after gathering")
        observed.append(
            [
                (p - i) ** 2
                for p, i in zip(output.predictions.flatten().tolist(), ids, strict=True)
            ]
        )
        reported.append(output.metrics["test_loss"])

    reference = [(9, 0), (0, 1), (0, 1), (0, 1), (0, 9)]
    pairs = list(zip(*observed, strict=True))
    if pairs != reference:
        raise ValueError(
            "Gathered squared errors differ from the hand-computed reference"
        )
    means = [sum(col) / len(col) for col in observed]
    if args.process_index == 0:
        print(
            f"{workers} worker(s), rows {len(pairs)}, per-row means {means}, test_loss {reported}"
        )
        export.mkdir(parents=True, exist_ok=True)
        write_rows(export / "reference.csv", reference)
        write_rows(export / "observed.csv", pairs)
        for name, scores in (("reported", reported), ("recomputed", means)):
            (export / f"{name}.json").write_text(
                json.dumps(scores, allow_nan=False) + "\n", encoding="ascii"
            )
    expected = [1.8, 2.4] if workers == 1 else [2.7, 1.5]
    if not all(
        math.isclose(x, y, rel_tol=0, abs_tol=1e-6) for x, y in zip(reported, expected)
    ):
        raise ValueError("Trainer scalar behavior differs from the pinned versions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="directory for CSV and JSON results"
    )
    options = parser.parse_args()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory() as folder:
            check(folder, options.output)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
