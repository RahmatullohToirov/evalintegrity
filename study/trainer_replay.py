"""Check Trainer.evaluate on one or two CPU workers without downloading models."""

import math
import os
from importlib.metadata import version
from itertools import permutations
from tempfile import TemporaryDirectory

import torch
from transformers import Trainer, TrainingArguments
from transformers.trainer_callback import PrinterCallback

from evalintegrity import audit, audit_reduction

from .trainer import agent_rows, rank_total


class FixedRegressor(torch.nn.Module):
    """Select one of two predictions. The first input column is an unused ID."""

    def __init__(self, column):
        super().__init__()
        self.linear = torch.nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[0, column] = 1
        self.seen = []

    def forward(self, input_ids, labels):
        self.seen.extend(input_ids[:, 0].tolist())
        logits = self.linear(input_ids.float())
        return {"logits": logits, "loss": torch.nn.functional.mse_loss(logits, labels)}


class Evaluation:
    def __init__(self, folder, local_batch, column):
        self.model = FixedRegressor(column)
        self.trainer = Trainer(
            model=self.model,
            args=TrainingArguments(
                output_dir=folder,
                use_cpu=True,
                report_to="none",
                disable_tqdm=True,
                dataloader_pin_memory=False,
                include_for_metrics=["inputs"],
                per_device_eval_batch_size=local_batch,
            ),
            compute_metrics=self.metric,
        )
        self.trainer.remove_callback(PrinterCallback)

    def metric(self, output):
        # Trainer has gathered the individual predictions and removed padding.
        ids = output.inputs[:, 0].tolist()
        losses = ((output.predictions - output.label_ids) ** 2)[:, 0].tolist()
        self.rows = list(zip(ids, losses, strict=True))
        return {"row_mse": sum(losses) / len(losses)}

    def run(self, data):
        self.rows = []
        self.model.seen.clear()
        log = self.trainer.evaluate(eval_dataset=data)
        args = self.trainer.args
        # Verify the actual forward calls separately from the post-gather IDs.
        order = [row["input_ids"][0] for row in data]
        b = args.per_device_eval_batch_size
        if args.world_size == 2:
            padded = order + order[: (-len(order)) % (2 * b)]
            expected = [
                value
                for i, value in enumerate(padded)
                if i // b % 2 == args.process_index
            ]
        else:
            expected = order
        if self.model.seen != expected:
            raise ValueError(f"Unexpected sampler order on rank {args.process_index}")
        return log


def run_pair(evaluators, inputs, world):
    data = [dict(input_ids=[i, a, b], labels=[0.0]) for i, a, b in inputs]
    truth = [dict(id=i, baseline=a * a, candidate=b * b, count=1) for i, a, b in inputs]
    logs = [evaluation.run(data) for evaluation in evaluators]
    gathered = []
    for (i, a), (j, b) in zip(*(ev.rows for ev in evaluators), strict=True):
        if i != j:
            raise ValueError("Prediction IDs differ between models")
        gathered.append(dict(id=i, baseline=a, candidate=b))
    if not audit(truth, gathered, lower_is_better=True).ok:
        raise ValueError("Gathered predictions differ from the reference")

    def compare(key):
        return audit_reduction(
            truth,
            reported=tuple(log[key] for log in logs),
            lower_is_better=True,
            expected_count=len(truth),
            atol=1e-6,
        )

    if not compare("eval_row_mse").ok:
        raise ValueError("Row-level MSE failed to recover the reference")
    for column, ev, log in zip(("baseline", "candidate"), evaluators, logs):
        losses = [row[column] for row in truth]
        local = ev.trainer.args.per_device_eval_batch_size
        total = sum(losses) if world == 1 else rank_total(losses, local)
        if not math.isclose(
            log["eval_loss"], total / len(data), rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(f"Unexpected scalar loss for {column}: {log['eval_loss']}")
    return compare("eval_loss")


def main(folder):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2):
        raise ValueError("Expected one or two CPU processes")

    def pair(global_batch):
        models = [Evaluation(folder, global_batch // world, j) for j in (1, 2)]
        if any(ev.trainer.args.world_size != world for ev in models):
            raise ValueError("Trainer world size differs from the launcher")
        return models

    models = pair(4)
    show = models[0].trainer.accelerator.print
    show(f"Transformers {version('transformers')}, workers {world}")
    # One target per example. Never vary token counts or input lengths.
    synthetic = [(0, 3, 0), (1, 0, 1), (2, 0, 1), (3, 0, 1), (4, 0, 3)]
    mismatches = flips = 0
    for index, order in enumerate(permutations(synthetic)):
        result = run_pair(models, order, world)
        if index == 0:
            a, b = result.reported.means
            show(f"Order 0,1,2,3,4: eval_loss {a:.1f} / {b:.1f}, reference 1.8 / 2.4")
        mismatches += not result.ok
        flips += result.reversed
    if (mismatches, flips) != ((84, 42) if world == 2 else (0, 0)):
        raise ValueError("Changed scalar-loss behavior in the permutation experiment")
    show(
        f"120 orders: {mismatches} scalar mismatches, {flips} reversals. All per-row checks passed."
    )

    rows = agent_rows()
    indices = {task: i for i, (task, _, _) in enumerate(rows)}
    for batch in (4, 8, 16, 32):
        models = pair(batch)
        for label, sequence in (("selected", rows), ("sorted", sorted(rows))):
            # Squaring a binary failure bit returns that same bit.
            inputs = [(indices[task], a, b) for task, a, b in sequence]
            result = run_pair(models, inputs, world)
            a, b = result.reported.means
            show(
                f"Global batch {batch:2}, {label:8}: {a:.8f} / {b:.8f}, "
                f"reversed={result.reversed}, per-row check passed"
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory() as folder:
            main(folder)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
