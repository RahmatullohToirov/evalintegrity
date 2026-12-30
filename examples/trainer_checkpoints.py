"""Train on CPU and inspect which checkpoint Trainer actually restores."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers
from accelerate import PartialState
from accelerate.utils import broadcast_object_list
from safetensors.torch import load_file
from transformers import Trainer, TrainingArguments
from transformers.trainer_callback import PrinterCallback

from evalintegrity import audit, audit_reduction

# The two columns are predictions at weights 0 and 1. All targets are zero.
PAIRS = [(3, 0), (0, 1), (0, 1), (0, 1), (0, 3)]


class Regressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([-2.0]))

    def forward(self, input_ids, labels):
        offset, slope = input_ids[:, 1:2], input_ids[:, 2:3]
        logits = offset + self.weight * slope
        return {"logits": logits, "loss": (logits - labels).square().mean()}


def run(folder, state, pairs, metric):
    # Training predicts w against target 2. Two SGD steps take -2 to 0 to 1.
    train = [dict(input_ids=[i, 0, 1], labels=[2.0]) for i in range(8)]
    evaluate = [
        dict(input_ids=[i, a, b - a], labels=[0.0]) for i, (a, b) in enumerate(pairs)
    ]
    predictions = []

    def row_metric(output):
        ids = output.inputs[:, 0].tolist()
        residual = output.predictions.astype("float64") - output.label_ids
        losses = residual[:, 0] ** 2
        predictions.append(list(zip(ids, losses.tolist(), strict=True)))
        return {"row_mse": float(losses.mean())}

    batch = 4 // state.num_processes
    trainer = Trainer(
        model=Regressor(),
        args=TrainingArguments(
            output_dir=str(folder),
            use_cpu=True,
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
            ddp_find_unused_parameters=False,
            per_device_train_batch_size=batch,
            per_device_eval_batch_size=batch,
            optim="sgd",
            learning_rate=0.25,
            lr_scheduler_type="constant",
            max_grad_norm=0.0,
            max_steps=2,
            eval_strategy="steps",
            eval_steps=1,
            save_strategy="steps",
            save_steps=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model=metric,
            greater_is_better=False if metric else None,
            include_for_metrics=["inputs"] if metric else [],
        ),
        train_dataset=train,
        eval_dataset=evaluate,
        compute_metrics=row_metric if metric else None,
    )
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    logs = [r for r in trainer.state.log_history if "eval_loss" in r]
    if [r["step"] for r in logs] != [1, 2]:
        raise ValueError("Expected one evaluation per checkpoint")
    truth = [
        dict(id=i, count=1, baseline=a**2, candidate=b**2)
        for i, (a, b) in enumerate(pairs)
    ]
    if metric:
        if len(predictions) != 2:
            raise ValueError("Expected both checkpoints' predictions")
        rows = []
        for (i, a), (j, b) in zip(*predictions, strict=True):
            if i != j:
                raise ValueError("Evaluation IDs differ between checkpoints")
            rows.append(dict(id=i, baseline=a, candidate=b))
        if not audit(truth, rows, lower_is_better=True).ok:
            raise ValueError("Predictions disagree with direct checkpoint scores")
    values = tuple(row[metric or "eval_loss"] for row in logs)
    result = audit_reduction(
        truth,
        reported=values,
        lower_is_better=True,
        expected_count=len(pairs),
        atol=1e-6,
    )
    if metric == "eval_row_mse" and not result.ok:
        raise ValueError("Per-row metric missed the reference")

    restored = trainer.model.weight.detach().item()
    if values[0] == values[1]:
        raise ValueError("Expected distinct checkpoint scores")
    chosen = 1 if values[0] < values[1] else 2
    for step in (1, 2):
        path = folder / f"checkpoint-{step}" / "model.safetensors"
        if load_file(str(path))["weight"].item() != step - 1:
            raise ValueError(f"Unexpected weight in checkpoint {step}")
    if (
        Path(trainer.state.best_model_checkpoint) != folder / f"checkpoint-{chosen}"
        or restored != chosen - 1
        or not math.isclose(trainer.state.best_metric, min(values), abs_tol=1e-6)
    ):
        raise ValueError("Restored weight and selection metric disagree")
    state.print(
        f"{len(pairs)} rows, {metric or 'default'}: {values[0]:.4f} / {values[1]:.4f}, "
        f"restored checkpoint {chosen} (weight {restored:g})"
    )
    return result


def main(folder, expect_reversal):
    state = PartialState(cpu=True)
    if state.num_processes not in (1, 2):
        raise ValueError("Run on one machine with one or two CPU workers")
    if expect_reversal and state.num_processes != 2:
        raise ValueError("--expect-reversal requires two CPU workers")
    # All workers must load the same checkpoint written by rank zero.
    shared = [folder]
    broadcast_object_list(shared)
    state.print(
        f"Transformers {transformers.__version__}, workers {state.num_processes}"
    )
    for pairs in (PAIRS, PAIRS + [(0, 0)] * 3):
        results = {
            metric: run(
                Path(shared[0]) / f"{len(pairs)}-{metric}", state, pairs, metric
            )
            for metric in (None, "eval_loss", "eval_row_mse")
        }
        if results[None] != results["eval_loss"]:
            raise ValueError("Adding the metric callback changed eval_loss")
        if len(pairs) == 5 and expect_reversal:
            if not results[None].reversed or any(
                not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)
                for actual, expected in zip(results[None].reported.means, (2.7, 1.5))
            ):
                raise ValueError("The pinned scalar reversal did not reproduce")
        elif not results[None].ok:
            raise ValueError("Default checkpoint selection differs from the reference")
    state.wait_for_everyone()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect-reversal",
        action="store_true",
        help="Verify the pinned two-worker behavior",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory() as output:
            main(output, args.expect_reversal)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
