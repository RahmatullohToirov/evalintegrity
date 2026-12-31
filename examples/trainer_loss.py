"""Check token-level evaluation with Hugging Face Trainer. No Hub downloads."""

import math
from itertools import combinations
from tempfile import TemporaryDirectory

import torch
import transformers
from torch import nn
from torch.nn.functional import cross_entropy
from transformers import (
    DistilBertConfig,
    DistilBertForMaskedLM,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_callback import PrinterCallback

from evalintegrity import audit_reduction


def token_stats(logits, labels):
    """Sum losses and count targets for same-position token prediction."""
    return _stats(logits, labels, shift=False)


def causal_stats(logits, labels):
    """Score labels[t + 1] with logits[t] for ordinary decoder-only language models."""
    return _stats(logits, labels, shift=True)


@torch.no_grad()
def _stats(logits, labels, *, shift):
    if (
        not isinstance(logits, torch.Tensor)
        or not isinstance(labels, torch.Tensor)
        or logits.ndim != 3
        or logits.shape[:2] != labels.shape
        or not logits.is_floating_point()
        or labels.dtype != torch.long
        or logits.size(2) == 0
    ):
        raise ValueError(
            "Expected floating logits [batch, positions, classes] and int64 labels [batch, positions]"
        )
    if shift:
        logits, labels = logits[:, :-1], labels[:, 1:]
    # Keep one sum and count per row until Trainer trims sampler padding. Aim
    # for at most 32 MiB of double logits per block, with at least one position.
    width = max(1, min(128, (1 << 22) // max(1, len(labels) * logits.size(2))))
    totals = logits.new_zeros(len(labels), dtype=torch.float64)
    for start in range(0, labels.size(1), width):
        block = logits[:, start : start + width]
        targets = labels[:, start : start + width]
        # Upcast before the vocabulary reduction, where small probabilities
        # can already be lost. Casting only the final sums is too late.
        losses = cross_entropy(
            block.flatten(0, 1).double(), targets.reshape(-1), reduction="none"
        ).view_as(targets)
        totals += losses.sum(1)
    return torch.stack((totals, (labels != -100).sum(1)), dim=1)


def pooled_loss(prediction):
    loss_sum, count = prediction.predictions.sum(axis=0)
    if not count:
        raise ValueError("No scored targets")
    if not math.isfinite(loss_sum):
        raise ValueError("Nonfinite token loss")
    return {"token_loss": float(loss_sum / count), "target_count": int(count)}


class Classifier(nn.Module):
    """The two fixed classifiers favor opposite input tokens."""

    def __init__(self, direction):
        super().__init__()
        self.table = nn.Embedding.from_pretrained(
            torch.tensor([[3.0, 0.0], [0.0, 3.0]]) * direction
        )

    def forward(self, input_ids, labels):
        logits = self.table(input_ids)
        return {
            "loss": cross_entropy(logits.transpose(1, 2), labels),
            "logits": logits,
        }


def dataset(long_positions, uniform):
    rows = []
    groups = []
    # A direct two-class negative log-likelihood, independent of torch.
    low = math.log1p(math.exp(-3))
    high = math.log1p(math.exp(3))
    for i in range(5):
        token = int(i in long_positions)
        n = 3 if uniform else (8 if token else 1)
        rows.append(dict(input_ids=[token] * 8, labels=[0] * n + [-100] * (8 - n)))
        a, b = (high, low) if token else (low, high)
        groups.append(dict(id=i, count=n, baseline=a, candidate=b))
    return rows, groups


def make_trainer(folder, batch_size, model):
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=folder,
            use_cpu=True,
            per_device_eval_batch_size=batch_size,
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
        ),
        preprocess_logits_for_metrics=token_stats,
        compute_metrics=pooled_loss,
    )
    trainer.remove_callback(PrinterCallback)
    return trainer


def batch_average(groups, batch_size, column):
    """Reconstruct a scalar batch loss repeated once per sequence."""
    total = 0.0
    for start in range(0, len(groups), batch_size):
        batch = groups[start : start + batch_size]
        n = sum(g["count"] for g in batch)
        total += len(batch) * sum(g[column] * g["count"] for g in batch) / n
    return total / len(groups)


def compare(logs, groups, key, expected_count):
    return audit_reduction(
        groups,
        reported=tuple(log[key] for log in logs),
        lower_is_better=True,
        expected_count=expected_count,
        atol=1e-6,
    )


def check_grid(folder):
    """Exhaust all ten placements of two type-1 sequences among five inputs."""
    for batch_size in range(1, 6):
        trainers = [
            make_trainer(folder, batch_size, Classifier(sign)) for sign in (1, -1)
        ]
        for uniform in (False, True):
            mismatches = reversals = 0
            count = 15 if uniform else 19
            for positions in combinations(range(5), 2):
                rows, groups = dataset(positions, uniform)
                logs = [trainer.evaluate(eval_dataset=rows) for trainer in trainers]
                for log, column in zip(logs, ("baseline", "candidate")):
                    expected = batch_average(groups, batch_size, column)
                    if log["eval_target_count"] != count or not math.isclose(
                        log["eval_loss"], expected, abs_tol=1e-6, rel_tol=0
                    ):
                        raise ValueError(
                            f"Unexpected count or default loss at {batch_size=}, {positions=}"
                        )
                default = compare(logs, groups, "eval_loss", count)
                pooled = compare(logs, groups, "eval_token_loss", count)
                if not pooled.ok:
                    raise ValueError(f"Token loss mismatch: {pooled.as_dict()}")
                mismatches += not default.ok
                reversals += default.reversed
            expected = (
                (0, 0)
                if uniform
                else [(10, 10), (10, 2), (10, 1), (10, 0), (0, 0)][batch_size - 1]
            )
            if (mismatches, reversals) != expected:
                raise ValueError(f"Unexpected results at {batch_size=}, {uniform=}")
            print(
                f"Batch {batch_size}, {count} targets: {mismatches}/10 default mismatches, "
                f"{reversals} strict reversals, 10/10 pooled matches"
            )


@torch.no_grad()
def check_masked_lm(folder):
    """Compare the hook to a single forward pass on two tiny untrained models."""
    ids = torch.arange(40).reshape(5, 8) % 29 + 2
    counts = [0, 1, 2, 4, 8]
    valid = torch.arange(8) < torch.tensor(counts)[:, None]
    labels = ids.masked_fill(~valid, -100)
    inputs = ids.masked_fill(valid, 1)
    rows = [dict(input_ids=x, labels=y) for x, y in zip(inputs, labels)]
    groups = [dict(id=i, count=n) for i, n in enumerate(counts)]
    models = []
    for seed, column in ((41, "baseline"), (42, "candidate")):
        torch.manual_seed(seed)
        model = DistilBertForMaskedLM(
            DistilBertConfig(
                vocab_size=32,
                dim=16,
                hidden_dim=32,
                n_layers=1,
                n_heads=2,
                max_position_embeddings=16,
            )
        ).eval()
        models.append(model)
        # Index the original token's log probability directly, before batching.
        logits = model(input_ids=inputs).logits
        target_loss = (
            -logits.double().log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1)
        )
        for i, group in enumerate(groups):
            group[column] = target_loss[i, valid[i]].sum().item()
    # Also exercise an evaluation with no targets anywhere.
    trainer = make_trainer(folder, 1, models[0])
    try:
        trainer.evaluate(eval_dataset=rows[:1])
    except ValueError as exc:
        if str(exc) != "No scored targets":
            raise
    else:
        raise ValueError("Accepted a dataset with no targets")
    for batch in (1, 2, 3, 4, 5):
        logs = [
            make_trainer(folder, batch, model).evaluate(eval_dataset=rows)
            for model in models
        ]
        result = audit_reduction(
            groups,
            sums=True,
            reported=tuple(log["eval_token_loss"] for log in logs),
            expected_count=15,
            lower_is_better=True,
            atol=1e-6,
        )
        if not result.ok or any(log["eval_target_count"] != 15 for log in logs):
            raise ValueError(f"Masked LM mismatch at batch {batch}")
    print(
        "DistilBERT: 5/5 batch sizes match direct token log probabilities, 15 targets."
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Transformers", transformers.__version__, "PyTorch", torch.__version__)
    with TemporaryDirectory() as folder:
        check_grid(folder)
        check_masked_lm(folder)
