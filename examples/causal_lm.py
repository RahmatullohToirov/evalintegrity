"""Audit next-token losses with one or two CPU workers, entirely offline."""

import argparse
import math
from dataclasses import dataclass
from tempfile import TemporaryDirectory

import torch
import transformers
from accelerate import PartialState
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_callback import PrinterCallback

from evalintegrity import audit_reduction
from examples.trainer_loss import causal_stats, pooled_loss


@dataclass(frozen=True)
class Measurement:
    rows: list[tuple[float, int]]
    default: float
    pooled: float


def tiny_models():
    torch.manual_seed(7)
    common = dict(vocab_size=32, bos_token_id=1, eos_token_id=2, use_cache=False)
    return [
        GPT2LMHeadModel(
            GPT2Config(**common, n_layer=1, n_head=2, n_embd=16, n_positions=16)
        ),
        LlamaForCausalLM(
            LlamaConfig(
                **common,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                hidden_size=16,
                intermediate_size=32,
            )
        ),
    ]


@torch.no_grad()
def measure(model, ids, labels, folder, local_batch):
    model.eval()
    # Independent reference. Look up the target at t in the distribution at t-1.
    scores = model(input_ids=ids).logits.double().log_softmax(-1)
    expected = []
    for i, row in enumerate(labels.tolist()):
        values = [
            -scores[i, t - 1, y].item() for t, y in enumerate(row) if t and y != -100
        ]
        expected.append((math.fsum(values), len(values)))
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            folder,
            use_cpu=True,
            report_to="none",
            disable_tqdm=True,
            per_device_eval_batch_size=local_batch,
            dataloader_pin_memory=False,
        ),
        preprocess_logits_for_metrics=causal_stats,
        compute_metrics=pooled_loss,
    )
    trainer.remove_callback(PrinterCallback)
    result = trainer.predict(
        [dict(input_ids=x, labels=y) for x, y in zip(ids, labels, strict=True)]
    )
    torch.testing.assert_close(torch.from_numpy(result.label_ids), labels)
    torch.testing.assert_close(
        torch.from_numpy(result.predictions),
        torch.tensor(expected, dtype=torch.float64),
        atol=1e-6,
        rtol=1e-7,
    )
    count = sum(n for _, n in expected)
    reference = math.fsum(loss for loss, _ in expected) / count
    measured = result.metrics["test_token_loss"]
    if result.metrics["test_target_count"] != count or not math.isclose(
        reference, measured, rel_tol=0, abs_tol=1e-6
    ):
        raise ValueError("Gathered loss or target count differs from the reference")
    return Measurement(expected, result.metrics["test_loss"], measured)


def check_models(state, folder):
    models = tiny_models()
    ids = torch.arange(25).reshape(5, 5) + 3
    labels = ids.clone()
    # Five rows, 14 targets, and an incomplete last batch with either worker layout.
    labels[1, 1:4] = -100
    labels[2, 2] = -100
    labels[3, 3:] = -100
    for batch in (2, 4):
        for mask_first in (False, True):
            target = labels.clone()
            if mask_first:
                target[:, 0] = -100
            gpt2, llama = [
                measure(m, ids, target, folder, batch // state.num_processes)
                for m in models
            ]
            groups = []
            for i, ((a, n), (b, k)) in enumerate(
                zip(gpt2.rows, llama.rows, strict=True)
            ):
                if n != k:
                    raise ValueError("Models scored different numbers of targets")
                groups.append(dict(id=i, count=n, gpt2=a, llama=b))
            options = dict(
                scores=("gpt2", "llama"),
                sums=True,
                lower_is_better=True,
                expected_count=14,
                atol=1e-6,
            )
            pooled = audit_reduction(
                groups, reported=(gpt2.pooled, llama.pooled), **options
            )
            default = audit_reduction(
                groups, reported=(gpt2.default, llama.default), **options
            )
            if not pooled.ok:
                raise ValueError(f"Unexpected pooled losses: {pooled.as_dict()}")
            state.print(
                f"batch={batch} mask_first={mask_first} count={pooled.total_count} "
                f"pooled=({gpt2.pooled:.6f}, {llama.pooled:.6f}) "
                f"default=({gpt2.default:.6f}, {llama.default:.6f}) "
                f"default_reversed={default.reversed}"
            )

    # Identical uniform predictions give a known loss of log(32) at every position.
    for model in models:
        with torch.no_grad():
            model.get_output_embeddings().weight.zero_()
        for mask_first in (False, True):
            target = ids[:4].clone()
            if mask_first:
                target[:, 0] = -100
            run = measure(model, ids[:4], target, folder, 4 // state.num_processes)
            if not math.isclose(run.pooled, math.log(32), rel_tol=1e-12):
                raise ValueError("Uniform predictions should give log(32)")
            state.print(
                f"{type(model).__name__} mask_first={mask_first} "
                f"default={run.default:.6f} pooled={run.pooled:.6f}"
            )


def check_cached(folder):
    # Token IDs for "The capital of France is" with this exact GPT-2 tokenizer.
    model = GPT2LMHeadModel.from_pretrained(
        "openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        local_files_only=True,
    )
    ids = torch.tensor([[464, 3139, 286, 4881, 318]])
    for mask in (None, 0, 2):
        labels = ids.clone()
        if mask is not None:
            labels[:, mask] = -100
        run = measure(model, ids, labels, folder, 1)
        total, count = run.rows[0]
        print(
            f"GPT-2 mask={mask} targets={count} default={run.default:.6f} "
            f"pooled={run.pooled:.6f} reference={total / count:.6f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cached-gpt2",
        action="store_true",
        help="also check a locally cached GPT-2 snapshot",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = PartialState(cpu=True)
    if state.num_processes not in (1, 2) or (
        args.cached_gpt2 and state.num_processes != 1
    ):
        parser.error("Use one or two workers for tiny models and one for --cached-gpt2")
    state.print(
        f"Transformers {transformers.__version__}, PyTorch {torch.__version__}, workers={state.num_processes}"
    )
    with TemporaryDirectory() as folder:
        check_models(state, folder)
        if args.cached_gpt2:
            check_cached(folder)


if __name__ == "__main__":
    main()
