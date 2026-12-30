"""Optional CPU replay with the ACT loss and evaluation helper from LeRobot #5561."""

import math
from types import SimpleNamespace

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from study.masked_actions import EPISODES, LAYOUTS, all_scores, check_pair, chunks, reversals


def loader(trace, horizon, action, size):
    rows = []
    for window in chunks(trace, horizon):
        # A nonzero sentinel catches accidental inclusion of masked positions.
        prediction = torch.full((horizon, 1), 10.0)
        prediction[: len(window), 0] = torch.tensor(window)
        rows.append(
            {
                action: torch.zeros_like(prediction),
                "action_is_pad": torch.arange(horizon) >= len(window),
                "prediction": prediction,
            }
        )
    return DataLoader(rows, batch_size=size, shuffle=False)


def check(act_forward, evaluation_loss, action):
    torch.set_num_threads(1)
    acc = Accelerator(cpu=True)
    if acc.num_processes not in (1, 2):
        raise ValueError("Run with one or two CPU processes")

    class FixedPredictions(torch.nn.Module):
        config = SimpleNamespace(image_features={}, use_vae=False)

        def model(self, batch):
            return batch["prediction"], (None, None)

        # Keep the actual ACT reduction. Replace only the predictor.
        forward = act_forward

    policy = FixedPredictions().eval()
    for frames, horizon in EPISODES:
        scores = all_scores(frames, horizon)
        for workers, size in LAYOUTS:
            if workers != acc.num_processes:
                continue
            observed = {}
            for trace, reference in scores.items():
                for length in (1, horizon):
                    loss = evaluation_loss(
                        policy,
                        loader(trace, length, action, size),
                        lambda batch: batch,
                        acc,
                        acc.device,
                    )
                    if length == 1:
                        expected = trace.count("1") / frames
                    else:
                        observed[trace] = loss
                        expected = float(reference[workers, size])
                    if not math.isclose(loss, expected, rel_tol=0, abs_tol=1e-7):
                        raise ValueError(f"{trace}, horizon {length}: {loss} vs {expected}")

            pairs = {p for batch in (2, 4) for p in reversals(scores, batch)[1]}
            for pair in sorted(pairs):
                logged = tuple(observed[t] for t in pair)
                result = check_pair(pair, horizon, (workers, size), logged)
                a, b = (scores[t] for t in pair)
                if result.reversed != (a[workers, size] > b[workers, size]):
                    raise ValueError(f"Unexpected ranking for {pair}")
            acc.print(
                f"{workers}x{size}, {frames} frames: {len(scores)} masked "
                f"and {len(scores)} unmasked checks passed"
            )
    acc.end_training()


if __name__ == "__main__":
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.scripts.lerobot_train import _distributed_eval_loss
    from lerobot.utils.constants import ACTION

    check(ACTPolicy.forward, _distributed_eval_loss, ACTION)
