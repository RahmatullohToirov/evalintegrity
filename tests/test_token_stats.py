"""Optional CPU checks. The Trainer job runs these with both supported test versions."""

import math
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

HAS_STACK = all(find_spec(name) for name in ("torch", "transformers", "accelerate"))
if HAS_STACK:
    import torch

    from examples.trainer_loss import causal_stats, pooled_loss, token_stats


@unittest.skipUnless(HAS_STACK, "requires the optional Trainer dependencies")
class TokenStats(unittest.TestCase):
    def test_shift_direction_and_ignored_label(self):
        logits = torch.tensor([[[4.0, -2.0], [-3.0, 2.0], [6.0, -2.0]]]).repeat(2, 1, 1)
        labels = torch.tensor([[1, 0, 1], [0, -100, 1]])
        a, b = math.log1p(math.exp(-6)), math.log1p(math.exp(-5))
        expected = torch.tensor([[a + b, 2], [b, 1]], dtype=torch.float64)
        actual = causal_stats(logits, labels)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
        # The first label and final distribution cannot affect next-token loss.
        labels[:, 0] = -100
        logits[:, -1] = torch.nan
        torch.testing.assert_close(causal_stats(logits, labels), actual)
        report = pooled_loss(SimpleNamespace(predictions=actual.numpy()))
        self.assertAlmostEqual(report["token_loss"], (a + 2 * b) / 3, places=12)
        self.assertEqual(report["target_count"], 3)

    def test_large_vocabulary_matches_analytic_loss(self):
        # A single logit of 16 and 50,256 zeros. Summing in float32 can lose
        # small terms even if the final per-sequence total is cast to float64.
        logits = torch.zeros(1, 2, 50257)
        logits[0, 0, 0] = 16
        stats = causal_stats(logits, torch.tensor([[0, 0]]))
        self.assertAlmostEqual(
            stats[0, 0].item(), math.log1p(50256 * math.exp(-16)), delta=1e-10
        )
        self.assertEqual(stats[0, 1].item(), 1)

    def test_multiple_blocks_and_ragged_rows(self):
        rng = torch.Generator().manual_seed(31)
        # The second row ends at position 128 and the third has no targets.
        labels = torch.randint(11, (3, 261), generator=rng)
        labels[0, [1, 127, 129, 256]] = -100
        labels[1, 129:] = -100
        labels[2] = -100
        logits = torch.randn(3, 11, 261, generator=rng).transpose(1, 2)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            x = logits.to(dtype)
            scores = x.double().log_softmax(-1)
            for shift, hook in enumerate((token_stats, causal_stats)):
                with self.subTest(dtype=dtype, shift=shift):
                    expected = []
                    for i, row in enumerate(labels.tolist()):
                        terms = [
                            -scores[i, t - shift, y].item()
                            for t, y in enumerate(row)
                            if t >= shift and y != -100
                        ]
                        expected.append([math.fsum(terms), len(terms)])
                    torch.testing.assert_close(
                        hook(x, labels),
                        torch.tensor(expected, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )

    def test_zero_targets_and_nonfinite_scores(self):
        for labels in (torch.tensor([[0]]), torch.tensor([[0, -100]])):
            stats = causal_stats(torch.zeros(1, labels.size(1), 2), labels)
            self.assertEqual(stats.tolist(), [[0.0, 0.0]])
            with self.assertRaisesRegex(ValueError, "No scored targets"):
                pooled_loss(SimpleNamespace(predictions=stats.numpy()))
        bad = causal_stats(torch.full((1, 2, 2), torch.nan), torch.tensor([[0, 1]]))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            pooled_loss(SimpleNamespace(predictions=bad.numpy()))

    def test_reject_misaligned_inputs_before_shifting(self):
        logits = torch.zeros(1, 3, 4)
        labels = torch.tensor([[1, 2, 3]])
        for x, y in (
            ((logits,), labels),
            (logits[0], labels),
            (logits, labels[0]),
            (logits, labels[:, :-1]),
            (logits.long(), labels),
            (logits, labels.float()),
            (logits[:, :, :0], labels),
        ):
            with self.assertRaises(ValueError):
                causal_stats(x, y)
