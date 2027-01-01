"""The closures of the two axes and the training at every position."""

import unittest
from types import SimpleNamespace

import torch

from experiments.probe import context_errors
from experiments.runner import training_pair
from layers.fluxer import Fluxer
from tests.test_models import make

EVERY = ['every_position=true', 'stride=16', 'pad_end=0']
ONCE = {
    'causal': ('TiF-T', *EVERY),
    'circular': ('TiF-T', *EVERY, 'time_closure=circular'),
    'attention': ('PatchTST', *EVERY, 'causal=true', 'block_norm=layer'),
}


class Closures(unittest.TestCase):
    READS = {
        'circular': lambda d, N: True,
        'causal': lambda d, N: d >= 0,
        'symmetric': lambda d, N: -(N // 2) <= d < (N + 1) // 2,
    }

    def test_equal_the_written_out_sums(self):
        for N in (6, 7):
            q, k = torch.randn(2, 2, N, 3, dtype=torch.float64)
            for closure, reads in self.READS.items():
                expected = torch.zeros_like(q)
                for t in range(N):
                    for s in range(N):
                        if reads(t - s, N):
                            expected[:, t] += q[:, s] * k[:, (t - s) % N]
                expected *= (N if closure == 'circular' else 2 * N) ** -0.5
                torch.testing.assert_close(Fluxer(4, closure=closure).convolve(q, k), expected)

    def test_ablations_keep_the_scale_of_the_model(self):
        """A kernel that reads only the token itself gives the same output under every closure."""
        for name, key, tokens in (('TiF-V', 'variable_closure', 11), ('TiF-T', 'time_closure', 12)):
            q = torch.randn(2, tokens, 512, dtype=torch.float64)
            k = torch.zeros_like(q)
            k[:, 0] = 1
            outputs = []
            for closure in self.READS if name == 'TiF-V' else ('causal', 'circular'):
                model = make(name, 7, 96, f'{key}={closure}')
                mixer = (model.variable_blocks if name == 'TiF-V' else model.time_blocks)[0].mixer
                self.assertEqual(mixer.closure, closure)
                outputs.append(mixer.convolve(q, k) * mixer.scale)
            for other in outputs[1:]:
                torch.testing.assert_close(other, outputs[0])

    def test_closures_have_the_same_parameters(self):
        shapes = []
        for closure in self.READS:
            model = make('TiF-V', 7, 96, f'variable_closure={closure}')
            shapes.append({k: v.shape for k, v in model.state_dict().items()})
        self.assertTrue(shapes[0] == shapes[1] == shapes[2])

    def test_the_static_kernel_alone_does_not_read_the_input(self):
        model = make('TiF-V', 7, 96, 'dynamic_kernel=false')
        self.assertEqual(model.variable_blocks[0].mixer.proj_in.weight.shape, (1024, 512))


class EveryPosition(unittest.TestCase):
    def test_a_position_reads_later_patches_only_under_the_circular_closure(self):
        x = torch.randn(2, 96, 5, dtype=torch.float64)
        for arm, (name, *options) in ONCE.items():
            model = make(name, 5, 24, *options).double().eval()
            full = model(x, all_positions=True)
            self.assertEqual(full.shape, (2, 6, 24, 5))
            torch.testing.assert_close(model(x), full[:, -1])
            other = x.clone()
            other[:, 48:] += 1
            change = (model(other, all_positions=True) - full).abs().amax((0, 2, 3))
            self.assertGreater(change[3:].min(), 1e-6)
            check = self.assertGreater if arm == 'circular' else self.assertLess
            check(change[:3].max(), 1e-9, arm)

    def test_the_targets_follow_each_patch(self):
        # Every value is step + 1000 * variable.
        steps = torch.arange(96 + 24.0)[None, :, None] + 1000 * torch.arange(3.0)
        cfg = SimpleNamespace(every_position=True, pred_len=24, patch_len=16)
        _, target = training_pair(lambda *a, **k: None, steps[:, :96], None, steps[:, 96:], cfg)
        self.assertEqual(target.shape, (1, 6, 24, 3))
        for t in range(6):
            torch.testing.assert_close(target[0, t], steps[0, (t + 1) * 16 : (t + 1) * 16 + 24])

    def test_a_shorter_history(self):
        x, y = torch.randn(4, 96, 5).double(), torch.randn(4, 24, 5).double()
        # Padded with zeros, a causal model forecasts as inside the window.
        for arm, (name, *options) in ONCE.items():
            errors = context_errors(make(name, 5, 24, *options).double().eval(), x, None, y, 16)
            for c in range(16, 96, 16):
                same = abs(errors[c]['pad'] - errors[c]['window']) < 1e-9
                self.assertEqual(same, arm != 'circular', (arm, c))
        # At full length every rule gives the plain error, and the model is left as it was.
        model = make('TiF-T', 5, 24).double().eval()
        errors, plain = context_errors(model, x, None, y, 16), (model(x) - y).pow(2).sum().item()
        for rule in ('zero', 'edge', 'mean', 'observed'):
            self.assertAlmostEqual(errors[96][rule], plain, places=6)
            self.assertEqual(len({round(errors[48][r], 6) for r in errors[48]}), 4)
        torch.testing.assert_close(model(x), make('TiF-T', 5, 24).double().eval()(x))


if __name__ == '__main__':
    unittest.main()
