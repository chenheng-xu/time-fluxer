"""The compiled blocks compute the same function as the plain ones. Needs a GPU."""

import unittest

import torch

from experiments.runner import compile_blocks, seed_everything
from main import load_config
from models import build_model


@unittest.skipUnless(torch.cuda.is_available(), 'needs a GPU')
class Compiled(unittest.TestCase):
    def gradients(self, name, compiled, extra=(), sizes=(8, 8, 3), tf32=False):
        """Outputs, gradients and checkpoint keys of a model after one batch of every size."""
        torch.backends.cuda.matmul.allow_tf32 = tf32
        cfg, _ = load_config(name, 'AirQuality', 96, overrides=['dropout=0.0', *extra])
        cfg.num_variables = 200
        seed_everything(0)
        model = build_model(cfg).cuda()
        if compiled:
            compile_blocks(model)
        outputs = []
        for size in sizes:  # the smaller last batch takes the plain path
            x = torch.randn(size, 96, 200, device='cuda')
            mark = torch.randint(0, 24, (size, 96, 4), device='cuda').float()
            y = model(x, mark)
            (y - x.flip(1)).pow(2).mean().backward()
            outputs.append(y.detach())
        with torch.no_grad():
            outputs.append(model.eval()(x.repeat(3, 1, 1)[:8], mark.repeat(3, 1, 1)[:8]))
        return outputs, {k: p.grad for k, p in model.named_parameters()}, list(model.state_dict())

    def check(self, name, *extra):
        """Outputs, gradients and checkpoint keys are unchanged."""
        plain, grads, keys = self.gradients(name, False, extra)
        total = torch.stack([g.norm() for g in grads.values()]).norm()
        # BatchNorm subtracts a bias right in front of it again, so that its gradient is zero up to
        # rounding.
        zero = []
        if 'block_norm=batch' in extra:
            zero = [k for k in grads if k.endswith(('proj_out.bias', 'ffn.3.bias'))]
        for tf32, limit in ((False, 2e-5), (True, 2e-3)):
            fused, fused_grads, fused_keys = self.gradients(name, True, extra, tf32=tf32)
            out = max(((a - b).norm() / a.norm()).item() for a, b in zip(plain, fused))
            grad = max(
                ((grads[k] - fused_grads[k]).norm() / grads[k].norm()).item()
                for k in grads
                if k not in zero
            )
            for k in zero:
                self.assertLess(max(grads[k].norm(), fused_grads[k].norm()) / total, limit, k)
            print(
                f'{" ".join((name, *extra)):36s} tf32={tf32} relative difference: '
                f'outputs {out:.1e}, gradients {grad:.1e}',
                flush=True,
            )
            self.assertEqual(keys, fused_keys)
            self.assertLess(out, limit, name)
            self.assertLess(grad, 10 * limit, name)

    def test_attention(self):
        self.check('PatchTST', 'block_norm=layer')
        self.check('iTransformer')

    def test_attention_batch_norm(self):
        self.check('PatchTST', 'block_norm=batch')

    def test_time_fluxer(self):
        self.check('TiF-T')

    def test_time_fluxer_static(self):
        self.check('TiF-T', 'time_static_kernel=explicit')

    def test_variable_fluxer(self):
        self.check('TiF-V', 'static_kernel=none')
        self.check('TiF-V', 'static_kernel=lowrank')

    def test_two_axes_serial(self):
        self.check('TiF-S')

    def test_two_axes_parallel(self):
        self.check('TiF-P')

    def test_closures(self):
        self.check('TiF-V', 'variable_closure=causal')
        self.check('TiF-V', 'variable_closure=symmetric')
        self.check('TiF-T', 'time_closure=circular')

    def test_routed_slots(self):
        self.check('TiF-V', 'variable_slots=64')
        self.check('iTransformer', 'variable_slots=64')

    def test_static_kernel_only(self):
        self.check('TiF-V', 'dynamic_kernel=false')

    def test_every_position(self):
        every = ('every_position=true', 'stride=16', 'pad_end=0')
        self.check('TiF-T', *every)
        self.check('PatchTST', *every, 'causal=true', 'block_norm=layer')

    def test_variable_fluxer_explicit(self):
        self.check('TiF-V', 'static_kernel=explicit')


if __name__ == '__main__':
    unittest.main()
