"""The variable layers over routed slots."""

import unittest

import torch

from experiments.probe import orders
from layers.attention import SelfAttention
from layers.fluxer import Fluxer
from layers.routing import Routed
from tests.test_models import count, make

ARMS = {'TiF-V': Fluxer, 'iTransformer': SelfAttention}


class Slots(unittest.TestCase):
    def test_equals_the_written_out_sums(self):
        torch.manual_seed(0)
        layer, x = Routed(torch.nn.Tanh(), 6, 3).double(), torch.randn(2, 5, 6, dtype=torch.float64)
        for b in range(2):
            r = [torch.sigmoid(layer.route(layer.norm(x[b, i]))) for i in range(5)]
            slots = []
            for k in range(3):
                total = sum(r[i][k] * x[b, i] for i in range(5))
                slots.append(torch.tanh(total / sum(r[i][k] for i in range(5))))
            for i in range(5):
                y = sum(r[i][k] * slots[k] for k in range(3)) / r[i].sum()
                y = y * torch.sigmoid(layer.gate(x[b, i]))
                torch.testing.assert_close(layer(x)[b, i], y)

    def test_the_order_of_the_variables_does_not_matter(self):
        x, x_mark = torch.randn(2, 96, 40).double(), torch.rand(2, 96, 4).double()
        for name in (*ARMS, 'TiF-S', 'TiF-P'):
            model = make(name, 40, 24, 'variable_slots=8').double().eval()
            for order in (torch.randperm(40), torch.arange(40).roll(1), torch.arange(40).flip(0)):
                torch.testing.assert_close(
                    model(x[..., order], x_mark), model(x, x_mark)[..., order]
                )
            # A change of one variable still reaches the others.
            other = x.clone()
            other[..., 3] += torch.randn(96, dtype=torch.float64)
            change = (model(other, x_mark) - model(x, x_mark))[..., 7].abs().max()
            self.assertGreater(change, 1e-6, name)

    def test_the_size_does_not_depend_on_the_number_of_variables(self):
        for name, mixer in ARMS.items():
            small, large = (make(name, C, 96, 'variable_slots=64') for C in (1105, 7490))
            self.assertEqual(
                {k: v.shape for k, v in small.state_dict().items()},
                {k: v.shape for k, v in large.state_dict().items()},
            )
            self.assertTrue(all(isinstance(b.mixer.mixer, mixer) for b in small.variable_blocks))
            # The norm, the route and the gate of 3 layers; the plain model has 60 + 4 tokens.
            extra = 3 * (1024 + 513 * 64 + 513 * 512)
            self.assertEqual(count(small) - count(make(name, 60)), extra)

    def test_off_by_default(self):
        for name in ARMS:
            self.assertFalse(any(isinstance(m, Routed) for m in make(name).modules()))
            torch.testing.assert_close(
                make(name).state_dict(), make(name, 7, 96, 'variable_slots=0').state_dict()
            )

    def test_the_measurement_of_other_orders(self):
        class Windows:
            values = torch.randn(200, 11)

            def __len__(self):
                return 9

            def batch(self, i):
                window = torch.stack([self.values[j : j + 120] for j in i.tolist()])
                return window[:, :96], torch.zeros(len(i), 96, 4), window[:, 96:]

        for name, extra, blind in (
            ('TiF-V', (), False),
            ('TiF-V', ('variable_slots=8',), True),
            ('iTransformer', (), True),
        ):
            with torch.no_grad():
                out = orders(make(name, 11, 24, *extra).eval(), None, Windows(), 4, 'cpu')
            self.assertEqual(len(out), 8)
            self.assertEqual(out['original']['largest_change'], 0)
            check = self.assertLess if blind else self.assertGreater
            for order in list(out)[1:]:
                check(out[order]['largest_change'], 1e-4, (name, order))


if __name__ == '__main__':
    unittest.main()
