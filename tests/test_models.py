"""The models: interface, names, sizes, and the published formulas written out."""

import unittest

import torch

from layers.attention import CrossAttention, SelfAttention
from layers.backbone import TokenBatchNorm
from layers.fluxer import Fluxer, ImplicitKernel, LowRankKernel
from main import load_config
from models import MODELS, RENAMED, build_model, load_weights

# The models that share the blocks of layers/backbone.py.
SHELL = ['PatchTST', 'iTransformer', 'TiF-T', 'TiF-V', 'TiF-S', 'TiF-P']
SMALL = ['d_model=32', 'd_ff=32']


def make(model, C=7, pred_len=96, *overrides):
    """A model with its default configuration for C variables, always with the same weights."""
    cfg, _ = load_config(model, 'AirQuality', pred_len, overrides=overrides)
    cfg.num_variables = C
    torch.manual_seed(0)
    return build_model(cfg)


def count(module):
    """Number of parameters."""
    return sum(p.numel() for p in module.parameters())


class Interface(unittest.TestCase):
    def test_every_model_has_the_same_signature_and_no_unused_parameter(self):
        x, x_mark = torch.randn(2, 96, 7), torch.randint(0, 24, (2, 96, 4)).float()
        for name in MODELS:
            model = make(name, 7, 24, *SMALL)
            y = model(x, x_mark)
            self.assertEqual(y.shape, (2, 24, 7), name)
            y.pow(2).mean().backward()
            for key, p in model.named_parameters():
                self.assertTrue(p.grad is not None and p.grad.isfinite().all(), f'{name}: {key}')

    def test_the_parts_have_the_same_names_in_every_model(self):
        parts = {
            'embedding',
            'gate',
            'bottom',
            'extend',
            'norm',
            'head',
            'trend_head',
            'seasonal_head',
            'blocks',
            'time_blocks',
            'variable_blocks',
            'reduce_blocks',
            'restore_blocks',
        }
        inside = {
            'mixer',
            'time_mixer',
            'variable_mixer',
            'norm',
            'norm1',
            'norm2',
            'ffn',
            'queries',
        }
        for name in MODELS:
            keys = list(make(name, 7, 24, *SMALL).state_dict())
            self.assertLessEqual({k.split('.')[0] for k in keys}, parts, name)
            self.assertLessEqual(
                {k.split('.')[2] for k in keys if k.split('.')[0].endswith('blocks')}, inside, name
            )
            self.assertLessEqual(
                {k.split('.')[1] for k in keys if k.startswith('embedding')}, {'proj'}, name
            )

    def test_checkpoints_with_the_earlier_parameter_names(self):
        for name in MODELS:
            model, other = (make(name, 7, 24, *SMALL).eval() for _ in range(2))
            earlier = {}
            for key, value in model.state_dict().items():
                if name in ('DLinear', 'TSMixer', 'TimesNet', 'U-Cast'):
                    for old, new in RENAMED:
                        if name == 'TimesNet' or new not in ('.mixer.', '.convs.'):
                            key = key.replace(new, old)
                earlier[key] = value
            self.assertEqual(
                set(earlier) == set(model.state_dict()),
                name not in ('DLinear', 'TSMixer', 'TimesNet', 'U-Cast'),
                name,
            )
            for p in other.parameters():
                torch.nn.init.zeros_(p)
            load_weights(other, earlier)
            x, x_mark = torch.randn(2, 96, 7), torch.randn(2, 96, 4)
            self.assertTrue(torch.equal(model(x, x_mark), other(x, x_mark)), name)
            load_weights(other, model.state_dict())  # the names in use stay as they are

    def test_hosts_differ_only_in_the_mixer(self):
        def rest(model):
            return {k: v.shape for k, v in model.state_dict().items() if '.mixer.' not in k}

        self.assertEqual(rest(make('PatchTST', 7, 96, 'block_norm=layer')), rest(make('TiF-T')))
        self.assertEqual(rest(make('iTransformer')), rest(make('TiF-V')))

    def test_two_axis_models_are_made_of_the_layers_of_TiF_T_and_TiF_V(self):
        def shapes(model, *parts):
            return {k: v.shape for k, v in model.state_dict().items() if k.startswith(parts)}

        # 2 layers on each axis.
        time = make('TiF-T', 7, 96, 'time_layers=2', 'patch_len=24', 'stride=24', 'pad_end=0')
        variable = make('TiF-V', 7, 96, 'variable_layers=2')
        for name in ('TiF-S', 'TiF-P'):
            model = make(name)
            self.assertEqual(shapes(model, 'embedding', 'time_blocks', 'head'), shapes(time, ''))
            self.assertEqual(shapes(model, 'variable_blocks'), shapes(variable, 'variable_blocks'))
            self.assertEqual(
                count(model),
                count(time) + count(variable.variable_blocks) + 512 * (name == 'TiF-P'),
            )
            torch.testing.assert_close(model.embedding.position, time.embedding.position)
            self.assertEqual(
                (len(model.time_blocks), len(model.variable_blocks), model.calendar), (2, 2, True)
            )
            self.assertTrue(all(b.mixer.closure == 'causal' for b in model.time_blocks))
            self.assertTrue(all(b.mixer.closure == 'circular' for b in model.variable_blocks))

    def test_serial_and_parallel_wiring(self):
        x, x_mark = torch.randn(2, 96, 7), torch.zeros(2, 96, 4)
        for name in ('TiF-S', 'TiF-P'):
            # The forecast reads the calendar series.
            hour = make(name).eval()
            self.assertGreater((hour(x, x_mark + 1) - hour(x, x_mark)).abs().max().item(), 1e-3)
            model, seen = make(name, 7, 24, *SMALL).eval(), []
            model.head.register_forward_pre_hook(lambda _, args, seen=seen: seen.append(args[0]))
            model(x, x_mark)
            z = (x - x.mean(1, keepdim=True)) / torch.sqrt(
                x.var(1, keepdim=True, unbiased=False) + 1e-5
            )
            h = model.embedding(torch.cat([z, x_mark], -1).transpose(1, 2))
            # 7 variables + 4 calendar series, 4 patches without overlap or padding.
            self.assertEqual(h.shape, (2, 11, 4, 32))
            series = torch.cat([z, x_mark], -1).transpose(1, 2)
            patches = torch.stack([series[:, :, 24 * i : 24 * (i + 1)] for i in range(4)], 2)
            torch.testing.assert_close(
                h,
                patches @ model.embedding.proj.weight.T
                + model.embedding.proj.bias
                + model.embedding.position,
            )
            if name == 'TiF-S':
                joined = model.mix_variables(model.mix_time(h))
            else:
                joined = (model.mix_time(h) + model.mix_variables(h)) / 2  # gate at its start
            torch.testing.assert_close(seen[0], joined[:, :7].flatten(2))

    def test_two_axis_models_never_mix_backwards_in_time(self):
        for name in ('TiF-S', 'TiF-P'):
            model = make(name, 7, 24, *SMALL).double().eval()
            h = torch.randn(1, 11, 4, 32).double()
            later = h.clone()
            later[:, :, 2:] += torch.randn(2, 32).double()
            for mix in (
                lambda t, model=model: model.mix_variables(model.mix_time(t)),
                lambda t, model=model: model.mix_time(t) + model.mix_variables(t),
            ):
                change = (mix(later) - mix(h)).abs()
                self.assertLess(change[:, :, :2].max().item(), 1e-12)
                self.assertGreater(change[:, :, 2:].max().item(), 1e-3)

    def test_embedding_of_the_variable_models_is_a_plain_linear_layer(self):
        x = torch.randn(2, 7, 96)
        for name in ('iTransformer', 'TiF-V'):
            layer = make(name).eval().embedding
            self.assertIsNone(layer.position)
            torch.testing.assert_close(layer(x)[:, :, 0], x @ layer.proj.weight.T + layer.proj.bias)
        for name in ('PatchTST', 'TiF-T', 'TiF-S', 'TiF-P'):
            layer = make(name).eval().embedding
            self.assertEqual(layer.position.shape, (4 if name in ('TiF-S', 'TiF-P') else 12, 512))
            torch.testing.assert_close(
                layer(torch.zeros(1, 1, 96))[0, 0], layer.proj.bias + layer.position
            )

    def test_every_linear_layer_and_convolution_has_a_bias(self):
        for name in MODELS:
            for key, m in make(name, 7, 24, *SMALL).named_modules():
                if isinstance(m, torch.nn.Linear | torch.nn.Conv1d | torch.nn.Conv2d):
                    self.assertIsNotNone(m.bias, f'{name}: {key}')
        # The option turns off those of the embedding and of the fluxer projections.
        for name in SHELL:
            without = {
                k
                for k, m in make(name, 7, 96, 'bias=false').named_modules()
                if isinstance(m, torch.nn.Linear) and m.bias is None
            }
            self.assertEqual(
                without,
                {'embedding.proj'}
                | {
                    k
                    for k, m in make(name).named_modules()
                    if k.endswith(('proj_in', 'proj_out')) and name.startswith('TiF')
                },
            )

    def test_blocks_normalize_after_every_residual_sum(self):
        x = torch.randn(3, 5, 32)
        for name in ('PatchTST', 'TiF-T'):
            block = make(name, 7, 24, *SMALL).eval().time_blocks[0]
            h = block.norm1(x + block.mixer(x))
            torch.testing.assert_close(block(x), block.norm2(h + block.ffn(h)))

    def test_batch_norm_changes_nothing_but_the_norms(self):
        layer, batch = make('PatchTST', 7, 96, 'block_norm=layer'), make('PatchTST')  # the default
        self.assertEqual(count(layer), count(batch))
        weights = dict(layer.named_parameters())
        for key, p in batch.named_parameters():  # the same start of training
            torch.testing.assert_close(p, weights[key], rtol=0, atol=0)
        kinds = {type(n) for b in batch.time_blocks for n in (b.norm1, b.norm2)}
        self.assertEqual(kinds, {TokenBatchNorm})
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in batch.modules()))
        for name in SHELL[1:]:
            self.assertFalse(any(isinstance(m, TokenBatchNorm) for m in make(name).modules()), name)

    def test_batch_norm_is_that_of_the_published_model(self):
        ours, reference = TokenBatchNorm(16).double(), torch.nn.BatchNorm1d(16).double()
        for _ in range(3):
            x = 2 + 3 * torch.randn(10, 12, 16).double()
            torch.testing.assert_close(ours(x), reference(x.transpose(1, 2)).transpose(1, 2))
        ours.eval()
        reference.eval()
        torch.testing.assert_close(ours(x), reference(x.transpose(1, 2)).transpose(1, 2))
        self.assertEqual(ours.num_batches_tracked, 3)

    def test_dropout_inside_the_mixer_is_active_in_training_only(self):
        x = torch.randn(2, 6, 16)
        for layer in (
            Fluxer(16, closure='circular', dropout=0.5),
            SelfAttention(16, 4, dropout=0.5),
        ):
            self.assertGreater((layer(x) - layer(x)).abs().max().item(), 1e-3)
            layer.eval()
            torch.testing.assert_close(layer(x), layer(x))
        for name in SHELL:
            model = make(name, 7, 96, 'mixer_dropout=0.25')
            rates = {
                getattr(m.dropout, 'p', m.dropout)
                for m in model.modules()
                if isinstance(m, Fluxer | SelfAttention)
            }
            self.assertEqual(rates, {0.25}, name)

    def test_default_dropout_is_everywhere_but_inside_the_mixer(self):
        for name in SHELL:
            model = make(name)
            mixers = [m for m in model.modules() if isinstance(m, Fluxer | SelfAttention)]
            self.assertEqual({getattr(m.dropout, 'p', m.dropout) for m in mixers}, {0.0}, name)
            inside = {id(m) for mixer in mixers for m in mixer.modules()}
            outside = [
                m.p
                for m in model.modules()
                if isinstance(m, torch.nn.Dropout) and id(m) not in inside
            ]
            # One in the embedding, and per layer one after the mixer and two in the FFN.
            self.assertEqual(outside, [0.1] * (1 + 3 * len(mixers)), name)

    def test_schedule_is_a_cosine_from_the_full_rate(self):
        from experiments.runner import learning_rate, make_optimizer

        cfg, _ = load_config('TiF-V', 'AirQuality', 96)
        steps = make_optimizer(make('TiF-V'), cfg)
        self.assertEqual((type(steps), steps.defaults['weight_decay']), (torch.optim.Adam, 0.0))
        reference = torch.optim.lr_scheduler.CosineAnnealingLR(
            steps, T_max=cfg.epochs, eta_min=cfg.min_lr
        )
        self.assertEqual(learning_rate(cfg, 0), cfg.lr)
        for epoch in range(cfg.epochs):
            self.assertAlmostEqual(learning_rate(cfg, epoch), reference.get_last_lr()[0], 12)
            steps.step()
            reference.step()

    def test_parameter_counts(self):
        """Without a static kernel no model grows with the number of variables."""
        plain = {
            'PatchTST': 5_332_064,
            'TiF-T': 5_328_992,
            'iTransformer': 4_832_352,
            'TiF-V': 4_829_280,
            'TiF-S': 6_516_832,
            'TiF-P': 6_517_344,
        }
        fluxers = {'TiF-T': 3, 'TiF-V': 3, 'TiF-S': 4, 'TiF-P': 4}
        # With every bias: one vector in the embedding and four in every fluxer.
        expected = {name: n + 512 + 2048 * fluxers.get(name, 0) for name, n in plain.items()}
        for name in SHELL:
            extra = ['static_kernel=none'] if name in ('TiF-V', 'TiF-S', 'TiF-P') else []
            for C in (1105, 7490):
                self.assertEqual(count(make(name, C, 96, *extra)), expected[name], name)
                self.assertEqual(count(make(name, C, 96, 'bias=false', *extra)), plain[name], name)
        V, T = expected['TiF-V'], expected['TiF-T']
        for options, extra in (
            (['static_kernel=none', 'variable_skip=true'], 512),
            (['static_kernel=implicit'], 38_016),
            (['static_kernel=explicit'], 7494 * 512),
            ([], (7494 + 512) * 16),  # the default, rank 16
        ):
            self.assertEqual(count(make('TiF-V', 7490, 96, *options)), V + 3 * extra, options)
        # The number on record for the first version of the model.
        first = make('TiF-V', 1105, 12, 'static_kernel=explicit', 'bias=false')
        self.assertEqual(round(count(first) / 1e6, 4), 6.4896)
        for C in (1105, 7490):
            self.assertEqual(
                count(make('TiF-T', C, 96, 'time_static_kernel=explicit')), T + 3 * 12 * 512
            )
        for rank in (16, 64):
            model = make('TiF-V', 7490, 96, 'static_kernel=lowrank', f'kernel_rank={rank}')
            self.assertEqual(count(model), V + 3 * (7494 + 512) * rank)

    def test_dlinear_is_two_linear_maps_of_a_moving_average_and_the_rest(self):
        self.assertEqual(
            [count(make('DLinear', C, H)) for C, H in ((7, 12), (7490, 12), (7, 96))],
            [2_328, 2_328, 18_624],
        )
        model, x = make('DLinear', 7, 12), torch.randn(2, 96, 7)
        self.assertTrue(
            all((m.weight == 1 / 96).all() for m in (model.trend_head, model.seasonal_head))
        )
        for p in model.parameters():
            torch.nn.init.normal_(p)
        # The mean of the 25 steps around each step, with the ends repeated.
        steps = torch.arange(96)[:, None] + torch.arange(-12, 13)
        trend = x[:, steps.clamp(0, 95)].mean(2)
        expected = model.trend_head(trend.mT) + model.seasonal_head((x - trend).mT)
        torch.testing.assert_close(model(x), expected.mT, atol=1e-5, rtol=1e-5)

    def test_tsmixer_follows_the_published_model(self):
        L, H, D = 96, 12, 64
        published = ['d_ff=64', 'block_norm=batch', 'revin_affine=true']
        # Per block two norms with scale and shift for every step and variable, L -> L, C -> D -> C.
        for C in (7, 1105):
            block = 4 * L * C + (L + 1) * L + (C + 1) * D + (D + 1) * C
            size = 2 * block + 2 * C + (L + 1) * H
            self.assertEqual(count(make('TSMixer', C, H, *published)), size)
        model, x = make('TSMixer', 7, H, *published).eval(), torch.randn(3, L, 7) * 5 + 2

        def norm(m, h):
            m = m.norm
            z = (h.flatten(1) - m.running_mean) / (m.running_var + 1e-3).sqrt()
            return (z * m.weight + m.bias).view_as(h)

        def linear(m, h):
            return h @ m.weight.T + m.bias

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            for name, buffer in model.named_buffers():
                if 'running' in name:
                    buffer.uniform_(0.5, 2)
            mean = x.mean(1, keepdim=True)
            std = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            h = (x - mean) / std * model.scale + model.shift
            for b in model.blocks:
                h = h + linear(b.time_mixer[0], norm(b.norm1, h).mT).relu().mT
                z = linear(b.variable_mixer[0], norm(b.norm2, h)).relu()
                h = h + linear(b.variable_mixer[3], z)
            y = (linear(model.head, h.mT).mT - model.shift) / model.scale * std + mean
            torch.testing.assert_close(model(x), y, atol=1e-4, rtol=1e-4)

    def test_every_model_trains_on_a_batch_of_one_window(self):
        for name in MODELS:
            model = make(name, 7, 24, *SMALL).train()
            y = model(torch.randn(1, 96, 7), torch.zeros(1, 96, 4))
            y.pow(2).mean().backward()
            self.assertTrue(
                y.isfinite().all() and all(p.grad.isfinite().all() for p in model.parameters()),
                name,
            )
        norm = make('TSMixer', 7, 24, 'block_norm=batch').blocks[0].norm1.train()
        x = torch.randn(1, 96, 7)
        # The statistics are still those of the start, mean 0 and variance 1.
        torch.testing.assert_close(norm(x), x / 1.001**0.5)
        self.assertEqual(norm.norm.num_batches_tracked, 0)

    def test_tsmixer_layer_norm_is_over_the_whole_window(self):
        batch, layer = make('TSMixer', 7, 24, 'block_norm=batch'), make('TSMixer', 7, 24)  # default
        self.assertEqual(count(batch), count(layer))
        x = torch.randn(3, 96, 7) * 4 + 1
        mean, var = x.mean((1, 2), keepdim=True), x.var((1, 2), keepdim=True, unbiased=False)
        torch.testing.assert_close(layer.blocks[0].norm1(x), (x - mean) / (var + 1e-3).sqrt())

    def test_tsmixer_batch_norm_variants(self):
        x = torch.randn(8, 96, 7) * torch.arange(1, 8) + 2
        host = next(m for m in make('PatchTST').modules() if isinstance(m, TokenBatchNorm))
        model = make('TSMixer', 7, 24, 'block_norm=patchtst').train()
        norms = [n for b in model.blocks for n in (b.norm1, b.norm2)]
        for n in norms:
            self.assertIsInstance(n, TokenBatchNorm)
            self.assertEqual((n.eps, n.momentum, n.num_features), (host.eps, host.momentum, 96))
        mean, var = x.mean((0, 2), keepdim=True), x.var((0, 2), keepdim=True, unbiased=False)
        torch.testing.assert_close(norms[0](x), (x - mean) / (var + host.eps).sqrt())
        # In evaluation every variable is scaled alike, whether it moved in training or not.
        moved = torch.zeros(1, 96, 7)
        gain = norms[0].eval()(moved + 1) - norms[0](moved)
        torch.testing.assert_close(gain, gain[:, :, :1].expand_as(gain))
        floor = make('TSMixer', 7, 24, 'block_norm=batch', 'norm_eps=0.1').train().blocks[0].norm1
        mean, var = x.mean(0, keepdim=True), x.var(0, keepdim=True, unbiased=False)
        torch.testing.assert_close(floor(x), (x - mean) / (var + 0.1).sqrt())
        # A variable that never moved in training is amplified by 1 / sqrt(eps) at most.
        still = torch.zeros(1, 96, 7)
        floor.eval().norm.running_var.zero_()
        torch.testing.assert_close(
            floor(still + 1) - floor(still), torch.full_like(still, 0.1**-0.5)
        )

    def test_instance_normalization_of_tsmixer_has_no_parameters(self):
        x = torch.randn(3, 96, 7) * 4 + 1
        for norm in ('batch', 'layer', 'patchtst'):
            plain = make('TSMixer', 7, 24, f'block_norm={norm}').eval()
            affine = make('TSMixer', 7, 24, f'block_norm={norm}', 'revin_affine=true').eval()
            self.assertEqual(set(affine.state_dict()) - set(plain.state_dict()), {'scale', 'shift'})
            self.assertEqual(count(affine) - count(plain), 2 * 7)
            # The learned scale starts at 1 and the shift at 0.
            torch.testing.assert_close(plain(x), affine(x))

    def test_timesnet_parameter_count(self):
        # Embedding, extension in time, 2 blocks of 2 x 6 convolutions, norm, head.
        for C, H in ((7, 12), (7490, 96)):
            convolutions = 2 * 2 * (286 * 64**2 + 6 * 64)
            for calendar, channels in (('true', C + 4), ('false', C)):
                expected = 3 * channels * 64 + 97 * (96 + H) + convolutions + 2 * 64 + 65 * C
                small = ['d_model=64', 'd_ff=64', f'calendar={calendar}']
                self.assertEqual(count(make('TimesNet', C, H, *small, 'bias=false')), expected)
                self.assertEqual(count(make('TimesNet', C, H, *small)), expected + 64)
        convolutions = [
            m
            for m in make('TimesNet', 7, 12, 'd_model=64', 'd_ff=64').modules()
            if isinstance(m, torch.nn.Conv1d | torch.nn.Conv2d)
        ]
        self.assertEqual(len(convolutions), 1 + 2 * 12)
        self.assertTrue(all(m.bias is not None for m in convolutions))

    def test_timesnet_reads_the_calendar_like_iTransformer(self):
        x, x_mark, seen = torch.randn(2, 96, 7) * 3 + 1, torch.randn(2, 96, 4), {}
        for name in ('TimesNet', 'iTransformer', 'TiF-V'):
            model = make(name, 7, 24, *SMALL).eval()
            model.embedding.register_forward_pre_hook(
                lambda _, args, name=name: seen.update({name: args[0]})
            )
            other, y = model(x, x_mark + 1), model(x, x_mark)
            self.assertEqual(y.shape, (2, 24, 7))
            self.assertGreater((other - y).abs().max().item(), 1e-3)
        self.assertEqual(seen['TimesNet'].shape, (2, 11, 96))
        torch.testing.assert_close(seen['TimesNet'], seen['iTransformer'])
        torch.testing.assert_close(seen['TimesNet'], seen['TiF-V'])
        without = make('TimesNet', 7, 24, *SMALL, 'calendar=false').eval()
        torch.testing.assert_close(without(x, x_mark), without(x))

    def test_ucast_follows_the_published_model(self):
        # 4 attention layers of 4 linear maps and the bottom, 4 norms.
        for C, H, latents in ((1105, 12, 69 + 4), (7490, 96, 468 + 29)):
            self.assertEqual(
                count(make('U-Cast', C, H)),
                97 * 512 + latents * 512 + 17 * 513 * 512 + 4 * 1024 + 513 * H,
            )
        x, x_mark = torch.randn(3, 96, 40).double() * 3 + 1, torch.randn(3, 96, 4).double()
        model = make('U-Cast', 40, 12, *SMALL, 'reduction=4', 'dropout=0').double().train()

        def attend(m, q, tokens):
            weights = torch.softmax(m.proj_query(q) @ m.proj_key(tokens).mT / 32**0.5, -1)
            return m.proj_out(weights @ m.proj_value(tokens))

        def linear(m, h):
            return h @ m.weight.T + m.bias

        mean, std = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        levels = [linear(model.embedding.proj, ((x - mean) / std).mT)]
        for layer in model.reduce_blocks:
            levels.append(layer.norm(attend(layer.mixer, layer.queries, levels[-1])))
        self.assertEqual([level.shape[1] for level in levels], [40, 10, 2])
        h = linear(model.bottom, levels[2])
        for layer, level in zip(model.restore_blocks, (levels[1], levels[0])):
            h = layer.norm(attend(layer.mixer, level, h) + level)
        y = linear(model.head, (h + levels[0])[:, :40]).mT * std + mean
        torch.testing.assert_close(model(x, x_mark), y)
        penalty = 0
        for level in levels[1:]:
            z = level.permute(0, 2, 1).reshape(3 * 32, -1)
            z = (z - z.mean(0, keepdim=True)) / (z.std(0, keepdim=True) + 1e-3)
            covariance = z.T @ z / 95 + 1e-3 * torch.eye(z.shape[1]).double()
            penalty -= torch.linalg.slogdet(covariance)[1] / z.shape[1]
        torch.testing.assert_close(model.extra_loss, 0.01 * penalty / 2)
        self.assertGreater(model.extra_loss.item(), 0)
        torch.testing.assert_close(model.eval()(x, x_mark), model(x))  # no calendar
        self.assertIsNone(model.extra_loss)
        with_calendar = make('U-Cast', 40, 12, 'calendar=true').double().eval()
        change = (with_calendar(x, x_mark + 1) - with_calendar(x, x_mark)).abs()
        self.assertGreater(change.max().item(), 1e-3)

    def test_instance_normalization_of_the_baselines(self):
        x, x_mark = torch.randn(2, 96, 7), torch.randn(2, 96, 4)
        for name in ('TSMixer', 'TimesNet', 'U-Cast'):
            model = make(name, 7, 24, *SMALL).eval()
            torch.testing.assert_close(
                model(3 * x + 5, x_mark), 3 * model(x, x_mark) + 5, atol=1e-3, rtol=1e-3
            )

    def test_iTransformer_ignores_variable_order_and_TiF_V_does_not(self):
        x, x_mark, order = torch.randn(2, 96, 7), torch.zeros(2, 96, 4), torch.randperm(7)
        gap = {}
        for name in ('iTransformer', 'TiF-V'):
            model = make(name).eval()
            change = model(x[..., order], x_mark) - model(x, x_mark)[..., order]
            gap[name] = change.abs().max().item()
        self.assertLess(gap['iTransformer'], 1e-4)
        self.assertGreater(gap['TiF-V'], 1e-3)


class Mixers(unittest.TestCase):
    def test_attention_matches_the_textbook_formula(self):
        layer, x = SelfAttention(16, 4).double(), torch.randn(2, 5, 16).double()
        q, k, v = (t.view(2, 5, 4, 4).transpose(1, 2) for t in layer.proj_in(x).chunk(3, -1))
        y = torch.softmax(q @ k.transpose(-1, -2) / 2, -1) @ v
        torch.testing.assert_close(layer(x), layer.proj_out(y.transpose(1, 2).reshape(2, 5, 16)))
        whole = layer(x)
        layer.MAX_SEQUENCES = 1
        torch.testing.assert_close(layer(x), whole)

    def test_attention_over_other_tokens_matches_the_textbook_formula(self):
        layer = CrossAttention(16, 4).double()
        x, y = torch.randn(2, 3, 16).double(), torch.randn(2, 5, 16).double()
        q, k, v = (
            t.view(2, -1, 4, 4).transpose(1, 2)
            for t in (layer.proj_query(x), layer.proj_key(y), layer.proj_value(y))
        )
        out = torch.softmax(q @ k.transpose(-1, -2) / 2, -1) @ v
        torch.testing.assert_close(
            layer(x, y), layer.proj_out(out.transpose(1, 2).reshape(2, 3, 16))
        )

    def test_attention_calls_stay_below_the_limit_of_the_kernel(self):
        layer = SelfAttention(512, 8)
        self.assertEqual(layer.sequences_per_call(12), 65535)
        # Temp, Solar and Traffic-CA with batch 32.
        for variables, calls in ((3774, 1), (5162, 2), (7490, 4)):
            size = layer.sequences_per_call(variables + 4)
            self.assertLess(size * 8 * (variables + 4) ** 2, 2**32)
            self.assertEqual(-(-32 // size), calls)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs a GPU')
    def test_attention_dropout_is_the_same_in_backward_at_the_size_of_traffic(self):
        # For a fixed mask the output is linear in the value weights W, so <W, dL/dW> = <y, y> for
        # the loss L = <y, y.detach()>.
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False  # a training test in the same process leaves it on
        torch.manual_seed(0)
        layer, d = SelfAttention(64, 8, dropout=0.1).cuda(), 64
        with torch.no_grad():
            layer.proj_in.bias[2 * d :] = 0
            layer.proj_out.bias.zero_()
        x, errors = torch.randn(32, 7494, d, device='cuda'), []
        # As used, and everything in one call.
        for limit in (SelfAttention.MAX_WEIGHTS, 2**60):
            layer.MAX_WEIGHTS = limit
            layer.zero_grad()
            y = layer(x)
            (y * y.detach()).sum().backward()
            W = layer.proj_in
            values = (W.weight[2 * d :].double() * W.weight.grad[2 * d :].double()).sum()
            total = (y.detach().double() ** 2).sum()
            errors.append(abs(values / total - 1).item())
        print(
            f'attention dropout, mismatch of backward: {errors[0]:.1e} split, '
            f'{errors[1]:.1e} in one call'
        )
        self.assertLess(errors[0], 1e-5)

    def test_causal_sum_equals_the_padded_fft(self):
        for N in (1, 4, 12):
            layer = Fluxer(8, closure='causal')
            q, k = torch.randn(3, N, 8).double(), torch.randn(3, N, 8).double()
            torch.testing.assert_close(layer.causal_sum(q, k), layer.convolve(q, k))

    def test_fluxer_matches_the_explicit_matrix(self):
        N, D = 6, 8
        x = torch.randn(2, N, D).double()
        offset = (torch.arange(N)[:, None] - torch.arange(N)) % N
        lower = torch.ones(N, N).tril().double()
        for closure in ('causal', 'circular'):
            layer = Fluxer(D, closure, static='explicit', num_tokens=N).double()
            q, k, v = torch.nn.functional.silu(layer.proj_in(x)).chunk(3, -1)
            K = (k + layer.static_kernel(N))[:, offset]  # [B, t, s, D]
            if closure == 'causal':
                K = K * lower[..., None] / 2**0.5
            y = torch.einsum('btsd,bsd->btd', K, q) / N**0.5
            torch.testing.assert_close(layer(x), layer.proj_out(layer.norm(y * v)))

    def test_skip_is_a_constant_on_the_kernel_spectrum(self):
        N, D = 6, 8
        x = torch.randn(2, N, D).double()
        for closure in ('causal', 'circular'):
            n = 2 * N if closure == 'causal' else N
            layer = Fluxer(D, closure, skip=True).double()
            with torch.no_grad():
                layer.skip.copy_(torch.randn(D))
            q, k, v = torch.nn.functional.silu(layer.proj_in(x)).chunk(3, -1)
            Q, K = (torch.fft.rfft(t, n=n, dim=1, norm='ortho') for t in (q, k))
            y = torch.fft.irfft(Q * (K + layer.skip), n=n, dim=1, norm='ortho')[:, :N]
            torch.testing.assert_close(layer(x), layer.proj_out(layer.norm(y * v)))

    def test_causal_mixers_never_read_later_tokens(self):
        x = torch.randn(1, 12, 16).double()
        later = x.clone()
        later[:, 7:] += 1
        for layer in (
            Fluxer(16, closure='causal'),
            Fluxer(16, closure='causal', skip=True),
            SelfAttention(16, 4, causal=True),
        ):
            change = (layer.double()(later) - layer(x)).abs()
            self.assertLess(change[:, :7].max().item(), 1e-12)
            self.assertGreater(change[:, 7:].max().item(), 1e-3)
        for layer in (Fluxer(16, closure='circular'), SelfAttention(16, 4)):
            self.assertGreater((layer.double()(later) - layer(x)).abs()[:, :7].max().item(), 1e-3)

    def test_the_time_layers_of_TiF_T_are_causal(self):
        for block in make('TiF-T').time_blocks:
            self.assertIsNone(block.mixer.skip)
            self.assertIsNone(block.mixer.static_kernel)
        for change in ('time_skip=true', 'time_static_kernel=explicit', 'time_static_kernel=none'):
            model = make('TiF-T', 7, 96, change).double().eval()
            for block in model.time_blocks if 'explicit' in change else ():
                self.assertEqual(block.mixer.static_kernel.weight.shape, (1, 12, 512))
                # Far larger than at the start of training.
                torch.nn.init.normal_(block.mixer.static_kernel.weight)
            h = torch.randn(1, 3, 12, 512).double()
            later = h.clone()
            later[:, :, 7:] += torch.randn(5, 512).double()
            change = (model.mix_time(later) - model.mix_time(h)).abs()
            self.assertLess(change[:, :, :7].max().item(), 1e-12)
            self.assertGreater(change[:, :, 7:].max().item(), 1e-3)

    def test_lowrank_kernel_is_an_explicit_kernel_of_that_rank(self):
        N, D, rank = 40, 32, 4
        x = torch.randn(2, N, D).double()
        low, full = (
            Fluxer(D, 'circular', static=s, num_tokens=N, kernel_rank=rank, skip=True).double()
            for s in ('lowrank', 'explicit')
        )
        B = low.static_kernel(N)
        self.assertEqual((B.shape, torch.linalg.matrix_rank(B[0]).item()), ((1, N, D), rank))
        state = {k: v for k, v in low.state_dict().items() if 'static_kernel' not in k}
        full.load_state_dict({**state, 'static_kernel.weight': B})
        torch.testing.assert_close(low(x), full(x))
        low(x).pow(2).sum().backward()
        self.assertTrue(all(p.grad.abs().max() > 0 for p in low.static_kernel.parameters()))
        kernel = LowRankKernel(7494, 512)
        for factor in (kernel.U, kernel.V):
            self.assertAlmostEqual(factor.std().item(), 0.02, places=3)

    def test_implicit_kernel_size_scale_and_periodicity(self):
        kernel = ImplicitKernel(512).double()
        self.assertEqual(count(kernel), 38_016)
        for N in (1109, 7494):
            self.assertAlmostEqual(kernel(N).pow(2).mean().sqrt().item(), 0.02, places=4)
        # It is a function of r / N only.
        torch.testing.assert_close(kernel(200)[:, ::2], kernel(100))
        # step[0] closes the circle.
        step = (kernel(1000)[0] - kernel(1000)[0].roll(1, 0)).abs()
        self.assertLess(step[0].max().item(), 1.5 * step[1:].max().item())


if __name__ == '__main__':
    unittest.main()
