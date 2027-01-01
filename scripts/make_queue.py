"""Print the queue of all experiments of the paper, in the order in which they run.

    python scripts/make_queue.py > manifests/queue.txt

Seed 42 comes first, then every run again with seeds 43 and 44 at the learning rate that its cell
has with seed 42. Within a seed the main table comes before the ablations: the small datasets, the
large ones, and the remaining baselines.

Main table. Options that define a model are written out in every line even where they are the
default, so the name of a run says what it is.

    TiF-V, TiF-S, TiF-P   Low-rank static kernel of rank 16. TiF-S and TiF-P cut the window into 4
                          patches of 24 steps without overlap.
    TiF-T                 Dynamic kernel only.
    PatchTST              BatchNorm, as published.
    TSMixer               Width 64, 2 layers, and the LayerNorm of the published code. Its default,
                          a BatchNorm with a mean and variance per time step and variable, fails on
                          Wind at every learning rate (test MSE up to 233): two sites never move
                          during training, their stored variance goes to zero, and the input is
                          amplified up to 32 times once they move in the test period. The instance
                          norm has no learned scale and shift, as in all other models.
    TimesNet              Width 64, 2 layers, calendar features as in iTransformer and TiF-V. Result
                          files made with an earlier name of the option say embedding_bias=True
                          instead of bias=True.
    U-Cast                Width 512, 2 layers, regularizer with weight 0.01 on every dataset. No
                          calendar, as published.

Every linear layer and convolution of every model has a bias.

Ablations. The closure of the variable axis is studied on Atec, Wind and Solar, that of the time
axis on Air Quality, Atec and Wind, whose models cost the most; the datasets were chosen by their
number of variables before any of these runs. TiF-V without its dynamic kernel runs on all seven.
With 64 routed slots instead of the variables TiF-V is blind to their order (layers/routing.py);
iTransformer over the same slots shows what the fluxer adds there.
"""

SMALL = ['AirQuality', 'Atec', 'Wind', 'Temp', 'Meter']
LARGE = ['Traffic-CA', 'Solar']
HORIZONS = (96, 48, 24, 12)
BIAS = ' bias=true'
KERNELS = {
    'TiF-V explicit': BIAS + ' static_kernel=explicit',
    'TiF-V lowrank': BIAS + ' static_kernel=lowrank',
    'TiF-V none': BIAS + ' static_kernel=none',
}
TIME_KERNELS = {'TiF-T': BIAS + ' time_static_kernel=none'}
TWO_AXES = dict.fromkeys(
    ['TiF-S', 'TiF-P'], BIAS + ' static_kernel=lowrank patch_len=24 stride=24 pad_end=0'
)
OPTIONS = {
    **KERNELS,
    **TIME_KERNELS,
    **TWO_AXES,
    'PatchTST': BIAS + ' block_norm=batch',
    'iTransformer': BIAS,
    'TiF-V': BIAS,
    'TSMixer': ' block_norm=layer d_ff=64 revin_affine=false',
    'TimesNet': BIAS + ' calendar=true d_model=64 d_ff=64',
}
MAIN = ['TiF-V lowrank', 'iTransformer', 'TiF-T', 'PatchTST']
# One rule for the learning rate of every model: 1e-3, the default of configs/train.yaml. A run
# whose
# first epoch is unusable goes to 5e-4 and, if that fails too, to 1e-4. Unusable means that the
# validation MSE after epoch 1 is more than twice the median of the other models in the cell. A run
# that gets worse only later keeps its best validation checkpoint. Validation MSE after epoch 1 over
# that median in the cells below:
#
#   iTransformer, Solar         1e-3: 9.5, 10.5, 4.5 and 3.5 for H = 12, 24, 48 and 96.
#                               5e-4: 1.0, 3.9, 1.1 and 1.8, so H = 24 went on to 1e-4.
#   PatchTST, Traffic-CA, 48    1e-3: 11.4.
#   U-Cast, Traffic-CA, 12      1e-3: 2.0 and 2.4 in these two cells. On Solar 5e-4 still gave 2.3,
#   U-Cast, Solar, 96           but the error then fell to less than half, so it stayed.
LOWER_RATES = {
    ('U-Cast', 'Solar', 96): 0.0005,
    ('U-Cast', 'Traffic-CA', 12): 0.0005,
    ('PatchTST', 'Traffic-CA', 48): 0.0005,
    **{('iTransformer', 'Solar', h): 0.0005 for h in HORIZONS},
    ('iTransformer', 'Solar', 24): 0.0001,
}

# Forward passes per step that keep batch 32 within 80 GB (experiments/preflight.py).
ACCUM = {
    'PatchTST': {'Meter': 2, 'Wind': 2, 'Temp': 2, 'Traffic-CA': 4, 'Solar': 4},
    'TiF-T': {'Atec': 2, 'Meter': 4, 'Wind': 4, 'Temp': 4, 'Traffic-CA': 8, 'Solar': 8},
    **dict.fromkeys(TWO_AXES, {'Wind': 2, 'Temp': 2, 'Traffic-CA': 4, 'Solar': 2}),
}


def task(model, dataset, horizon, seed=42):
    """Arguments of main.py for one run; `model` is a key of OPTIONS or the plain name."""
    accum = ACCUM.get(model.split()[0], {}).get(dataset, 1)
    rate = LOWER_RATES.get((model, dataset, horizon))
    return (
        f'--model {model.split()[0]} --dataset {dataset} --pred_len {horizon} --seed {seed}'
        + (f' --accum_steps {accum}' if accum > 1 else '')
        + OPTIONS.get(model, '')
        + (f' lr={rate}' if rate else '')
    )


def grid(models, datasets, seed):
    """Lines of all horizons for these models and datasets."""
    return [task(m, d, h, seed) for d in datasets for m in models for h in HORIZONS]


VARIABLE_AXIS, TIME_AXIS = ['Atec', 'Wind', 'Solar'], ['AirQuality', 'Atec', 'Wind']
EVERY = ' every_position=true stride=16 pad_end=0'


def with_options(model, datasets, horizons, *options):
    """Lines for one arm of an ablation."""
    return [task(model, d, h) + ''.join(options) for d in datasets for h in horizons]


def ablations():
    """[(title, lines)] of what the paper claims about the two kernels and the closure of each axis.

    The causal attention has the LayerNorm of TiF-T: a BatchNorm over the tokens would mix the
    positions.
    """
    V, T = 'TiF-V', 'TiF-T'
    return [
        (
            'without the dynamic kernel',
            with_options(
                V,
                VARIABLE_AXIS + ['AirQuality', 'Meter', 'Temp', 'Traffic-CA'],
                HORIZONS,
                ' dynamic_kernel=false static_kernel=lowrank',
            ),
        ),
        (
            'closure of the variable axis, without calendar tokens',
            sum(
                (
                    with_options(
                        V,
                        VARIABLE_AXIS,
                        HORIZONS,
                        f' calendar=false static_kernel=lowrank variable_closure={c}',
                    )
                    for c in ('circular', 'causal', 'symmetric')
                ),
                [],
            ),
        ),
        (
            'one model for every history, H = 96',
            with_options(T, TIME_AXIS, [96], EVERY)
            + with_options(T, TIME_AXIS, [96], EVERY, ' time_closure=circular')
            + [
                line.replace('block_norm=batch', 'block_norm=layer')
                for line in with_options('PatchTST', TIME_AXIS, [96], EVERY, ' causal=true')
            ],
        ),
        (
            'one model per history, H = 96',
            [
                task(T, d, 96) + f' seq_len={length}'
                for d in TIME_AXIS
                for length in (16, 32, 48, 64, 80)
            ],
        ),
        (
            'closure of the time axis under the flattened head',
            with_options(T, TIME_AXIS, HORIZONS, ' time_closure=circular'),
        ),
        (
            'other orders of the variables, H = 96',
            [
                task('TiF-V lowrank', d, 96) + f' var_permute={p}'
                for d in VARIABLE_AXIS
                for p in (1, 2, 3)
            ]
            + [
                task('iTransformer', d, 96) + f' var_permute={p}'
                for d in ('Atec', 'Wind')
                for p in (1, 2, 3)
            ],
        ),
        (
            '64 routed slots on the variable axis, blind to the order of the variables',
            with_options(V, VARIABLE_AXIS, HORIZONS, ' static_kernel=lowrank variable_slots=64')
            # At 1e-3 like every run, also on Solar.
            + [
                f'--model iTransformer --dataset {d} --pred_len 96 --seed 42{BIAS}'
                ' variable_slots=64'
                for d in VARIABLE_AXIS
            ],
        ),
    ]


def main():
    """Print the sections of the queue; a line that is there already is not repeated."""
    seen = {}

    def section(title, tasks):
        print(f'# {title}')
        for line in tasks:
            if line not in seen:
                seen[line] = True
                print(line)
        print()

    section('Seed 42: small datasets, main table', grid(MAIN, SMALL, 42))
    section('Seed 42: small datasets, two-axis models', grid(TWO_AXES, SMALL, 42))
    section('Seed 42: large datasets, TiF-V', grid(['TiF-V lowrank'], ['Solar', 'Traffic-CA'], 42))
    section('Seed 42: large datasets, iTransformer', grid(['iTransformer'], LARGE, 42))
    section('Seed 42: large datasets, other models of the main table', grid(MAIN, LARGE, 42))
    section('Seed 42: large datasets, two-axis models', grid(TWO_AXES, LARGE, 42))
    section('Seed 42: DLinear', grid(['DLinear'], LARGE[::-1] + SMALL, 42))
    section('Seed 42: TSMixer', grid(['TSMixer'], LARGE[::-1] + SMALL, 42))
    section('Seed 42: TimesNet', grid(['TimesNet'], LARGE[::-1] + SMALL, 42))
    section('Seed 42: U-Cast', grid(['U-Cast'], LARGE[::-1] + SMALL, 42))
    for title, lines in ablations():
        section(f'Seed 42, ablation: {title}', lines)
    first = list(seen)
    for seed in (43, 44):
        section(
            f'Seed {seed}: all runs again',
            [line.replace('--seed 42', f'--seed {seed}') for line in first],
        )


if __name__ == '__main__':
    main()
