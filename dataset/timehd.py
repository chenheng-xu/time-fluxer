"""Time-HD data: chronological 70/10/20 split, z-scored with training statistics.

    python -m dataset.timehd Solar [<dataset> ...]

parses each csv once into `cache/<stem>.npy` ([T, C] values) and `cache/<stem>_stamp.npy` ([T, 4]
month, day, weekday, hour) in the folder TIMEHD_ROOT.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.environ.get('TIMEHD_ROOT', './data/TimeHD')

# Name -> (csv, stem of the cache, suffix of the stamps, date format).
# The Solar csv writes yy/mm/dd, which pandas would read as mm/dd/yy without the format. The suffix
# keeps its stamps apart from caches built without it.
DATASETS = {
    'AirQuality': ('china_air_quality.csv', 'Air_Quality', '', None),
    'Atec': ('atec.csv', 'Atec', '', None),
    'Meter': ('smart_meters_in_london.csv', 'Meter', '', None),
    'Temp': ('global_temp.csv', 'Temp', '', None),
    'Wind': ('global_wind.csv', 'Wind', '', None),
    'Solar': ('nrel_solar_power.csv', 'Solar', '_v2', '%y/%m/%d %H:%M'),
    'Traffic-CA': ('largest_ca.csv', 'Traffic-CA', '', None),
}


def cache_paths(name):
    """Files with the values and the stamps of a dataset."""
    _, stem, suffix, _ = DATASETS[name]
    folder = os.path.join(ROOT, 'cache')
    return os.path.join(folder, f'{stem}.npy'), os.path.join(folder, f'{stem}_stamp{suffix}.npy')


def build_cache(name):
    """Parse the csv of a dataset into its two cache files."""
    import pandas as pd

    csv, _, _, date_format = DATASETS[name]
    values_path, stamp_path = cache_paths(name)
    frame = pd.read_csv(os.path.join(ROOT, csv))
    dates = pd.to_datetime(frame['date'], format=date_format, errors='coerce')
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError(f'{name}: dates are missing or not increasing, check the date format')
    # Traffic-CA has an unnamed index column, which is not a variable.
    # The frame is local: remove the few metadata columns instead of selecting (and copying)
    # thousands of value columns before converting them to float32.
    for column in list(frame.columns):
        if column.strip() in ('', 'date') or column.startswith('Unnamed:'):
            del frame[column]
    os.makedirs(os.path.dirname(values_path), exist_ok=True)
    np.save(values_path, frame.to_numpy(dtype=np.float32))
    np.save(
        stamp_path,
        np.stack([dates.dt.month, dates.dt.day, dates.dt.weekday, dates.dt.hour], axis=1).astype(
            np.float32
        ),
    )


def read_npy(path, readers=32, chunk=1 << 24):
    """Like np.load, with parallel reads.

    A single stream from the cluster file system runs at a few MB/s, which would leave the GPU idle
    for minutes at the start of every run.
    """
    mapped = np.load(path, mmap_mode='r')
    array = np.empty_like(mapped, subok=False)
    target = memoryview(array.ravel(order='K')).cast('B')

    def read(start):
        with open(path, 'rb') as f:
            f.seek(mapped.offset + start)
            return f.readinto(target[start : start + chunk])

    with ThreadPoolExecutor(readers) as pool:
        if sum(pool.map(read, range(0, array.nbytes, chunk))) != array.nbytes:
            raise EOFError(f'{path} is truncated')
    return array


class Windows:
    """All windows of one split, served from memory as batches of start indices.

    The whole array sits on the training device (2.2 GB for the largest dataset), so there are no
    loader processes and the GPU never waits for input.
    """

    def __init__(self, values, stamps, seq_len, pred_len):
        import torch

        self.values, self.stamps = values, stamps
        self.seq_len = seq_len
        self.length = len(values) - seq_len - pred_len + 1
        if self.length < 1:
            raise ValueError(
                f'a split of {len(values)} steps is shorter than {seq_len} + {pred_len}'
            )
        self.x_steps = torch.arange(seq_len, device=values.device)
        self.y_steps = torch.arange(seq_len, seq_len + pred_len, device=values.device)

    def __len__(self):
        return self.length

    def batch(self, index):
        """Input [B, L, C], calendar features [B, L, 4] and target [B, H, C] of some windows."""
        start = index.to(self.values.device)[:, None]
        steps = start + self.x_steps
        return self.values[steps], self.stamps[steps], self.values[start + self.y_steps]


def load_splits(name, seq_len, pred_len, device, var_permute=0):
    """Training, validation and test windows of a dataset.

    Validation and test inputs may reach back `seq_len` steps into the previous split; their targets
    never do. `var_permute` relabels the variables with that seed.
    """
    import torch

    values_path, stamp_path = cache_paths(name)
    if not (os.path.exists(values_path) and os.path.exists(stamp_path)):
        raise FileNotFoundError(f'no cache for {name}; run: python -m dataset.timehd {name}')
    values, stamps = read_npy(values_path), np.load(stamp_path)
    if var_permute:
        values = values[:, np.random.default_rng(var_permute).permutation(values.shape[1])]

    total = len(values)
    num_train, num_test = int(total * 0.7), int(total * 0.2)
    mean = values[:num_train].mean(axis=0, keepdims=True)
    std = values[:num_train].std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    values = torch.from_numpy((values - mean) / std).to(device).contiguous()
    stamps = torch.from_numpy(stamps).to(device)

    bounds = [
        (0, num_train),
        (num_train - seq_len, total - num_test),
        (total - num_test - seq_len, total),
    ]
    return [Windows(values[a:b], stamps[a:b], seq_len, pred_len) for a, b in bounds]


if __name__ == '__main__':
    for dataset_name in sys.argv[1:]:
        build_cache(dataset_name)
