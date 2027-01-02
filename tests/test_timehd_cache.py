"""Cache conversion preserves wide-frame values, order, dates and column filtering."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from dataset import timehd


class TimeHDCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patch = mock.patch.object(timehd, 'ROOT', str(self.root))
        patch.start()
        self.addCleanup(patch.stop)

    def test_wide_conversion_does_not_select_all_value_columns(self):
        rows, cols = 64, 513
        rng = np.random.default_rng(17)
        data = rng.normal(size=(rows, cols))
        data[1, 2] = np.nan
        data[2, 3] = np.inf
        data[3, 4] = -0.0
        names = [f'v{i}' for i in range(cols)]
        frame = pd.DataFrame(data, columns=names)
        frame['v5'] = np.arange(rows, dtype=np.int64) + 2**53
        frame.insert(7, 'Unnamed: 0', rng.normal(size=rows))
        frame.insert(1, ' ', np.arange(rows))
        frame['date'] = pd.date_range('2020-02-28', periods=rows, freq='h')
        source = self.root / 'china_air_quality.csv'
        frame.to_csv(source, index=False)

        parsed = pd.read_csv(source)
        expected = parsed[names].to_numpy(dtype=np.float32)
        selected = []
        getitem = pd.DataFrame.__getitem__

        def track(frame, key):
            if isinstance(key, list) and key and all(k in names for k in key):
                selected.append(len(key))
            return getitem(frame, key)

        with mock.patch.object(pd.DataFrame, '__getitem__', track):
            timehd.build_cache('AirQuality')
        self.assertFalse(selected)
        values_path, stamp_path = timehd.cache_paths('AirQuality')
        actual = np.load(values_path)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.f_contiguous)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        np.testing.assert_array_equal(timehd.read_npy(values_path, readers=2, chunk=4096), actual)
        dates = pd.to_datetime(parsed['date'])
        stamps = np.stack([dates.dt.month, dates.dt.day, dates.dt.weekday, dates.dt.hour], axis=1)
        np.testing.assert_array_equal(np.load(stamp_path), stamps.astype(np.float32))

    def test_solar_cli_preserves_calendar_and_ignores_index(self):
        source = self.root / 'nrel_solar_power.csv'
        source.write_text('date,Unnamed: 0,v1,v2\n20/02/29 23:00,0,1,2.5\n20/03/01 00:00,1,3,4.5\n')
        subprocess.run(
            [sys.executable, '-m', 'dataset.timehd', 'Solar'],
            env={**os.environ, 'TIMEHD_ROOT': str(self.root)},
            check=True,
        )
        values_path, stamp_path = timehd.cache_paths('Solar')
        np.testing.assert_array_equal(np.load(values_path), [[1, 2.5], [3, 4.5]])
        np.testing.assert_array_equal(np.load(stamp_path), [[2, 29, 5, 23], [3, 1, 6, 0]])

    def test_bad_dates_do_not_write_cache(self):
        (self.root / 'china_air_quality.csv').write_text('date,v\n2020-01-02,2\n2020-01-01,3\n')
        with self.assertRaisesRegex(ValueError, 'dates are missing or not increasing'):
            timehd.build_cache('AirQuality')
        self.assertFalse(Path(timehd.cache_paths('AirQuality')[0]).exists())

    def test_no_variables_produces_empty_float_cache(self):
        (self.root / 'china_air_quality.csv').write_text('date,Unnamed: 0\n2020-01-01,2\n')
        timehd.build_cache('AirQuality')
        actual = np.load(timehd.cache_paths('AirQuality')[0])
        self.assertEqual(actual.shape, (1, 0))
        self.assertEqual(actual.dtype, np.float32)
