"""The worker of the shared pool (scripts/pool.py): when it stops a run that leaves the GPU idle."""

import os
import subprocess
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('TIF_CODE', ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import pool  # noqa: E402


class TestWait(unittest.TestCase):
    def wait(self, seconds, idle_limit, start_limit, use):
        """Outcome and duration of a run of `seconds`; use(t) is the GPU load after t seconds."""
        start = time.time()
        child = subprocess.Popen(['sleep', str(seconds)])
        with mock.patch.object(pool, 'gpu_utilization', lambda: use(time.time() - start)):
            code, idle = pool.wait(child, idle_limit, start_limit, None)
        return code, idle, time.time() - start

    def test_a_slow_start_is_not_an_idle_run(self):
        self.assertEqual(self.wait(3, 1, 5, lambda t: 0)[:2], (0, False))

    def test_a_start_beyond_its_limit_is_stopped(self):
        code, idle, t = self.wait(20, 1, 3, lambda t: 0)
        self.assertEqual((code, idle), (-9, True))
        self.assertTrue(3 <= t < 5, t)

    def test_after_the_start_the_idle_limit_counts(self):
        code, idle, t = self.wait(20, 1, 2, lambda t: 90 if t < 4 else 0)
        self.assertEqual((code, idle), (-9, True))
        self.assertTrue(4.5 <= t < 7, t)  # the load is read every tenth of a second

    def test_no_reading_of_the_gpu_is_not_idle(self):
        self.assertEqual(self.wait(3, 1, 1, lambda t: None)[:2], (0, False))


if __name__ == '__main__':
    unittest.main()
