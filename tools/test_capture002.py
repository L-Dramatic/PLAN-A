import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from capture002 import switches, read_idx


class TestCapture002(unittest.TestCase):
    def test_train_test_switches(self):
        for arm, expected in (("OO", (False, False)), ("SO", (True, False)),
                              ("OS", (False, True)), ("SS", (True, True)),
                              ("repeat", (False, False))):
            self.assertEqual(switches(arm), expected)
        with self.assertRaises(ValueError):
            switches("XX")

    def test_idx_selected_rows_only(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "synthetic"
            p.write_bytes(np.array([2049, 5], dtype=">u4").tobytes() + bytes([9, 1, 9, 2, 9]))
            self.assertEqual(read_idx(p, np.array([1, 3]), (2049, 5), ()).tolist(), [1, 2])
            with self.assertRaises(ValueError):
                read_idx(p, np.array([1, 3]), (2049, 6), ())
