from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from driver import keep_windows


class TestWindows(TestCase):
    def test_rest_windows_keep_pixel_columns_aligned(self):
        spec = SimpleNamespace(wave_obs=[2 * i for i in range(1, 7)], fluxes=list(range(6)),
                               errors=list(range(1, 7)), mask=[i % 2 == 0 for i in range(6)])
        cfg = SimpleNamespace(spectroscopy=spec, observation=SimpleNamespace(redshift=1), validate=Mock())
        keep_windows(cfg, [[2, 3], [5, 6]])
        self.assertEqual(spec.wave_obs, [4, 6, 10, 12])
        self.assertEqual(spec.fluxes, [1, 2, 4, 5])
        self.assertEqual(spec.errors, [2, 3, 5, 6])
        self.assertEqual(spec.mask, [False, True, True, False])
        cfg.validate.assert_called_once_with()
