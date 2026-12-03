import unittest
from types import SimpleNamespace

from .outer_corner_guard import OuterCornerGuard


class OuterCornerGuardTests(unittest.TestCase):
    def check(self, guard, t, lap="ccw", reverse=False, age=0.1, xy=(80, 72), ff=None):
        sign = 1 if lap == "cw" else -1
        wheels = [0.6, 0.3] if (sign == 1) != reverse else [0.3, 0.6]
        diag = dict(corner=1, k_ff=sign * 0.04 if ff is None else ff, k_mapf=sign * 0.04, obs_age=age, sxy=1)
        return guard.correct(t, lap, xy, diag, 1, wheels, wheels)

    def test_requires_established_turn_then_sustained_reversal_in_either_direction(self):
        for lap in ("cw", "ccw"):
            with self.subTest(lap=lap):
                guard = OuterCornerGuard(SimpleNamespace(mix=lambda mean, k, top: ([0.6, 0.3] if k > 0 else [0.3, 0.6], None)))
                for i in range(10):
                    self.assertFalse(self.check(guard, i / 10, lap=lap, reverse=True)[1])
                for i in range(10, 16):
                    original, changed = self.check(guard, i / 10, lap=lap)
                    self.assertFalse(changed)
                self.assertFalse(self.check(guard, 1.6, lap=lap, reverse=True)[1])
                self.assertFalse(self.check(guard, 1.7, lap=lap, reverse=True)[1])
                self.assertEqual(self.check(guard, 1.8, lap=lap, reverse=True), (original, True))
                self.assertFalse(self.check(guard, 1.9, lap=lap)[1])

    def test_untrusted_or_interrupted_corner_disarms_guard(self):
        for invalid in (dict(age=1.1), dict(xy=(0, 0)), dict(ff=0.04), dict(lap="cw")):
            with self.subTest(invalid=invalid):
                guard = OuterCornerGuard(None)
                for i in range(7):
                    self.check(guard, i / 10)
                self.check(guard, .7, **invalid)
                for i in range(8, 14):
                    self.assertFalse(self.check(guard, i / 10, reverse=True)[1])
