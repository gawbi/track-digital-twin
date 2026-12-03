import math
import unittest

from .return_stop import ReturnStop


class ReturnStopTest(unittest.TestCase):
    def setUp(self):
        self.stop = ReturnStop(((-10, 10), (-15, 15), 0), front_cm=14.5, rear_cm=10)
        self.t = 0

    def frame(self, x=0, yaw=0, speed=10, age=0.1, sxy=1, dt=0.1, y=0):
        self.t += dt
        info = dict(est=(x, y, yaw), sxy=sxy, obs_age=age)
        return self.stop.sample(self.t, info, speed)

    def travel(self, **kwargs):
        for _ in range(320):
            self.assertFalse(self.frame(**kwargs))

    def test_staying_at_start_cannot_finish(self):
        self.travel()

    def test_finish_at_body_center_in_both_directions(self):
        for yaw, direction in [(0, 1), (math.pi, -1)]:
            with self.subTest(yaw=yaw):
                self.stop.set_heading(yaw)
                self.travel(x=25, yaw=yaw)
                for _ in range(12):
                    self.assertFalse(self.frame(y=-11 * direction, yaw=yaw))
                self.assertFalse(self.frame(y=-2.3 * direction, yaw=yaw))
                self.assertTrue(self.frame(y=-2.2 * direction, yaw=yaw))

    def test_departure_without_travel_cannot_finish(self):
        self.frame(x=25)
        self.travel(speed=0)
        self.frame(x=25, dt=40)
        self.assertFalse(self.frame())
        self.assertLess(self.stop.travel_cm, 3)

    def test_heading_and_continuous_recent_observations(self):
        self.travel(x=25)
        self.travel(yaw=math.pi)
        for invalid in (dict(age=0.5), dict(age=None), dict(sxy=3), dict(dt=1)):
            self.assertFalse(self.frame())
            self.assertFalse(self.frame())
            self.assertFalse(self.frame(**invalid))
        self.assertTrue(any(self.frame() for _ in range(6)))

    def test_new_lap_heading_preserves_arming_and_restarts_dwell(self):
        self.travel(x=25)
        self.assertFalse(self.frame())
        self.assertFalse(self.frame())
        self.stop.set_heading(math.pi)
        self.assertFalse(self.frame(yaw=math.pi))
        self.assertFalse(self.frame(yaw=math.pi))
        for _ in range(6):
            self.assertFalse(self.frame(yaw=0))
        self.assertTrue(any(self.frame(yaw=math.pi) for _ in range(6)))
