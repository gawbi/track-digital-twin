import math
import unittest

from .vision_rules import Rules, at_demo_horn_point


class DemoHornTests(unittest.TestCase):
    def test_one_pulse_per_course_even_with_real_sign_and_reentry(self):
        rules = Rules()
        signs = [dict(name=name, box=(20, 30, 40, 50), score=1) for name in ("horn", "dashline")]
        for t in (0, 0.2):
            self.assertEqual(rules.update(t, signs, demo_horn=False), [])
        self.assertTrue(rules.update(3, [], demo_horn=True)[0]["on"])
        self.assertEqual(rules.tick(3.99), [])
        self.assertFalse(rules.tick(4)[0]["on"])
        self.assertEqual(rules.update(20, [], demo_horn=True), [])
        self.assertEqual(rules.tick(23), [])

    def test_position_requires_recent_northbound_east_road_fix(self):
        self.assertTrue(at_demo_horn_point((87, 40, 0), 1, 0.2, 87))
        for pose, age in [((87, 39, 0), 0.2), ((87, 40, math.pi), 0.2), ((65, 40, 0), 0.2),
                          ((87, 40, 0), 0.8), (None, None)]:
            self.assertFalse(at_demo_horn_point(pose, 1, age, 87))
