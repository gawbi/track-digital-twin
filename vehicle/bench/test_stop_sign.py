import unittest

from .vision_rules import Rules


class StopSignTests(unittest.TestCase):
    close = dict(name="stop", box=[400, 20, 40, 60])
    distant = dict(name="stop", box=[64, 77, 20, 28])
    dash = dict(name="dashline", box=[240, 170, 160, 20])
    side_dash = dict(name="dashline", box=[20, 170, 160, 20])

    def test_separate_sign_and_line_frames_fire_once(self):
        rules = Rules()
        for t, detections in [(0, [self.close]), (0.1, [self.close]), (1, [self.dash]),
                              (1.1, [self.side_dash]), (4.0, [self.dash])]:
            rules.update(t, detections)
            self.assertEqual(rules.pending(), [])
        rules.update(4.1, [self.dash])
        stop = dict(cmd="stop", reason="stop_sign")
        resume = dict(cmd="resume", reason="stop_sign")
        self.assertEqual(rules.pending(), [(6.1, stop), (9.1, resume)])
        commands = []
        for i in range(42, 161):
            commands.extend(rules.update(i / 10, [self.close, self.dash]))
        self.assertEqual(rules.fired_at["stop"], 4.1)
        self.assertEqual(commands, [stop, resume])

    def test_distant_brief_and_expired_signs_do_not_schedule_stop(self):
        for signs, line_times in [([self.distant, self.distant], (1, 1.1)),
                                  ([self.distant, self.close], (1, 1.1)),
                                  ([self.close, self.close], (4.1, 4.2))]:
            with self.subTest(signs=signs, line_times=line_times):
                rules = Rules()
                for i, sign in enumerate(signs):
                    rules.update(i / 10, [sign])
                for t in line_times:
                    rules.update(t, [self.dash])
                self.assertEqual(rules.pending(), [])
