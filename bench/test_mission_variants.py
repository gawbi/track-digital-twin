"""Contracts for the selectable mission lane policy."""
import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import numpy as np

from .controllers import CONTROLLERS
from .run import timing_profile
from .world import Track


class MissionVariantsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctrl = CONTROLLERS["hyb2m-direct-v2"]("ccw", Track().start_pose("ccw"), timing_profile("cnn_pi"))

    def test_direct_output_contract(self):
        ctrl = self.ctrl
        self.assertEqual(ctrl.CNN_MIXER, "direct")
        self.assertEqual(ctrl.cnn.sha256, ctrl.cnn.meta["sha256"])
        with patch.object(ctrl.cnn, "predict", return_value=(0.6, 1.0)):
            pwm, info = ctrl._lane_command(None, 0, 0)
            self.assertEqual(info["direct_curvature"], -0.085)
            self.assertAlmostEqual(info["direct_mean_duty"], 0.396)
            self.assertLess(pwm[0], pwm[1])
        with patch.object(ctrl.cnn, "predict", return_value=(0.01, -1.0)):
            pwm, _ = ctrl._lane_command(None, 0, 0)
            np.testing.assert_array_equal(pwm, [0, 0])

    def test_west_early_pivot_only_changes_the_west_inner_left_merge(self):
        ctrl = self.ctrl
        key = ("west", "E", "left")
        original = ctrl.plan_cache.copy()
        with patch.dict(ctrl.plan_cache):
            ctrl.begin(*ctrl._plans(*key))
            ctrl._choose()
            self.assertEqual(ctrl.choice["kind"], "pivot")
            np.testing.assert_allclose(ctrl.choice["P"], original[key][1]["pivot"]["P"])
            ctrl.enable_west_early_pivot()
            changed = [k for k, v in ctrl.plan_cache.items() if v is not original[k]]
            self.assertEqual(changed, [key])
            ctrl.begin(*ctrl._plans(*key))
            ctrl._choose()
            self.assertEqual(ctrl.choice["kind"], "pivot")
            np.testing.assert_allclose(ctrl.choice["P"], [-82.25, 0.0])
            self.assertEqual([step[0] for step in ctrl.steps], ["rotate"])

    def test_every_legal_junction_turn_uses_one_quarter_turn_at_its_standard_point(self):
        ctrl = self.ctrl
        for junction, data in ctrl.junctions.items():
            for arm in data["arms"]:
                for move in ctrl.policy.options(junction, arm):
                    if move == "straight":
                        continue
                    with self.subTest(junction=junction, arm=arm, move=move):
                        route, plans = ctrl._plans(junction, arm, move)
                        ctrl.begin(route, plans)
                        ctrl._choose()
                        self.assertEqual(ctrl.choice["kind"], "pivot")
                        np.testing.assert_allclose(ctrl.choice["P"], plans["pivot"]["P"])
                        self.assertEqual(ctrl.steps, [("rotate", plans["pivot"]["h_out"])])
                        delta = (ctrl.steps[0][1] - plans["pivot"]["h_in"] + np.pi) % (2 * np.pi) - np.pi
                        self.assertAlmostEqual(delta, np.pi / 2 if move == "right" else -np.pi / 2)

    def test_south_early_pivot_advances_only_clockwise_entry(self):
        ctrl = self.ctrl
        key = ("south", "E", "right")
        original = ctrl.plan_cache.copy()
        with patch.dict(ctrl.plan_cache):
            ctrl.enable_south_early_pivot()
            self.assertEqual([k for k, v in ctrl.plan_cache.items() if v is not original[k]], [key])
            self.assertIs(ctrl.plan_cache[key][1]["pivot"], original[key][1]["pivot"])
            for advance, x, expected in ((False, 2.5, "IN"), (True, 2.51, "IN"), (True, 2.5, "SETTLE")):
                route, plans = ctrl.plan_cache[key] if advance else original[key]
                ctrl.begin(route, plans)
                ctrl._choose()
                ctrl.phase = "TRAVERSE"
                ctrl.last_out = np.zeros(2)
                pose = np.array([x, plans["pivot"]["P"][1], plans["pivot"]["h_in"]])
                with patch.object(ctrl, "_gated_pose", return_value=(pose, False)), \
                     patch.object(ctrl.driver.map, "weight", return_value=(1, 0)), patch.object(ctrl, "_apply"):
                    ctrl._movement(np.ones(2), {"reason": "cnn"}, 1.0, 0.03)
                self.assertEqual(ctrl.sub, expected)

    def test_south_brake_defaults_for_normal_and_demo_driving(self):
        from .pi_run import mission_args
        for extra in ([], ["--south-demo-route"]):
            flags = ["--drive", "--direction", "cw", *extra]
            self.assertTrue(mission_args(flags)[1].south_early_pivot)
            self.assertFalse(mission_args(flags + ["--no-south-early-pivot"])[1].south_early_pivot)

    def test_incompatible_model_and_mixer_fail_at_argument_parsing(self):
        from .pi_run import main
        for model, mixer in (("hyb2m", "direct"), ("hyb2m-direct-v2", "team"), ("hyb2m-direct-v2", "v4")):
            with patch("sys.argv", ["pi_run", "--sim", "--controller", model, "--cnn-mixer", mixer]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
