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

    def test_incompatible_model_and_mixer_fail_at_argument_parsing(self):
        from .pi_run import main
        for model, mixer in (("hyb2m", "direct"), ("hyb2m-direct-v2", "team"), ("hyb2m-direct-v2", "v4")):
            with patch("sys.argv", ["pi_run", "--sim", "--controller", model, "--cnn-mixer", mixer]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
