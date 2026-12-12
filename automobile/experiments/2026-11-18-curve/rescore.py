"""Recompute footprint clearance from simulated poses in cm and radians."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
from bench.vehicle import PRESETS
from bench.world import Track
from cnn_finetune.goal_continuous_clearance import continuous_clearance


def main():
    expected = {}
    for row in json.loads((HERE / "outer_rescore.json").read_text()):
        name = "{condition}__s{seed}__{direction}__{arm}".format(**row)
        expected[name] = row["frame_min"], row["corners"]
    for row in json.loads((HERE / "mixer_pairs.json").read_text()):
        for arm in row["pair"]:
            name = "{condition}__s{seed}__{direction}__".format(**row) + arm["arm"]
            expected[name] = arm["frame_min_cm"], arm["corners"]
    cases = json.loads((HERE / "cases.json").read_text())
    if cases.keys() != expected.keys():
        raise ValueError("Case list and recorded results disagree")
    track = Track()
    for name, case in cases.items():
        with np.load(HERE / "trajectories" / case["arm"] / (name + ".npz"), allow_pickle=False) as f:
            rows = f["t_x_y_yaw"]
        margin = continuous_clearance(rows[:, 1:], PRESETS[case["vehicle"]], track)
        minimum, corners = expected[name]
        np.testing.assert_allclose(margin.min(), minimum, rtol=0, atol=1e-8)
        computed = []
        for c in case["corners"]:
            window = margin[(rows[:, 0] >= c["start_s"]) & (rows[:, 0] <= c["end_s"])]
            if window.size:
                computed.append((c["corner"], c["proper"], float(window.min()), int((window < 0).sum())))
        if len(corners) != len(computed):
            raise ValueError(f"Different corner count for {name}")
        for (corner, proper, cm, crossed), saved in zip(computed, corners):
            if (corner, proper, crossed) != (saved["name"], saved["proper"], saved["negative_frames"]):
                raise ValueError(f"Different corner classification for {name}")
            np.testing.assert_allclose(cm, saved["min_cm"], rtol=0, atol=1e-8)
    print(f"Matched whole-run and corner clearance for {len(cases)} simulated runs.")


if __name__ == "__main__":
    main()
