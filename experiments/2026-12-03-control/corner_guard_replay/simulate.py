"""Paired closed-loop NE corner trial; substitute the recorded wrong CNN output for 1.7 seconds."""
import argparse
from bisect import bisect_right
import gzip
import json
import sys
from unittest.mock import patch

import numpy as np
from replay import FIELDS, HERE
from bench import pi_run
from bench.controllers import CONTROLLERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fault", action="store_true")
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-x", type=int, default=86)
    args = parser.parse_args()
    request = []
    selected = False
    for line in gzip.open(HERE / "field.jsonl.gz", "rt"):
        r = json.loads(line)
        if isinstance(r, dict):
            selected = r["run"].endswith("20261203_133916")
        elif selected:
            r = dict(zip(FIELDS, r))
            if 59.77 <= r["capture"] < 61.47:
                request.append(r)
    times = [r["capture"] - request[0]["capture"] for r in request]
    start = None
    controller = CONTROLLERS["hyb2m-direct-v2"]
    original = controller._lane_command

    def predict(ctrl, image, t, done):
        nonlocal start
        pwm, info = original(ctrl, image, t, done)
        x, y, _ = ctrl.driver.map.pose_at(done)
        if start is None and x > 60 and y >= 73:
            start = t
        if args.fault and start is not None and t - start < 1.7:
            r = request[bisect_right(times, t - start) - 1]
            pwm = np.asarray(r["cnn_pwm"])
            info.update(direct_curvature=r["direct_curvature"])
        return pwm, info

    folder = HERE / ("sim_%s_%s" % ("fault" if args.fault else "clean", "on" if args.guard else "off"))
    if args.start_x != 86:
        folder = folder.with_name(folder.name + "_x" + str(args.start_x))
    cli = ["pi_run", "--sim", "--inline-map", "--controller", "hyb2m-direct-v2", "--direction", "ccw",
           "--pose", str(args.start_x), "39", "0", "--max-seconds", "15", "--seed", "17", "--save-every", "0",
           "--out", str(folder), "--cmd-port", str(args.port), "--event-port", str(args.port + 1)]
    if args.guard:
        cli.append("--outer-corner-guard")
    with patch.object(controller, "_lane_command", predict), patch.object(sys, "argv", cli):
        pi_run.main()
    print("Recorded-output substitution started at", start if args.fault else None)


if __name__ == "__main__":
    main()
