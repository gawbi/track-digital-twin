"""Replay the original direct_v2 wheel requests, without synthesizing new camera frames."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "vehicle"))
from bench.outer_corner_guard import OuterCornerGuard
from bench.controllers import VENDOR_V4
sys.path.insert(0, str(VENDOR_V4))
from drive_v4.core import MotorModel, load_config

FIELDS = "index capture reason phase flat k_mapf k_ff corner w_map obs_age sxy est cnn_pwm pwm applied direct_curvature mission".split()


def record_interval(intervals, r, continuity, wheels):
    t = r["capture"]
    if not continuity:
        intervals.append(dict(start=t, end=t, frames=0, location=[round(v, 1) for v in r["est"][:2]],
                              lap=r["mission"]["lap"], first_pwm=list(wheels)))
    intervals[-1]["end"] = t
    intervals[-1]["frames"] += 1


def main():
    reports = []
    for line in gzip.open(HERE / "field.jsonl.gz", "rt", encoding="utf8"):
        row = json.loads(line)
        if isinstance(row, dict):
            report = dict(run=row["run"], stop=row["stop"], logged_corners=len(row["corners"]), frames=0,
                          raw_reverse=[], corrected=[])
            reports.append(report)
            guard = OuterCornerGuard(MotorModel(dict(load_config()["motor"])))
            prev_raw = prev_corrected = False
            prev_t = -1
            continue
        r = dict(zip(FIELDS, row))
        report["frames"] += 1
        m = r["mission"] or {}
        outer = (m.get("side") and not m.get("active") and not m.get("held")
                 and r["reason"] in ("cnn", "cnn+guard") and not r["phase"])
        lap = m.get("lap")
        sign = 1 if lap == "cw" else -1
        cnn, pwm = r["cnn_pwm"], r["pwm"]
        # The geometric count deliberately includes unconfirmed and short steering reversals.
        raw = (outer and r["est"] and min(map(abs, r["est"][:2])) >= 50 and (r["corner"] or 0) >= 0.5
               and sign * (r["k_ff"] or 0) >= 0.02 and sign * (cnn[0] - cnn[1]) < 0)
        changed = False
        if outer:
            # Plain cnn has no departure-guard correction; use the original, unscaled request.
            wheel_request = cnn if r["reason"] == "cnn" else pwm
            out, changed = guard.correct(r["capture"], lap, r["est"], r, r["w_map"], cnn, wheel_request)
        else:
            guard.reset()
        contiguous = r["capture"] - prev_t <= 0.2
        if raw:
            record_interval(report["raw_reverse"], r, prev_raw and contiguous, cnn)
        if changed:
            record_interval(report["corrected"], r, prev_corrected and contiguous, out)
        prev_raw, prev_corrected, prev_t = raw, changed, r["capture"]
    (HERE / "results.json").write_text(json.dumps(reports, indent=2), encoding="utf8")
    for r in reports:
        rev = r["raw_reverse"]
        print(r["run"][-15:],r["stop"],len(rev), round(max((e["end"]-e["start"] for e in rev),default=0),2),
              [(round(e["start"],2),round(e["end"],2),e["frames"]) for e in r["corrected"]])


if __name__ == "__main__":
    main()
