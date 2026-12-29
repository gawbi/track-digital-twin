"""Compare horn/dashline co-detection and emitted buzzer commands on the demo day."""
import csv
import gzip
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "records/field/20261204"


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "horn_frames", "together_frames", "nearest_dash_gap_s", "on_commands", "pulse_s"])
    for log in sorted(RUNS.glob("*/vision.jsonl.gz")):
        horn, dash, pulses = [], [], []
        overlap = count = 0
        started = None
        with gzip.open(log, "rt") as src:
            for line in src:
                r = json.loads(line)
                names = {d["name"] for d in r.get("dets", [])}
                if "horn" in names:
                    horn.append(r["capture"])
                if "dashline" in names:
                    dash.append(r["capture"])
                overlap += {"horn", "dashline"} <= names
                command = r.get("local", {})
                if command.get("local") == "horn":
                    if command["on"]:
                        count += 1
                        started = r["t"]
                    elif started is not None:
                        pulses.append(f"{r['t'] - started:.3f}")
                        started = None
        gap = min((abs(h - d) for h in horn for d in dash), default=None)
        writer.writerow([log.parent.name, len(horn), overlap, "" if gap is None else f"{gap:.3f}",
                         count, " ".join(pulses)])


if __name__ == "__main__":
    main()
