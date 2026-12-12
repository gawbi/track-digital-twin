"""Draw the recorded map estimate for the final demo (requires matplotlib)."""
import gzip
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RUN = HERE / "field/20261204/drive_hyb2m-direct-v2_20261204_120832"


def main():
    track = json.loads((HERE.parent / "vehicle/bench/world/track.json").read_bytes())
    fig, ax = plt.subplots(figsize=(6, 5.6), layout="constrained")
    for box, radius, color in [(track["outer"], track["outer_radius_cm"], "#e1e7ea"),
                               *((b, track["block_radius_cm"], "#fff") for b in track["blocks"])]:
        x0, x1, y0, y1 = box
        ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0,
                     boxstyle=f"round,pad=0,rounding_size={radius}", fc=color, ec="#89959f"))
    with gzip.open(RUN / "steps.jsonl.gz", "rt") as f:
        points = [r["est"][:2] for line in f if "est" in (r := json.loads(line))]
    segments = [(a, b) for a, b in zip(points, points[1:]) if math.dist(a, b) < 3]
    ax.add_collection(LineCollection(segments, colors="#176e8a", linewidths=1.7))
    for ends in track["red_lines"]:
        ax.plot(*zip(*ends), color="#bc4236", lw=2)
    for key, label, offset in [("south", "1  Enter", (-13,-17)), ("center", "2  Turn right", (7,8)),
                               ("east", "3  Merge left", (-57,-15))]:
        xy = track["junctions"][key]["xy"]
        ax.scatter(*xy, c="#192d3c", s=15)
        ax.annotate(label, xy, xytext=offset, textcoords="offset points", fontsize=9)
    ax.plot([], [], color="#176e8a", label="Onboard pose estimate")
    ax.plot([], [], color="#bc4236", label="Start / finish markings")
    ax.set(aspect="equal", xlim=(-106,106), ylim=(-105,107), xlabel="Map x (cm)", ylabel="Map y (cm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.11), ncol=2, frameon=False)
    fig.savefig(HERE / "final-demo.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
