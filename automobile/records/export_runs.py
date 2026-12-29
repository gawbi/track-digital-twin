"""Export public numeric field records from a Pi pi_runs directory."""
import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path


STEP = "index capture write step_ms sensor_to_write_ms pwm applied cnn_pwm est flat w_map sxy obs_age k_cnn k_mapf k_ff v_cnn direct_curvature direct_mean_duty route_arc return_travel_cm".split()
STEP_LABELS = "reason map_status phase sub turn_plan".split()
VISION = "t frame capture infer_ms signal_eligible demo_signal".split()
LABEL = re.compile(r"[a-zA-Z0-9_+.-]{1,64}\Z")


def numeric(value):
    if isinstance(value, list):
        return all(isinstance(x, (int, float)) and math.isfinite(x) for x in value)
    return isinstance(value, (int, float)) and math.isfinite(value)


def fields(data, numbers=(), labels=()):
    out = {k: data[k] for k in numbers if numeric(data.get(k))}
    out.update({k: data[k] for k in labels if isinstance(data.get(k), str) and LABEL.fullmatch(data[k])})
    return out


def observation(row):
    out = fields(row, VISION)
    if "dets" in row:
        out["dets"] = [fields(d, ("score", "box"), ("name",)) for d in row["dets"]]
    for key in ("local", "sent"):
        if isinstance(row.get(key), dict):
            out[key] = fields(row[key], ("on", "scale", "frame"), ("local", "cmd", "reason", "source", "move"))
    return out


def step(row):
    out = fields(row, STEP + ["t", "frame"], STEP_LABELS + ["type", "cmd", "move", "source"])
    if isinstance(row.get("mission"), dict):
        out["mission"] = fields(row["mission"], ("active", "held"), ("side", "lap"))
    if isinstance(row.get("decision"), dict):
        out["decision"] = fields(row["decision"], ("t", "stop_advance_cm", "pivot_xy"),
                                 ("junction", "came_from", "exit_arm", "move", "source"))
    return out


def read_object(path):
    if path.is_file() and path.stat().st_size:
        return json.loads(path.read_bytes())
    return {}


def export_stream(path, dest, project):
    accepted = invalid = 0
    if path.is_file():
        with path.open("rb") as src, dest.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as out:
                for line in src:
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeError):
                        invalid += 1
                        continue
                    data = project(record)
                    if data:
                        out.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode() + b"\n")
                        accepted += 1
    return accepted, invalid


def export(source, target):
    target.mkdir(parents=True, exist_ok=True)
    with (target / "runs.csv").open("w", newline="", encoding="utf-8") as index:
        writer = csv.writer(index, lineterminator="\n")
        writer.writerow("run,mode,direction,demo,stop_reason,frames,jpg,step_records,vision_records,invalid_lines".split(","))
        for path in sorted(source.iterdir()):
            if not path.is_dir() or not re.fullmatch(r"(drive|dry)_[a-zA-Z0-9_-]+_\d{8}_\d{6}", path.name):
                continue
            dest = target / path.name.split("_")[-2] / path.name
            dest.mkdir(parents=True, exist_ok=True)
            cfg = read_object(path / "manifest.json")
            summary = read_object(path / "summary.json")
            settings = fields(cfg.get("args", {}), ("south_demo_route", "vision", "horn_pin", "stop_on_return",
                              "west_early_pivot", "south_early_pivot"), ("controller", "direction", "cnn_mixer"))
            result = fields(summary, ("frames", "frames_saved", "frames_dropped"), ("stop_reason",))
            if "stop_reason" in summary and "stop_reason" not in result:
                result["stop_reason"] = "error"
            result["decisions"] = [fields(d, ("t", "pivot_xy", "stop_advance_cm"),
                                   ("junction", "came_from", "exit_arm", "move", "source"))
                                   for d in summary.get("decisions", [])]
            metadata = dict(settings=settings, result=result, has_manifest=bool(cfg), has_summary=bool(summary))
            (dest / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            ns, es = export_stream(path / "steps.jsonl", dest / "steps.jsonl.gz", step)
            nv, ev = export_stream(path / "vision.jsonl", dest / "vision.jsonl.gz", observation)
            writer.writerow((path.name, path.name.split("_")[0], settings.get("direction"), settings.get("south_demo_route"),
                             result.get("stop_reason"), result.get("frames"), sum(1 for _ in path.glob("*.jpg")),
                             ns, nv, es + ev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.target)
