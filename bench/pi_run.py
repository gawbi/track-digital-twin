"""Run a bench controller (default hyb2m) on the car's Raspberry Pi, or in a software-only
stand-in (--sim) that uses the bench renderer and vehicle model instead of camera/motors.

    python -m bench.pi_run                       # DRY on the Pi: camera + decisions, motors untouched
    python -m bench.pi_run --drive --direction cw  # match the physical starting direction
    python -m bench.pi_run --sim --scenario inner_loop   # laptop: same loop, fake camera / motors
    python -m bench.pi_run --pose 0 -60 0 ...    # start somewhere else (x y yaw; yaw 0 = +y, + = clockwise)

Orchestrator commands (same Pi; UDP JSON or plain words to 127.0.0.1:<--cmd-port>, default 8765):
    {"cmd": "direction", "move": "right"}   or   right / left / straight
    {"cmd": "stop", "reason": "stop_sign"}   or   stop      (motors zeroed at once by the receiver)
    {"cmd": "resume", "reason": "stop_sign"} or   resume    (releases only that reason's hold;
                                                             the car moves when no hold is left)
    {"cmd": "resume_all"}                    or   resume_all
    {"cmd": "speed", "scale": 0.8}           or   slow / normal   (lane-following duty factor;
                                                             junction manoeuvres are not scaled)
    optional "command_id": a repeated id is ignored (UDP re-sends)
    plain words use reason "orchestrator"
    {"cmd": "quit"}                          or   quit      (ends the run, motors zero)
  python -m bench.pi_cmd stop     sends one from a terminal.
Events go to 127.0.0.1:<--event-port> (default 8766) as JSON lines (junction decisions,
stop/resume acknowledgements) and into the run log.

Stops: Ctrl+C / SIGTERM / SSH hang-up / any board button / quit command / --max-seconds.
A 0.5 s watchdog zeroes the motors if the loop hangs. The camera is upright after a 180 deg
rotation (as all bench controllers expect: the team CNN's --flip180, v4 rotate180=False).
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import queue
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

WORDS = {"left": ("direction", "left"), "right": ("direction", "right"), "straight": ("direction", "straight"),
         "stop": ("stop", None), "resume": ("resume", None), "resume_all": ("resume_all", None),
         "quit": ("quit", None), "slow": ("speed", 0.8), "normal": ("speed", 1.0)}
SLOW_MIN_DUTY = 0.31        # a wheel that was driving keeps at least this while slowed (start duty 0.30)


def slow_pwm(pwm, scale):
    """Scale both wheels by ONE factor, so their ratio (= the curvature the CNN asked for)
    is kept. The factor stops where the slower wheel would fall below the start duty; a
    command whose slower wheel is already at or below it (tight corner) is left as it is.
    Field 2026-11-14: clamping only the inner wheel turned [0.30, 0.49] into [0.31, 0.39]
    in a corner, i.e. less turning, and the map lost the car there."""
    p = np.asarray(pwm, float)
    low = float(p.min())
    if low < SLOW_MIN_DUTY:
        return p
    return p * max(scale, SLOW_MIN_DUTY / low)


def parse_command(raw):
    """-> dict(kind, arg, reason, command_id) or None."""
    text = raw.decode("utf-8", "replace").strip()
    try:
        m = json.loads(text)
    except json.JSONDecodeError:
        m = None
    if isinstance(m, dict):
        cmd, reason, cid = m.get("cmd"), str(m.get("reason") or "orchestrator"), m.get("command_id")
        if cmd == "arrow_vote" and m.get("move") in ("left", "right", "straight") and type(m.get("frame")) is int:
            return dict(kind=cmd, arg=(m["frame"], m["move"]), reason=reason, command_id=cid)
        if cmd == "demo_red_confirmed" and type(m.get("frame")) is int:
            return dict(kind=cmd, arg=m["frame"], reason="red_light", command_id=cid)
        if cmd == "direction" and m.get("move") in ("left", "right", "straight"):
            return dict(kind="direction", arg=m["move"], reason=reason, command_id=cid)
        if cmd in ("left", "right", "straight"):
            return dict(kind="direction", arg=cmd, reason=reason, command_id=cid)
        if cmd in ("stop", "resume", "resume_all", "quit"):
            return dict(kind=cmd, arg=None, reason=reason, command_id=cid)
        if cmd == "speed":
            try:
                return dict(kind="speed", arg=float(m.get("scale", 1.0)), reason=reason, command_id=cid)
            except (TypeError, ValueError):
                return None
        return None
    w = WORDS.get(text.lower())
    return None if w is None else dict(kind=w[0], arg=w[1], reason="orchestrator", command_id=None)


class StopFlag:
    def __init__(self):
        self.reason, self.event = None, threading.Event()

    def set(self, reason):
        if self.reason is None:
            self.reason = reason
        self.event.set()


class Motors:
    """probe.Motors (verified wiring, signed duty = reverse supported) + watchdog thread
    that also polls the board buttons. hold() zeroes at once (orchestrator stop)."""

    def __init__(self, probe_dir, cap, stop, watchdog_s=0.5):
        import fcntl
        sys.path.insert(0, str(probe_dir))
        from probe import Motors as ProbeMotors
        self.lockfile = open("/tmp/autodrive-power-probe.lock", "a")
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.m = ProbeMotors(1000)
        self.cap, self.stop, self.watchdog_s = cap, stop, watchdog_s
        self.lock, self.held = threading.Lock(), False
        self.last_write = time.monotonic()
        self.clock, self.trips, self.tripped = None, [], False   # watchdog zero writes (boot time)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._guard, daemon=True)
        self.thread.start()

    def _guard(self):
        while not self.done.wait(0.02):
            if self.m.pressed():
                self.stop.set("board_button")
            with self.lock:
                if self.stop.event.is_set() or time.monotonic() - self.last_write > self.watchdog_s:
                    self.m.set(0.0, 0.0)
                    if not self.tripped and self.clock is not None:   # the controller must know
                        self.trips.append(self.clock())
                    self.tripped = True

    def hold(self, on):
        with self.lock:
            self.held = on
            if on:
                self.m.set(0.0, 0.0)

    def write(self, pwm):
        with self.lock:
            if self.stop.event.is_set() or self.held:
                self.m.set(0.0, 0.0)
                self.last_write = time.monotonic()
                return [0.0, 0.0]
            p = np.clip(np.asarray(pwm, float), -self.cap, self.cap)
            self.m.set(float(p[0]), float(p[1]))
            self.last_write, self.tripped = time.monotonic(), False
            return p.tolist()

    def drain_trips(self):
        with self.lock:
            out, self.trips = self.trips, []
            return out

    def close(self):
        self.done.set()
        self.thread.join(timeout=1)
        with self.lock:
            try:
                self.m.set(0.0, 0.0)
            finally:
                self.m.close()
                self.lockfile.close()


class CommandChannel:
    """UDP receiver thread -> queue. A stop zeroes the motors in the receiver itself, so the
    stop does not wait for the next camera frame."""

    def __init__(self, port, motors, clock):
        self.q, self.motors, self.clock = queue.Queue(), motors, clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.2)
        self.alive, self.seen = True, set()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.alive:
            try:
                raw, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            c = parse_command(raw)
            if c is None:
                continue
            if c["command_id"] is not None:
                if c["command_id"] in self.seen:          # UDP re-send of a command already taken
                    continue
                self.seen.add(c["command_id"])
            if c["kind"] == "stop" and self.motors is not None:
                self.motors.hold(True)
            self.q.put((self.clock(), c))

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self.alive = False
        self.sock.close()


class FrameSaver:
    """JPEG writing off the control loop (GPT review: inline saving slowed the loop).
    A full queue drops the frame and counts it instead of waiting."""

    def __init__(self, depth=8):
        self.q, self.dropped, self.saved = queue.Queue(maxsize=depth), 0, 0
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def put(self, path, image):
        try:
            self.q.put_nowait((path, image))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            cv2.imwrite(str(item[0]), item[1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.saved += 1

    def close(self):
        self.q.put(None)
        self.t.join(timeout=5)


class Events:
    def __init__(self, port, log):
        self.addr = ("127.0.0.1", port) if port else None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if port else None
        self.log = log

    def send(self, **e):
        self.log.write(json.dumps(dict(event=True, **e), default=float) + "\n")
        if self.sock:
            try:
                self.sock.sendto(json.dumps(e, default=float).encode(), self.addr)
            except OSError:
                pass


# ---- software stand-in for camera + motors (laptop / desktop) -------------------------
class SimRig:
    """Bench renderer + vehicle in place of the Pi camera and motors; time is simulated.
    The scripted orchestrator of bench.mission talks to the run through the real UDP port."""

    def __init__(self, args, port):
        from .mission import SCENARIOS, Orchestrator, MissionScorer
        from .vehicle import Vehicle
        from .run import vehicle_from_args
        from .world import Camera, Renderer, Track
        from .disturb import Disturbances, combine
        self.track, self.camera = Track(), Camera()
        self.renderer = Renderer(self.track, self.camera)
        self.params = vehicle_from_args(args.vehicle, None)
        self.hint = start_pose(args, self.track, self.params)
        self.car = Vehicle(self.params, self.hint.copy())
        self.orch = Orchestrator(SCENARIOS[args.scenario], self.track, self.params.front_cm)
        self.scorer = MissionScorer(self.track, self.car.footprint(), args.direction, self.hint,
                                    self.params.front_cm, finish_on_return=not args.stop_on_return)
        effects = [e for e in args.effects.split(",") if e]
        self.dist = Disturbances(combine(effects), args.direction, args.seed)
        self.dist.arm(self.renderer)
        self.realcam, self.history = None, [(0.0, self.hint.copy())]
        self.t, self.pwm, self.held = 0.0, np.zeros(2), False
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.port = port
        self.seed = args.seed

    def clock(self):
        return self.t

    def advance(self, target):
        while self.t < target - 1e-10 and self.scorer.end is None:
            dt = min(0.02, target - self.t)
            self.car.step(self.t, dt)
            self.t += dt
            self.scorer.sample(self.t, dt, self.car.pose, self.pwm, self.held)
            self.orch.watch(self.t, self.car.pose)
            self.history.append((self.t, self.car.pose.copy()))
            if len(self.history) > 400:
                del self.history[:200]
        for when, method, arg in [p for p in self.orch.pending if p[0] <= self.t]:
            self.orch.pending.remove((when, method, arg))
            msg = {"push_direction": {"cmd": "direction", "move": arg}, "stop": {"cmd": "stop"},
                   "resume": {"cmd": "resume"}}[method]
            self.sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", self.port))
            self.orch.log.append(dict(t=self.t, method=method, arg=arg))

    def capture(self):
        self.advance(self.t + 1 / 30)
        if self.dist.p.get("realcam"):
            from .realcam import RealCam, pose_from_history
            if self.realcam is None:
                self.realcam = RealCam(self.renderer, self.camera, self.dist.p["realcam"], self.seed)
            frame = self.realcam.frame(self.t, pose_from_history(self.history), raw=True)
        else:
            frame = self.renderer.render_raw(self.car.pose)
        image, _ = self.dist.image(frame, self.t, self.renderer, self.history, raw=True)
        return cv2.rotate(image, cv2.ROTATE_180), self.t           # as the Pi camera delivers it (upside down)

    def write(self, pwm, done):
        self.advance(done)
        self.pwm = np.asarray(pwm, float)
        self.car.command(done, self.pwm)
        return self.pwm.tolist()


ARMS = {"N": (0.0, 1.0), "E": (1.0, 0.0), "S": (0.0, -1.0), "W": (-1.0, 0.0)}


def start_pose(args, track, params):
    """--pose x y yaw_deg, or --start junction:arm:cm (that far out on the arm, facing the
    junction; e.g. center:S:60 = 60 cm south of the crossroad heading north), or the
    start zone between the red lines."""
    if args.pose:
        return np.array([args.pose[0], args.pose[1], np.radians(args.pose[2])])
    if args.start:
        j, arm, cm = args.start.split(":")
        arm, cm = arm.upper(), float(cm)
        junction = track.data["junctions"].get(j)
        if not junction or arm not in junction["arms"] or not np.isfinite(cm) or cm <= 0:
            raise ValueError("--start needs an existing junction arm and a positive distance in cm")
        c, a = np.asarray(junction["xy"], float), np.asarray(ARMS[arm])
        xy = c + cm * a
        return np.array([xy[0], xy[1], float(np.arctan2(-a[0], -a[1]))])
    return track.start_pose(args.direction, params.front_cm, params.rear_cm)


def describe_start(args, track, hint):
    from .controllers import HybridMission
    from .controllers_mission import _load_policy

    x, y, yaw = hint
    if not np.isfinite(hint).all():
        raise ValueError("start coordinates and heading must be finite")
    heading = np.array([np.sin(yaw), np.cos(yaw)])
    side = HybridMission._side_of(hint[:2])
    if side:
        # Only compare lap direction on an outer straight with a tangential heading.
        tangent = heading[1] if side in ("E", "W") else heading[0]
        if abs(tangent) >= np.cos(np.radians(HybridMission.ARRIVE_HEAD_DEG)):
            expected = HybridMission._lap_dir_of(hint[:2], heading)
            if expected != args.direction:
                raise ValueError(f"outer-road starting heading implies {expected}, got --direction {args.direction}")
    description = f"direction={args.direction} start=({x:.1f}, {y:.1f}) cm heading={np.degrees(yaw):.0f} deg (0=north)"
    if args.start:
        junction, arm, _ = args.start.split(":")
        arm = arm.upper()
    elif args.pose is None:
        # From the right red start zone, CW rounds the SE corner before the first T.
        junction, arm = ("south", "E") if args.direction == "cw" else ("east", "S")
    else:
        return description
    policy = _load_policy().JunctionPolicy(track.data["junctions"], args.direction)
    return f"{description} expected approach={junction}/{arm} exits={','.join(policy.options(junction, arm))}"


def mission_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", help="real driving defaults to hyb2m-direct-v2; dry/sim defaults to hyb2m")
    ap.add_argument("--direction", choices=["cw", "ccw"], help="required for real driving; dry/sim default: cw")
    placement = ap.add_mutually_exclusive_group()
    placement.add_argument("--pose", nargs=3, type=float, help="start x y yaw_deg (yaw 0 = +y / north, + = clockwise)")
    placement.add_argument("--start", help="junction:arm:cm, e.g. center:S:60 (60 cm south of the crossroad, facing it)")
    ap.add_argument("--stop-after-junctions", type=int, help="end the run once this many junctions are passed")
    ap.add_argument("--stop-on-return", action=argparse.BooleanOptionalAction,
                    help="stop on returning to the right red start zone facing the current lap direction (hyb2m)")
    ap.add_argument("--drive", action="store_true", help="enable motor output (Pi only)")
    ap.add_argument("--sim", action="store_true", help="software stand-in for camera and motors")
    ap.add_argument("--scenario", default="lap_defaults", help="--sim: scripted orchestrator (bench.mission SCENARIOS)")
    ap.add_argument("--vehicle", default="field_estimate", help="--sim: vehicle preset")
    ap.add_argument("--effects", default="", help="--sim: camera effects, e.g. realcam")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--pivot-duty", type=float, help="override the pivot wheel duty (default 0.40)")
    ap.add_argument("--stop-lead", type=float, help="stop this many seconds of travel early at junction stop points (default 0.12)")
    ap.add_argument("--creep-duty", type=float, help="legacy argument; single pivots have no creep segment")
    ap.add_argument("--sim-alias-at", type=float, help="--sim test: at this time put the map one road behind")
    ap.add_argument("--cnn-mixer", choices=["team", "v4", "dither", "direct"],
                    help="A5b wheel mixer: team (default), v4 or dither. hyb2m-direct-v2 selects direct automatically.")
    ap.add_argument("--west-early-pivot", action="store_true",
                    help="west inner-road left merge only: one 90-degree pivot 2 cm before the reverse entry pivot")
    ap.add_argument("--first-south-entry", action="store_true",
                    help="enter the south T once if it follows the first outer corner")
    ap.add_argument("--south-early-pivot", action=argparse.BooleanOptionalAction,
                    help="brake 2 cm earlier for the clockwise south T entry (default on for mission driving)")
    ap.add_argument("--merge-pivot-90", action="store_true",
                    help="compatibility flag; all junction turns already use one 90-degree pivot")
    ap.add_argument("--outer-corner-guard", action="store_true",
                    help="correct sustained opposite steering during a map-confirmed outer turn (direct_v2)")
    ap.add_argument("--south-demo-route", action="store_true",
                    help="CW demo from red start: enter south, stop at central red, right, merge left at east, then outer lap")
    ap.add_argument("--turn-duty", type=float, help="override the slow mean duty used near junctions (default 0.34)")
    ap.add_argument("--inline-map", action="store_true", help="v4 map in the control loop (default: own process)")
    ap.add_argument("--script", help="scripted signs / lights from the car's map pose: a preset name "
                                     "(see --list-scripts) or tokens, e.g. \"dir:south:E:right, red:S:4\"")
    ap.add_argument("--list-scripts", action="store_true", help="show script presets and pink line indices")
    ap.add_argument("--vision", action=argparse.BooleanOptionalAction,
                    help="run sign / light detection (bench.vision) in its own process; it sends the commands")
    ap.add_argument("--vision-model", default=str(Path(__file__).resolve().parent.parent / "models" / "signs"),
                    help="folder with model.ncnn.param / .bin ('none' = pipeline test, detects nothing)")
    ap.add_argument("--vision-fps", type=float, default=8.0, help="max detector frames per second")
    ap.add_argument("--vision-threads", type=int, default=2)
    ap.add_argument("--horn-pin", type=int, default=argparse.SUPPRESS, help="buzzer BCM pin (field default: 12)")
    ap.add_argument("--no-horn", dest="horn_pin", action="store_const", const=None, default=argparse.SUPPRESS,
                    help="log horn commands without using GPIO")
    ap.add_argument("--vision-view", type=int, nargs="?", const=5000,
                    help="live detection view in a browser: http://<Pi address>:PORT (default port 5000)")
    ap.add_argument("--max-seconds", type=float, default=600.0)
    ap.add_argument("--save-every", type=int, default=3, help="save every Nth upright frame (0 = none)")
    ap.add_argument("--cmd-port", type=int, default=8765)
    ap.add_argument("--event-port", type=int, default=8766)
    ap.add_argument("--probe-dir", default="/home/pi/straight30")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "pi_runs"))
    args = ap.parse_args(argv)
    if args.controller is None:
        use_direct = args.drive and args.cnn_mixer in (None, "direct")
        args.controller = "hyb2m-direct-v2" if use_direct else "hyb2m"
    field = args.drive and args.controller in ("hyb2m", "hyb2m-direct-v2")
    if args.south_early_pivot is None:
        args.south_early_pivot = field
    if args.vision is None:
        args.vision = field and not args.script
    if args.stop_on_return is None:
        args.stop_on_return = field and not (args.pose or args.start)
    if not hasattr(args, "horn_pin"):
        args.horn_pin = 12 if field and args.vision else None
    return ap, args


def main():
    ap, args = mission_args()
    if args.list_scripts:
        from .pi_script import describe
        from .world import Track as _Track
        print(describe(_Track().data))
        return
    if args.drive and args.sim:
        ap.error("--drive and --sim are exclusive")
    if args.drive and args.direction is None:
        ap.error("--drive requires --direction cw or --direction ccw to match vehicle placement")
    if args.controller == "hyb2m-direct-v2":
        if args.cnn_mixer not in (None, "direct"):
            ap.error("hyb2m-direct-v2 requires the direct mixer")
        args.cnn_mixer = "direct"
    elif args.cnn_mixer == "direct":
        ap.error("the direct mixer requires --controller hyb2m-direct-v2")
    else:
        args.cnn_mixer = args.cnn_mixer or "team"
    if args.west_early_pivot and args.controller not in ("hyb2m", "hyb2m-direct-v2"):
        ap.error("--west-early-pivot requires a mission controller")
    if args.first_south_entry and args.controller not in ("hyb2m", "hyb2m-direct-v2"):
        ap.error("--first-south-entry requires a mission controller")
    if args.south_early_pivot and args.controller not in ("hyb2m", "hyb2m-direct-v2"):
        ap.error("--south-early-pivot requires a mission controller")
    if args.merge_pivot_90 and args.controller not in ("hyb2m", "hyb2m-direct-v2"):
        ap.error("--merge-pivot-90 requires a mission controller")
    if args.outer_corner_guard and args.controller != "hyb2m-direct-v2":
        ap.error("--outer-corner-guard requires --controller hyb2m-direct-v2")
    args.direction = args.direction or "cw"
    if args.south_demo_route and (args.direction != "cw" or args.controller not in ("hyb2m", "hyb2m-direct-v2")
                                 or args.start or args.pose or args.script):
        ap.error("--south-demo-route requires a CW mission controller at the red start with its built-in route")
    os.environ.setdefault("BENCH_CNN_SPEED", "1.0")

    stop = StopFlag()
    for sig, name in ((signal.SIGINT, "ctrl_c"), (signal.SIGTERM, "sigterm")) + \
            (((signal.SIGHUP, "ssh_hangup"),) if hasattr(signal, "SIGHUP") else ()):
        signal.signal(sig, lambda *_, n=name: stop.set(n))
    cv2.setNumThreads(1)

    from .controllers import CONTROLLERS
    from .junction import load_plan_cache
    from .run import timing_profile
    mode = "sim" if args.sim else ("drive" if args.drive else "dry")
    out = Path(args.out) / f"{mode}_{args.controller}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)

    rig = SimRig(args, args.cmd_port) if args.sim else None
    if rig is None:
        from .world import Track
        from .vehicle import PRESETS
        track = Track()
        try:
            hint = start_pose(args, track, PRESETS["field_estimate"])
            print(describe_start(args, track, hint), flush=True)
        except ValueError as exc:
            ap.error(str(exc))
    else:
        hint = rig.hint
    print("preparing controller (motors untouched)...", flush=True)
    ctrl = CONTROLLERS[args.controller](args.direction, hint, timing_profile("cnn_pi"))
    if args.west_early_pivot:
        ctrl.enable_west_early_pivot()
    if args.first_south_entry:
        ctrl.first_south_entry = True
    if args.south_early_pivot:
        ctrl.enable_south_early_pivot()
    if args.outer_corner_guard:
        from .outer_corner_guard import OuterCornerGuard
        from drive_v4.core import MotorModel
        ctrl.outer_corner_guard = OuterCornerGuard(MotorModel(dict(ctrl.cfg["motor"])))
    if args.south_demo_route:
        ctrl.policy.demo_stage = "south"
    return_stop, previous_speed = None, 0.0
    if args.stop_on_return:
        from .return_stop import ReturnStop
        return_track = rig.track if rig else track
        return_direction = args.direction
        geometry = rig.params if rig else PRESETS["field_estimate"]
        return_stop = ReturnStop(return_track.start_zone(return_direction), geometry.front_cm, geometry.rear_cm)
        if not hasattr(ctrl, "_signed_velocity") or not return_stop.in_zone(hint):
            ap.error("--stop-on-return requires a junction controller starting in the right red zone facing the lap direction")
    # The controller's motion model must integrate the PWM really written (dry run: zero;
    # stop / watchdog: zero; clipping), not its proposal (GPT review 2026-11-11).
    defer = hasattr(ctrl, "on_applied")
    if defer:
        ctrl.defer_apply = True
    if not args.inline_map and hasattr(ctrl, "use_map_process"):
        print("starting the map process...", flush=True)
        ctrl.use_map_process(hint)
    if args.pivot_duty is not None:
        ctrl.PIVOT_DUTY = float(args.pivot_duty)
    if hasattr(ctrl, "CNN_MIXER"):
        ctrl.CNN_MIXER = args.cnn_mixer
    if args.stop_lead is not None:
        ctrl.STOP_LEAD_S = float(args.stop_lead)
    if args.turn_duty is not None:
        ctrl.TURN_DUTY = float(args.turn_duty)
    has_api = hasattr(ctrl, "push_direction")
    if has_api and load_plan_cache() is None:
        print("WARNING: no junction plan cache (python -m bench.junction --build-plans); junctions will stall", flush=True)
    (out / "manifest.json").write_text(json.dumps(dict(
        mode=mode, controller=args.controller, source=getattr(ctrl, "source", None), direction=args.direction,
        start_hint=hint.tolist(), args=vars(args), pivot_duty=getattr(ctrl, "PIVOT_DUTY", None),
        turn_duty=getattr(ctrl, "TURN_DUTY", None), stop_lead_s=getattr(ctrl, "STOP_LEAD_S", None),
        cnn_mixer=getattr(ctrl, "CNN_MIXER", None),
        lane_model=getattr(getattr(ctrl, "cnn", ctrl), "model", None),
        lane_model_sha256=getattr(getattr(ctrl, "cnn", ctrl), "sha256", None),
        junction_turn="single_90_pivot" if hasattr(ctrl, "_choose") else None,
        stop_policy="ctrl_c / sigterm / ssh_hangup / board_button / quit command / max_seconds"
                    + (" / returned_to_start" if return_stop else "")), indent=2, default=float))

    if args.vision and args.script:
        print("WARNING: --vision and --script both send sign commands; signs may act twice", flush=True)
    camera = motors = channel = saver = vision = None
    speed_scale = 1.0
    last_est = last_sxy = last_obs_age = last_capture = None
    if args.vision:
        from .vision_rules import SignalMap, at_demo_horn_point
        track_data = (rig.track if rig is not None else track).data
        signal_map = SignalMap(track_data)
        east_x = track_data["junctions"]["east"]["xy"][0]
    script = None
    script_spec = "red:S:1" if args.south_demo_route else args.script
    if script_spec is not None:
        from .pi_script import ScriptOrchestrator, parse
        from .world import Track as _Track
        script = ScriptOrchestrator(parse(script_spec, args.direction), _Track().data)
        if args.south_demo_route:
            script.events[0]["demo"] = True
        print("script:", [{k: v for k, v in e.items() if k != "done"} for e in script.events], flush=True)
    started, count, decisions_sent = False, 0, 0
    lat_est = 0.03
    try:
        if rig is not None:
            clock = rig.clock
        else:
            from picamera2 import Picamera2
            camera = Picamera2()
            camera.configure(camera.create_video_configuration(
                main={"size": (640, 480), "format": "RGB888"}, queue=False, buffer_count=4, controls={"FrameRate": 30}))
            if args.drive:
                motors = Motors(args.probe_dir, 0.66, stop)
            camera.start()
            started = True
            time.sleep(1.0)
            origin = time.clock_gettime(time.CLOCK_BOOTTIME) - 0.1
            clock = lambda: time.clock_gettime(time.CLOCK_BOOTTIME) - origin
            if motors is not None:
                motors.clock = clock
        channel = CommandChannel(args.cmd_port, motors, clock)
        if args.vision:
            from .vision import VisionLink
            print("starting the vision process...", flush=True)
            vision = VisionLink(args.cmd_port, out, args.vision_model, args.vision_fps, args.horn_pin,
                                args.vision_threads, args.vision_view)
        print(f"{mode.upper()} - commands on udp 127.0.0.1:{args.cmd_port}, stop with Ctrl+C / board button", flush=True)
        saver = FrameSaver()
        with (out / "steps.jsonl").open("w", buffering=1) as log:
            events = Events(args.event_port, log)
            t_start = None
            while not stop.event.is_set():
                if rig is not None:
                    image, capture = rig.capture()
                    if rig.scorer.end:
                        stop.set("sim_" + rig.scorer.end)
                        break
                else:
                    request = camera.capture_request()
                    try:
                        image = request.make_array("main")
                        meta = request.get_metadata()
                    finally:
                        request.release()
                    capture = meta["SensorTimestamp"] / 1e9 - origin
                t_start = capture if t_start is None else t_start
                if capture - t_start > args.max_seconds:
                    stop.set("max_seconds")
                    break
                upright = cv2.rotate(image, cv2.ROTATE_180)
                if vision is not None:
                    age = None if last_obs_age is None else last_obs_age + max(0, capture - last_capture)
                    eligible = signal_map.eligible(last_est, last_sxy, age)
                    demo_signal = args.south_demo_route and (
                        ctrl.policy.demo_stage == "center" or ctrl.visit == ("center", "S"))
                    demo_horn = None
                    if args.south_demo_route:
                        decision = ctrl.decision
                        demo_horn = (ctrl.policy.demo_stage == "outer" and decision is not None
                                     and (decision.junction, decision.came_from, decision.move) == ("east", "W", "left")
                                     and not ctrl.intr.held and at_demo_horn_point(last_est, last_sxy, age, east_x))
                    if vision.offer(upright, capture, count, eligible, demo_signal, demo_horn):
                        if hasattr(ctrl, "remember_arrow_frame"):
                            ctrl.remember_arrow_frame(count, capture, last_est, last_sxy)
                        if eligible and demo_signal:
                            script.remember_demo_signal(count, capture)
                if rig is not None and args.sim_alias_at is not None and capture >= args.sim_alias_at \
                        and hasattr(ctrl, "_rotate_map"):
                    ctrl._rotate_map(-1 if args.direction == "ccw" else 1)       # one road behind
                    events.send(t=capture, type="sim_alias_injected")
                    args.sim_alias_at = None
                now = clock()
                if motors is not None and defer:               # watchdog zeroed the motors meanwhile
                    for t_trip in motors.drain_trips():
                        ctrl.on_applied(t_trip, np.zeros(2))
                        events.send(t=now, type="watchdog_zero", at=t_trip)
                incoming = channel.drain()
                for t_cmd, command in incoming:
                    if command["kind"] == "demo_red_confirmed":
                        accepted = args.south_demo_route and script.confirm_demo_red(t_cmd, command["arg"])
                        events.send(t=now, type="ack" if accepted else "ignored", cmd=command["kind"],
                                    frame=command["arg"], command_id=command["command_id"])
                if script is not None:                          # scripted signs / lights from the map pose
                    if args.south_demo_route and ctrl.policy.demo_stage == "east":
                        script.ensure_demo_red(now)
                    watch = not args.south_demo_route or ctrl.policy.demo_stage == "center"
                    for kind, arg, reason in script.tick(now, last_est if watch else None, last_sxy):
                        if kind == "stop" and motors is not None:
                            motors.hold(True)
                        incoming.append((now, dict(kind=kind, arg=arg, reason=reason, command_id=None, source="script")))
                for t_cmd, c in incoming:
                    kind, arg, reason = c["kind"], c["arg"], c["reason"]
                    if kind == "demo_red_confirmed":
                        continue  # processed before the map fallback in this frame
                    ack = dict(cmd=kind, reason=reason, command_id=c["command_id"], received=t_cmd,
                               source=c.get("source", "udp"))
                    if kind == "quit":
                        stop.set("quit_command")
                    elif kind == "speed":                       # handled here, not by the controller
                        speed_scale = float(np.clip(arg, 0.5, 1.0))
                        events.send(t=now, type="ack", scale=speed_scale, **ack)
                    elif not has_api:
                        events.send(t=now, type="ignored", why="controller has no orchestrator API", **ack)
                    elif kind == "arrow_vote":
                        frame, move = arg
                        target = ctrl.accept_arrow_vote(now, frame, move) if hasattr(ctrl, "accept_arrow_vote") else None
                        events.send(t=now, type="ack" if target else "ignored", frame=frame,
                                    move=move, approach=target, why=getattr(ctrl, "arrow_rejection", None), **ack)
                    elif kind == "direction":
                        ctrl.push_direction(now, arg)
                        events.send(t=now, type="ack", move=arg, **ack)
                    elif kind == "stop":
                        if motors is not None and defer:       # the receiver already wrote zero at t_cmd
                            ctrl.on_applied(t_cmd, np.zeros(2))
                        ctrl.stop(now, reason)
                        events.send(t=now, type="ack", holds=sorted(ctrl.intr.holds), **ack)
                    elif kind in ("resume", "resume_all"):
                        if kind == "resume":
                            ctrl.resume(now, reason)
                        else:
                            ctrl.resume_all(now)
                        if motors is not None and not ctrl.intr.held:   # moves only when no hold is left
                            motors.hold(False)
                        events.send(t=now, type="ack", holds=sorted(ctrl.intr.holds), **ack)
                if stop.event.is_set():
                    break
                tic = time.perf_counter()
                done_est = (capture + 0.036) if rig is not None else (now + lat_est)
                try:
                    pwm, info = ctrl.step(upright, capture, done_est)
                except Exception as exc:                       # one bad frame is not a stop condition
                    pwm, info = np.zeros(2), {"reason": "frame_error", "error": f"{type(exc).__name__}: {exc}"}
                step_ms = (time.perf_counter() - tic) * 1e3
                if return_stop and getattr(ctrl, "lap_dir", return_direction) != return_direction:
                    return_direction = ctrl.lap_dir
                    return_stop.set_heading(return_track.start_zone(return_direction)[2])
                if return_stop and return_stop.sample(capture, info, previous_speed):
                    stop.set("returned_to_start")
                    pwm = np.zeros(2)
                    info.update(reason="returned_to_start", return_travel_cm=return_stop.travel_cm, return_direction=return_direction)
                if speed_scale < 1.0 and str(info.get("reason", "")).startswith("cnn"):
                    pwm = slow_pwm(pwm, speed_scale)            # lane following only, not junction moves
                    info["slow"] = speed_scale
                if rig is not None:
                    applied = rig.write(pwm, done_est)
                    write_at = done_est
                else:
                    applied = motors.write(pwm) if motors else [0.0, 0.0]   # dry: nothing moves
                    write_at = clock()
                    lat_est = 0.8 * lat_est + 0.2 * (write_at - now)
                if defer:                                      # the motion model gets the real output
                    ctrl.on_applied(write_at, applied)
                if return_stop:
                    previous_speed = ctrl._signed_velocity(applied)[0]
                if has_api and args.stop_after_junctions and len(ctrl.decisions) >= args.stop_after_junctions                         and not ctrl.active and ctrl.visit is None:
                    stop.set("junctions_done")
                if has_api:
                    for dec in ctrl.decisions[decisions_sent:]:
                        events.send(t=write_at, type="junction_decision", decision=dec)
                    decisions_sent = len(ctrl.decisions)
                last_est, last_sxy = info.get("est"), info.get("sxy")
                last_obs_age, last_capture = info.get("obs_age"), capture
                rec = dict(index=count, capture=capture, write=write_at, step_ms=step_ms,
                           sensor_to_write_ms=(write_at - capture) * 1e3, pwm=np.asarray(pwm).tolist(),
                           applied=applied, **info)
                if rig is not None:
                    rec["truth"] = rig.car.pose.tolist()
                log.write(json.dumps(rec, default=float) + "\n")
                if args.save_every and count % args.save_every == 0:
                    saver.put(out / f"{count:05d}.jpg", upright)
                if count % 15 == 0:
                    m = info.get("mission") or {}
                    print(json.dumps({"f": count, "t": round(capture, 1), "mode": info.get("reason"),
                                      "phase": info.get("phase"), "pwm": [round(v, 2) for v in np.asarray(pwm)],
                                      "w": round(float(info.get("w_map") or 0), 2), "sxy": round(float(info.get("sxy") or 0), 2),
                                      "last": m.get("last"), "queue": m.get("queue"), "held": m.get("held"),
                                      "ms": round(step_ms), "slow": speed_scale if speed_scale < 1 else None}),
                          flush=True)
                count += 1
    except Exception as exc:
        stop.set(f"error:{type(exc).__name__}:{exc}")
        import traceback
        traceback.print_exc()
    finally:
        if vision is not None:
            vision.close()
        if motors:
            motors.close()
        if getattr(ctrl, "worker", None) is not None:
            ctrl.worker.close()
        if channel:
            channel.close()
        if saver is not None:
            saver.close()
        if started:
            camera.stop()
        if camera is not None:
            camera.close()
        summary = dict(output=str(out), stop_reason=stop.reason or "loop_exit", frames=count, mode=mode,
                       script=None if script is None else dict(spec=script_spec, fired=script.log,
                                                               not_fired=[{k: v for k, v in e.items() if k != "done"}
                                                                          for e in script.events if not e["done"]]),
                       direction_changes=getattr(ctrl, "direction_changes", None),
                       corners=getattr(ctrl, "corners", None), side_fixes=getattr(ctrl, "side_fixes", None),
                       vision=None if vision is None else dict(model=args.vision_model, frames_offered=vision.offered),
                       frames_saved=getattr(saver, "saved", 0), frames_dropped=getattr(saver, "dropped", 0),
                       decisions=getattr(ctrl, "decisions", None),
                       policy_log=getattr(getattr(ctrl, "policy", None), "log", None),
                       interrupts=getattr(getattr(ctrl, "intr", None), "log", None))
        if rig is not None:
            s = rig.scorer.summary(rig.scorer.end or "stopped")
            summary.update(sim=dict(outcome=s["outcome"], min_margin_cm=s["min_margin_cm"], passages=s["passages"],
                                    stop_lines=s["stop_lines"], orchestrator=rig.orch.log))
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps({k: summary[k] for k in ("output", "stop_reason", "frames")} |
                         ({"sim": summary["sim"]["outcome"], "passages": [f"{p['junction']}:{p['came_from']}->{p['exit_arm']}"
                                                                          for p in summary["sim"]["passages"]]}
                          if rig is not None else {}), default=float), flush=True)


if __name__ == "__main__":
    main()
