"""hyb2m: a whole run with junctions (2026-11-11).

hyb2 on every road; at each junction the driving code itself notices the arrival from
its map pose (no trigger line exists before a junction), asks the junction policy
(drive_v4/junction_policy.py: queued orchestrator command if it fits, default
otherwise) and executes the movement with hyb2j's junction logic.

Orchestrator interface (called by the bench's scripted orchestrator, on the car by
the real one):
    push_direction(t, "left" | "right" | "straight")   one sign -> one queued command
    stop(t) / resume(t)                                 interrupt: zero output / continue
"""
import importlib.util
import json
import math
from collections import Counter, deque

import numpy as np

from .controllers import AUTOMOBILE, CONTROLLERS, DirectV2, HybridCNN, VENDOR_V4
from .controllers_junction import HybridJunction


def _load_policy():
    # drive_v4/junction_policy.py from the working tree (pure logic; the pinned v4 copy
    # on sys.path predates it and shares the package name)
    spec = importlib.util.spec_from_file_location("junction_policy", AUTOMOBILE / "drive_v4" / "junction_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HybridMission(HybridJunction):
    # The outer T and incoming arm reached from each exit of the central crossroad.
    CENTER_EXIT_MERGE = {"E": ("east", "W"), "W": ("west", "E"),
                         "N": ("north", "S"), "S": ("south", "N")}
    SIDE_JUNCTION = {"E": "east", "W": "west", "N": "north", "S": "south"}
    ENTER_CM = 34.0          # decide here: = hyb2j's commit point (route starts 45 cm out, TRAVERSE at 12)
    ARRIVE_LAT_CM, ARRIVE_HEAD_DEG, ARRIVE_SXY = 9.0, 35.0, 2.0
    LEAVE_CM = 40.0          # movement done once the car is this far out along the exit arm
    INNER_ROUTE_CM = 110.0
    # Which outer road the car is on, counted from corners (field 2026-11-11 17:52: the map
    # lost the car at a corner and relocalized one road behind; the track looks the same
    # on every side, so it stayed a quarter lap off and every junction was the wrong one).
    # A corner = the applied commands turn >= CORNER_DEG the lap way within CORNER_WINDOW_S;
    # one per CORNER_BLOCK_S (a 90 deg corner crossed the threshold twice). On the five
    # field runs this found every corner once, nothing else. If the map sits on another
    # road for SIDE_FIX_S, its pose is rotated about the track centre to the counted road.
    SIDES_CCW = ("E", "N", "W", "S")
    CORNER_DEG, CORNER_WINDOW_S, CORNER_BLOCK_S, SIDE_FIX_S = 45.0, 5.0, 8.0, 3.0

    def __init__(self, direction, start_hint, timing):
        super().__init__(direction, start_hint, timing)              # no route: inactive until a junction
        jp = _load_policy()
        self.ARMS = jp.ARMS
        m = json.loads((VENDOR_V4 / "drive_v4" / "config" / "map_v4.json").read_text(encoding="utf-8"))
        self.junctions = m["junctions"]
        self.policy, self.intr = jp.JunctionPolicy(self.junctions, direction), jp.Interrupt()
        d = self.driver
        self.outer_route, self.outer_curv = d.route, d.map._curvature_at
        # Both lap directions: a merge can turn the car the other way round the loop
        # (e.g. cw, then 'left' at a T merge = ccw from then on). The map's outer route and
        # the next merge default must follow the way the car really goes (field 2026-11-11).
        from drive_v4.route import with_lane_offsets
        other = "ccw" if direction == "cw" else "cw"
        self.outer_routes = {direction: d.route, other: with_lane_offsets(d.track, d.track.outer_route(other))}
        self.lap_dir = direction
        self.visit, self.decision, self.decisions, self.plan_cache = None, None, [], {}
        self.arrow_frames = {}
        self.arrow_votes = deque(maxlen=128)
        self.direction_changes = []
        self.side = self._side_of(np.asarray(start_hint, float)[:2])     # None: not on the outer loop
        self.turn_hist, self.corner_block, self.side_bad_since = [], -1e9, None
        self.corners, self.side_fixes = [], []
        self.first_south_entry = False
        self.start_route = self._inner_start_route(np.asarray(start_hint, float))
        if self.start_route is not None:      # started on an inner road (field 16:47: the outer
            self._set_route(self.start_route)  # route made the map relocalize onto the outer road)
        from .vehicle import PRESETS, Vehicle
        self.rim = Vehicle(PRESETS["field_estimate"], np.zeros(3)).footprint()    # measured body (all presets)
        from .junction import load_plan_cache                # load before driving, not at the first junction
        self.plan_cache = {k: v[:2] for k, v in (load_plan_cache() or {}).items()}
        self.source = self.source + " + mission (junction policy, stop/resume interrupt)"

    # --- orchestrator API -----------------------------------------------------------
    def push_direction(self, t, move):
        self.policy.push(t, move)

    def stop(self, t, reason="orchestrator"):
        self.intr.stop(t, reason)

    def resume(self, t, reason="orchestrator"):
        self.intr.resume(t, reason)

    def resume_all(self, t):
        self.intr.resume_all(t)

    # --- helpers --------------------------------------------------------------------
    def _plans(self, j, arm, move):
        """Precomputed (bench/world/junction_plans.pkl, python -m bench.junction --build-plans);
        computing on the fly costs seconds per junction (too slow while driving on the Pi)."""
        from .junction import load_plan_cache, make_route, pivot_plan
        key = (j, arm, move)
        if not self.plan_cache:
            self.plan_cache = {k: v[:2] for k, v in (load_plan_cache() or {}).items()}
        if key not in self.plan_cache:
            route, _ = make_route(j, arm, move, self.rim)
            plans = None if move == "straight" else dict(pivot=pivot_plan(j, arm, move, self.rim))
            self.plan_cache[key] = (route, plans)
        return self.plan_cache[key]

    def enable_west_early_pivot(self):
        """Replace only the west inner-road left merge plan for this run."""
        from .junction import movement, pivot_plan
        from .world import Track
        key = ("west", "E", "left")
        route, plans = self._plans(*key)
        _, entry = self._plans("west", "S", "right")
        track = Track()
        _, incoming, _, _ = movement(*key, track)
        point = np.asarray(entry["pivot"]["P"]) - 2.0 * incoming
        pivot = pivot_plan(*key, self.rim, track, fixed_point=point)
        self.plan_cache[key] = (route, dict(plans, pivot=pivot, split=None, arcs=[]))

    def enable_south_early_pivot(self):
        """Stop 1 cm earlier for the clockwise outer-to-inner south entry."""
        from .junction import movement, pivot_plan
        from .world import Track
        key = ("south", "E", "right")
        route, plans = self._plans(*key)
        track = Track()
        _, incoming, _, _ = movement(*key, track)
        center = np.asarray(self.junctions["south"]["xy"])
        original = np.asarray(plans["pivot"]["P"])
        # Anchor the along-road offset to the junction for repeated setup.
        point = original - ((original - center) @ incoming + 1.0) * incoming
        pivot = pivot_plan(*key, self.rim, track, fixed_point=point)
        self.plan_cache[key] = (route, dict(plans, pivot=pivot, split=None, arcs=[]))

    def _arrival(self, pose, sxy, max_distance=None):
        distance = self.ENTER_CM if max_distance is None else max_distance
        if sxy > self.ARRIVE_SXY:
            return None
        for j, jd in self.junctions.items():
            rel = pose[:2] - np.asarray(jd["xy"], float)
            for arm in jd["arms"]:
                a = np.asarray(self.ARMS[arm])
                along, lat = float(rel @ a), abs(float(rel @ np.array([a[1], -a[0]])))
                head = math.atan2(-a[0], -a[1])                         # travelling toward the centre
                dh = abs((pose[2] - head + math.pi) % (2 * math.pi) - math.pi)
                if 0 < along <= distance and lat < self.ARRIVE_LAT_CM and dh < math.radians(self.ARRIVE_HEAD_DEG):
                    return j, arm
        return None

    def _center_exit_merge(self):
        if self.visit and self.visit[0] == "center" and self.phase == "EXIT":
            return self.CENTER_EXIT_MERGE[self.decision.exit_arm]
        return None

    def remember_arrow_frame(self, frame, capture, pose, sxy):
        # Only frames handed to the vision worker can produce a vote. Keep a short
        # history for the asynchronous result, with the approach at image acquisition.
        self.arrow_frames = {i: v for i, v in self.arrow_frames.items() if capture - v[0] <= 1.0}
        if pose is None or sxy is None or not math.isfinite(sxy) or not np.isfinite(pose).all() or sxy > self.ARRIVE_SXY:
            self.arrow_frames[frame] = (capture, None, "no_reliable_pose")
            return
        distance = 70.0
        expected = None
        if self.active:
            expected = self._center_exit_merge()
            if expected is None:
                self.arrow_frames[frame] = (capture, None, "junction_movement_in_progress")
                return
            # A merge sign can leave view before the car clears the center visit.
            origin = np.asarray(self.junctions["center"]["xy"])
            distance = np.linalg.norm(self.junctions[expected[0]]["xy"] - origin)
        target = self._arrival(np.asarray(pose), sxy, max_distance=distance)
        if target is None and not self.active and self.side in self.SIDE_JUNCTION:
            # A sign can be visible immediately after the preceding corner.
            # Extend only along the counted outer side, up to its incoming corner.
            ahead = self._arrival(np.asarray(pose), sxy, max_distance=math.inf)
            if ahead and ahead[0] == self.SIDE_JUNCTION[self.side] and self.policy.kind(*ahead) == "outer_T":
                corner_side = self.SIDE_JUNCTION[ahead[1]]
                arm = np.asarray(self.ARMS[ahead[1]])
                if (np.asarray(pose[:2]) - self.junctions[corner_side]["xy"]) @ arm <= 0:
                    target = ahead
        if expected and target != expected:
            self.arrow_frames[frame] = (capture, None, "outside_expected_merge_approach")
            return
        if target and target != self.visit and target[0] != "center":
            self.arrow_frames[frame] = (capture, target, None)
        else:
            self.arrow_frames[frame] = (capture, None, "outside_open_T_approach")

    def accept_arrow_vote(self, now, frame, move):
        item = self.arrow_frames.pop(frame, None)
        if item is None:
            self.arrow_rejection = "no_pending_approach_for_frame"
            return None
        capture, target, why = item
        if now - capture > 1.0:
            self.arrow_rejection = "frame_expired"
            return None
        if why:
            self.arrow_rejection = why
            return None
        if target == self.visit or (self.active and target != self._center_exit_merge()):
            self.arrow_rejection = "visit_changed"
            return None
        self.arrow_rejection = None
        self.arrow_votes.append((capture, target, move))
        return target

    def take_arrow(self, now, hit):
        from .vision_rules import ARROW_MIN_VOTES, ARROW_MAJORITY
        votes = Counter(move for t, target, move in self.arrow_votes if target == hit and now - t <= 8.0)
        self.arrow_votes.clear()
        self.arrow_frames.clear()  # in-flight results cannot cross this decision
        arrow, self.arrow_evidence = self.policy.interpret_votes(now, hit, votes, ARROW_MIN_VOTES, ARROW_MAJORITY)
        return arrow

    @staticmethod
    def _inner_start_route(pose):
        """Centre line of the inner road the start pose is on (None if on the outer loop)."""
        x, y, yaw = pose
        a = np.array([math.sin(yaw), math.cos(yaw)])
        if abs(x) < 9.25 and abs(y) < 73.0 and abs(a[1]) > 0.7:          # inner vertical road
            p0, a = np.array([0.0, y]), np.array([0.0, math.copysign(1.0, a[1])])
        elif abs(y) < 10.5 and abs(x) < 74.0 and abs(a[0]) > 0.7:        # inner horizontal road
            p0, a = np.array([x, 0.0]), np.array([math.copysign(1.0, a[0]), 0.0])
        else:
            return None
        return p0 + np.arange(-20.0, 130.0, 1.0)[:, None] * a

    @staticmethod
    def _lap_dir_of(xy, a):
        """cw or ccw for travelling along the outer road at xy in direction a (map frame,
        north up: cw goes east on the north road, south on the east road, west on the
        south road, north on the west road)."""
        x, y = xy
        if abs(y) >= abs(x):
            cw = np.array([1.0, 0.0]) if y > 0 else np.array([-1.0, 0.0])
        else:
            cw = np.array([0.0, -1.0]) if x > 0 else np.array([0.0, 1.0])
        return "cw" if float(cw @ a) > 0 else "ccw"

    @staticmethod
    def _side_of(xy):
        x, y = float(xy[0]), float(xy[1])
        if abs(x) > 60 and abs(y) > 60:
            return None                                   # a corner: no side
        if abs(x) > 70:
            return "E" if x > 0 else "W"
        if abs(y) > 70:
            return "N" if y > 0 else "S"
        return None                                       # inside: inner roads

    def _rotate_map(self, q):
        """Rotate the map's belief by q quarter turns counter-clockwise about the track
        centre (the track is the same on every side up to a few cm)."""
        from .map_worker import rotate_estimator
        rotate_estimator(self.driver.map.est, q)
        if self.worker is not None:
            self.worker.send(("rotate", int(q)))

    def _track_side(self, done_s, pose):
        """Corner counting on the outer loop and the map side check."""
        dt = 0.0 if getattr(self, "_side_t", None) is None else done_s - self._side_t
        self._side_t = done_s
        if self.side is None or self.active or self.intr.held:
            self.turn_hist = []
            return
        om = self._signed_velocity(self.last_out)[1]
        self.turn_hist.append((done_s, om * dt))
        self.turn_hist = [h for h in self.turn_hist if h[0] > done_s - self.CORNER_WINDOW_S]
        sgn = 1.0 if self.lap_dir == "cw" else -1.0       # bench yaw: + = clockwise
        if done_s > self.corner_block and sgn * sum(h[1] for h in self.turn_hist) >= math.radians(self.CORNER_DEG):
            i = self.SIDES_CCW.index(self.side)
            self.side = self.SIDES_CCW[(i + (1 if self.lap_dir == "ccw" else -1)) % 4]
            self.corners.append(dict(t=done_s, side=self.side))
            self.turn_hist, self.corner_block, self.side_bad_since = [], done_s + self.CORNER_BLOCK_S, None
            return
        ms = self._side_of(pose[:2])
        if ms is None or ms == self.side:
            self.side_bad_since = None
            return
        self.side_bad_since = done_s if self.side_bad_since is None else self.side_bad_since
        if done_s - self.side_bad_since >= self.SIDE_FIX_S:
            q = (self.SIDES_CCW.index(self.side) - self.SIDES_CCW.index(ms)) % 4
            self._rotate_map(q)
            self.side_fixes.append(dict(t=done_s, map_side=ms, counted_side=self.side, quarter_turns_ccw=q,
                                        pose_before=[float(v) for v in pose]))
            self.side_bad_since = None

    def use_map_process(self, pose):
        super().use_map_process(pose)
        if self.start_route is not None:
            self.worker.send(("route", np.asarray(self.start_route, float)))

    def _road_after(self, j, exit_arm):
        """Route for the road after the junction: the outer loop again, or an inner road line."""
        d = self.driver
        on_outer = j != "center" and self.policy.kind(j, exit_arm) == "outer_T"   # not the T's inner arm
        self.side = {"east": "E", "north": "N", "west": "W", "south": "S"}.get(j) if on_outer else None
        self.turn_hist, self.side_bad_since = [], None
        if on_outer:
            new_dir = self._lap_dir_of(self.junctions[j]["xy"], np.asarray(self.ARMS[exit_arm]))
            if new_dir != self.lap_dir:
                self.direction_changes.append(dict(t=self.last_done, junction=j, exit_arm=exit_arm,
                                                   old=self.lap_dir, new=new_dir))
                self.lap_dir = new_dir
                self.policy.lap_direction = new_dir                  # merge defaults follow it
            d.route = d.map.route = self.outer_routes[new_dir]
            d.map._curvature_at = self.outer_curv
            if self.worker is not None:
                self.worker.send(("route_outer", new_dir))
        else:
            c, a = np.asarray(self.junctions[j]["xy"], float), np.asarray(self.ARMS[exit_arm])
            self._set_route(c + np.arange(0.0, self.INNER_ROUTE_CM, 1.0)[:, None] * a)
        return on_outer

    # --- one step ---------------------------------------------------------------------
    def _decide_visit(self, t, hit):
        force_entry = (self.first_south_entry and len(self.corners) == 1
                       and self.corners[0]["side"] == self.side == "S"
                       and hit in (("south", "E"), ("south", "W")))
        decision = self.policy.decide(t, *hit, arrow=self.take_arrow(t, hit), force_entry=force_entry,
                                      arrow_evidence=self.arrow_evidence)
        if force_entry:
            self.first_south_entry = False
        return decision

    def step(self, image, capture_s, done_s):
        d = self.driver
        if self.intr.held:
            out, info = HybridCNN.step(self, image, capture_s, done_s)    # map worker keeps observing
            dt = 1 / 30 if self.last_done is None else done_s - self.last_done
            self.last_done = done_s
            for k in ("sub_since", "hold_since"):                          # freeze the movement's timers
                if getattr(self, k, None) is not None:
                    setattr(self, k, getattr(self, k) + dt)
            z = np.zeros(2)
            self._apply(done_s, z)
            self.last_out = z
            info.update(reason="interrupt_stop", phase=getattr(self, "phase", None) if self.active else None,
                        sub=getattr(self, "sub", None) if self.active else None, mission=self._state())
            return z, info
        import time as _t
        tic = _t.perf_counter()
        pose = np.asarray(d.map.pose_at(done_s), float)
        _, sxy = d.map.weight()
        if self.visit is not None and not self.active:
            if np.linalg.norm(pose[:2] - np.asarray(self.junctions[self.visit[0]]["xy"])) > self.LEAVE_CM + 15:
                self.visit = None
        if not self.active and self.visit is None:
            hit = self._arrival(pose, sxy)
            if hit is not None:
                self.visit = hit
                dec = self._decide_visit(done_s, hit)
                self.decision = dec
                record = dict(t=done_s, **vars(dec))
                self.decisions.append(record)
                if dec.move != "straight":
                    route, plans = self._plans(dec.junction, dec.came_from, dec.move)
                    record.update(turn_plan="pivot", pivot_xy=plans["pivot"]["P"],
                                  target_yaw_rad=plans["pivot"]["h_out"])
                    self.begin(route, plans)
        ms_pre = (_t.perf_counter() - tic) * 1e3
        out, info = super().step(image, capture_s, done_s)
        info["ms_mission_pre"] = ms_pre
        if self.active and self.phase == "EXIT":
            j, ex = self.decision.junction, self.decision.exit_arm
            rel = np.asarray(d.map.pose_at(done_s)[:2]) - np.asarray(self.junctions[j]["xy"], float)
            if rel @ np.asarray(self.ARMS[ex]) >= self.LEAVE_CM:
                self.active = False
                self._road_after(j, ex)
        self._track_side(done_s, np.asarray(d.map.pose_at(done_s), float))
        info.update(mission=self._state())
        return out, info

    def _state(self):
        dec = self.decision
        return dict(active=self.active, visit=self.visit, held=self.intr.held, lap=self.lap_dir, side=self.side,
                    side_fixes=len(self.side_fixes),
                    last=None if dec is None else f"{dec.junction}:{dec.came_from}->{dec.move}({dec.source})",
                    queue=[c["move"] for c in self.policy.queue])


class DirectV2Mission(HybridMission):
    LANE_CNN = DirectV2
    LANE_LABEL = "direct_v2"
    CNN_MIXER = "direct"

    def _lane_command(self, image, capture_s, done_s):
        duty_output, curvature_output = self.cnn.predict(image)
        mean = 0.66 * float(np.clip(duty_output, 0.0, 1.0))
        # Network curvature is positive left. The motor allocator is positive right.
        curvature = float(np.clip(-0.095 * float(curvature_output), -0.085, 0.085))
        info = dict(direct_mean_duty=mean, direct_curvature=curvature)
        if mean < 0.05:
            return np.zeros(2), info
        motor, alloc = self.driver.motor, self.cnn_alloc
        alloc.gain_left, alloc.gain_right, alloc.floor_raise = motor.gain_left, motor.gain_right, motor.floor_raise
        pwm, _ = alloc.mix(mean, curvature, self.CNN_TOP)
        return np.asarray(pwm, float), info


CONTROLLERS["hyb2m"] = HybridMission
CONTROLLERS["hyb2m-direct-v2"] = DirectV2Mission
