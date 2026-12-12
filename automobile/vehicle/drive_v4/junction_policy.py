"""Junction decisions and orchestrator commands for the driving code (2026-11-11).

No motors, camera or GPIO here: pure logic, the same on the Pi and in the bench.

Division of work (user, 2026-11-11):
  * signs, lights and the pink-line / crosswalk triggers belong to the vision team and
    the orchestrator. The driving code only
      - keeps a queue of direction commands (one per sign; signs stand on the right),
      - notices by itself, from its map pose, that it reaches a junction (there is no
        trigger line before a junction), offers the movements that exist there, and
        takes the queued command if it fits, the default otherwise,
      - stops on an interrupt and resumes on the next (stop sign: the orchestrator
        sends stop, waits 3 s, sends resume; red light: stop, green: resume).
  * not every junction has a sign (one sign per kind on the course), so every
    junction needs a default:
      - arriving on the outer road at a T junction: straight (stay on the loop)
      - arriving from an inner road at a T junction on the outer road: turn the way
        the lap goes (cw -> right, ccw -> left), i.e. merge back into the loop
      - the central crossroad: always right (course rule); direction commands are
        not used there and stay queued
  * an unfinished run is the worst outcome: a missing command never stops the car.
"""
from collections import Counter
from dataclasses import dataclass, field
import math

ARMS = {"N": (0.0, 1.0), "E": (1.0, 0.0), "S": (0.0, -1.0), "W": (-1.0, 0.0)}
MOVES = ("straight", "left", "right")


def _arm_of(d):
    return min(ARMS, key=lambda k: math.hypot(ARMS[k][0] - d[0], ARMS[k][1] - d[1]))


def exit_arm(came_from, move):
    """Arm the car leaves through when it arrives on `came_from` and does `move`."""
    dx, dy = -ARMS[came_from][0], -ARMS[came_from][1]            # travel direction
    d = {"straight": (dx, dy), "left": (-dy, dx), "right": (dy, -dx)}[move]
    return _arm_of(d)


@dataclass
class Decision:
    junction: str
    came_from: str
    options: list
    move: str
    exit_arm: str
    source: str                 # "command" / "default" / "rule"
    note: str = ""
    command: object = None
    arrow_evidence: object = None


@dataclass
class JunctionPolicy:
    junctions: dict                       # map_v4.json "junctions": name -> {xy, arms}
    lap_direction: str = "cw"             # cw / ccw
    centre: str = "center"
    max_command_age_s: float = 30.0       # a sign's command is for the next junction or two, not later
    queue: list = field(default_factory=list)
    log: list = field(default_factory=list)
    demo_stage: str = None       # south -> center -> east -> outer, only in the fixed CW demo

    # --- commands from the orchestrator ------------------------------------------
    def push(self, t, move, source="sign"):
        if move not in MOVES:
            raise ValueError(f"direction command must be one of {MOVES}")
        self.queue.append(dict(t=float(t), move=move, source=source))
        self.log.append(dict(t=float(t), event="command_queued", move=move, source=source))

    # --- geometry ----------------------------------------------------------------
    def kind(self, junction, came_from):
        """'crossroad', 'outer_T' (arriving along the outer road) or 'inner_T' (arriving from an inner road)."""
        if junction == self.centre:
            return "crossroad"
        x, y = self.junctions[junction]["xy"]
        inner = _arm_of((-x, -y))                                  # the arm pointing to the centre
        return "inner_T" if came_from == inner else "outer_T"

    def options(self, junction, came_from):
        arms = self.junctions[junction]["arms"]
        return [m for m in MOVES if exit_arm(came_from, m) in arms and exit_arm(came_from, m) != came_from]

    def default(self, junction, came_from):
        k = self.kind(junction, came_from)
        if k == "crossroad":
            return "right", "rule"
        if k == "outer_T":
            return "straight", "default"
        return ("right" if self.lap_direction == "cw" else "left"), "default"

    def interpret_votes(self, now, hit, votes, min_votes, majority):
        """Resolve a single approach's votes using the legal exits on that arm."""
        evidence = dict(votes=dict(votes), result="no_votes")
        if not votes:
            return None, evidence
        total = sum(votes.values())
        options = self.options(*hit)
        turns = [m for m in options if m != "straight"]
        counts = votes
        interpretation = "merge_direction"
        if "straight" in options and len(turns) == 1:
            counts = Counter({turns[0]: votes["left"] + votes["right"], "straight": votes["straight"]})
            interpretation = "turn_on_only_branch"
        move, n = counts.most_common(1)[0]
        if move not in options:
            result = "unavailable_direction"
        elif n < min_votes:
            result = "insufficient_votes"
        elif n / total < majority:
            result = "no_majority"
        else:
            result = "accepted"
        evidence.update(result=result, candidate=move, interpretation=interpretation)
        if result == "accepted":
            return dict(t=now, move=move, source="vision_approach", junction=hit[0], arm=hit[1],
                        votes=dict(votes), interpretation=interpretation), evidence
        return None, evidence

    def demo_target(self, hit):
        """Only these ordered visits have a staged instruction."""
        stage = {"south": ("E", "right", "center"), "center": ("S", "right", "east"),
                 "east": ("W", "left", "outer")}.get(self.demo_stage)
        if stage and hit == (self.demo_stage, stage[0]):
            return stage[1:]
        return None

    def approach_votes(self, now, hit, votes, min_votes, majority):
        arrow, evidence = self.interpret_votes(now, hit, votes, min_votes, majority)
        target = self.demo_target(hit)
        if arrow or self.queue or not target or hit[0] == self.centre:
            return arrow, evidence
        move, _ = target
        combined = votes.copy()
        # Add only enough votes to reach the ordinary threshold, capped at one quorum.
        # Keep the original counts and rejection reason available in the decision log.
        for added in range(1, min_votes + 1):
            combined[move] += 1
            candidate, _ = self.interpret_votes(now, hit, combined, min_votes, majority)
            if candidate and candidate["move"] == move:
                candidate.update(source="demo_votes", real_votes=dict(votes), added_votes={move: added})
                evidence = dict(evidence, demo_votes={move: added})
                return candidate, evidence
        return None, dict(evidence, demo_votes_tried={move: min_votes})

    # --- the decision, taken once per junction visit -----------------------------
    def decide(self, t, junction, came_from, arrow=None, *, force_entry=False, arrow_evidence=None):
        opts = self.options(junction, came_from)
        move, source = self.default(junction, came_from)
        note, used = "", None
        for c in [c for c in self.queue if t - c["t"] > self.max_command_age_s]:
            self.log.append(dict(t=float(t), event="command_expired", move=c["move"], queued_t=c["t"]))
        self.queue = [c for c in self.queue if t - c["t"] <= self.max_command_age_s]
        if arrow and (arrow["junction"], arrow["arm"]) != (junction, came_from):
            arrow = None
        if self.kind(junction, came_from) != "crossroad" and (self.queue or arrow):
            c = self.queue.pop(0) if self.queue else arrow
            if c["move"] in opts:
                move, source, used = c["move"], "command", c
            else:
                note, used = f"command {c['move']} not possible here (options {opts}); default used", c
        if force_entry and junction == "south" and self.kind(junction, came_from) == "outer_T":
            move, = (option for option in opts if option != "straight")
            source, note = "first_south_entry", "one-time entry after first outer corner"
        if self.demo_stage:
            target = self.demo_target((junction, came_from))
            required, _ = self.default(junction, came_from)
            if target:
                required, self.demo_stage = target
            if move != required:
                note = f"course requires {required}; ordinary decision was {move} ({source})"
                move, source = required, "demo_override"
            elif used and used.get("source") == "demo_votes":
                source = "demo_votes"
        if move not in opts:                                       # map has no such exit: never stop
            note += f" default {move} impossible; took {opts[0]}"
            move = opts[0]
        d = Decision(junction, came_from, opts, move, exit_arm(came_from, move), source, note.strip(), used, arrow_evidence)
        self.log.append(dict(t=float(t), event="junction_decision", **d.__dict__))
        return d


@dataclass
class Interrupt:
    """Stop / resume from the orchestrator, one hold per reason (e.g. "stop_sign",
    "red_light"): resuming one reason does not release another (GPT review 2026-11-11:
    a STOP sign's resume must not release a red light that came in meanwhile). While any
    hold is active the driver sends zero output and freezes its own phase timers; when the
    last one is released it continues where it was."""
    holds: dict = field(default_factory=dict)          # reason -> time the hold started
    log: list = field(default_factory=list)

    @property
    def held(self):
        return bool(self.holds)

    @property
    def since(self):
        return min(self.holds.values()) if self.holds else None

    def stop(self, t, reason="orchestrator"):
        if reason not in self.holds:                    # a repeated stop keeps the first time
            self.holds[reason] = float(t)
            self.log.append(dict(t=float(t), event="stop", reason=reason, active=sorted(self.holds)))

    def resume(self, t, reason="orchestrator"):
        if reason in self.holds:
            began = self.holds.pop(reason)
            self.log.append(dict(t=float(t), event="resume", reason=reason, held_s=float(t) - began,
                                 still_held=sorted(self.holds)))
        else:
            self.log.append(dict(t=float(t), event="resume_ignored", reason=reason, why="no such hold",
                                 still_held=sorted(self.holds)))

    def resume_all(self, t, reason="operator"):
        for r in list(self.holds):
            self.resume(t, r)
        self.log.append(dict(t=float(t), event="resume_all", reason=reason))
