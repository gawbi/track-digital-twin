import json
import unittest
from collections import deque
from math import pi
from types import SimpleNamespace
import numpy as np

from .controllers import HybridMission
from .controllers_mission import _load_policy
from .pi_run import parse_command
from .vision_rules import Rules
from .world import Track


class ApproachArrowTests(unittest.TestCase):
    def setUp(self):
        self.ctrl = HybridMission.__new__(HybridMission)
        jp = _load_policy()
        self.ctrl.junctions, self.ctrl.ARMS = Track().data["junctions"], jp.ARMS
        self.ctrl.policy = jp.JunctionPolicy(self.ctrl.junctions, "ccw")
        self.ctrl.active, self.ctrl.visit = False, None
        self.ctrl.side = None
        self.ctrl.arrow_frames, self.ctrl.arrow_votes = {}, deque(maxlen=128)
        self.rules = Rules()

    def vote(self, index, move="left", pose=None):
        t = 0.12 * index
        self.ctrl.remember_arrow_frame(index, t, [-87, 48, pi] if pose is None else pose, 0.5)
        cmd, = self.rules.update(t, [dict(name=move, score=.9, box=[60, 20, 50, 50])], frame=index)
        parsed = parse_command(json.dumps(cmd).encode())
        return self.ctrl.accept_arrow_vote(t + .05, *parsed["arg"])

    def decide(self, target):
        arrow = self.ctrl.take_arrow(2, target)
        return self.ctrl.policy.decide(2, *target, arrow=arrow)

    def test_turn_is_taken_at_this_approach_and_never_carried_forward(self):
        for i in range(5):
            self.assertEqual(self.vote(i), ("west", "N"))
        self.ctrl.remember_arrow_frame(8, 1, [-87, 36, pi], 0.5)
        self.assertEqual(self.decide(("west", "N")).move, "left")
        self.assertIsNone(self.ctrl.accept_arrow_vote(1.4, 8, "left"))
        self.assertEqual(self.decide(("south", "W")).move, "straight")

    def test_only_branch_resolves_turn_votes_but_not_turn_vs_straight(self):
        for i in range(4):
            self.vote(i)
        self.assertEqual(self.decide(("north", "E")).move, "straight")
        for i in range(4):
            self.vote(i, "right")
        self.assertEqual(self.decide(("west", "N")).move, "left")
        for i, move in enumerate(["right", "right", "left", "left"]):
            self.vote(i, move)
        self.assertEqual(self.decide(("west", "N")).move, "left")
        for i, move in enumerate(["right", "straight", "left", "straight"]):
            self.vote(i, move)
        self.assertEqual(self.decide(("west", "N")).move, "straight")

    def test_both_directions_and_two_turn_merge(self):
        for hit, expected in [(("north", "W"), "right"), (("north", "S"), None)]:
            self.ctrl.arrow_votes.extend((1, hit, m) for m in ["left", "right", "left", "right"])
            arrow = self.ctrl.take_arrow(2, hit)
            self.assertEqual(arrow["move"] if arrow else None, expected)

    def test_late_frame_and_frame_after_commit(self):
        self.ctrl.remember_arrow_frame(1, 1, [-87, 48, pi], 0.5)
        self.assertIsNone(self.ctrl.accept_arrow_vote(3, 1, "left"))
        self.ctrl.visit = ("west", "N")
        self.assertIsNone(self.vote(2))

    def test_outer_road_collects_after_corner_before_commit(self):
        c = self.ctrl
        pose = [74, -84, -pi/2]
        c.side = "E"
        self.assertIsNone(self.vote(1, "right", pose))
        c.side = "S"
        self.assertIsNone(self.vote(2, "right", [89, -84, -pi/2]))
        self.assertIsNone(c._arrival(np.asarray(pose), .5))
        for i in range(3, 6):
            self.assertEqual(self.vote(i, "right", pose), ("south", "E"))
        self.assertEqual(self.decide(("south", "E")).move, "right")

    def test_edge_needs_readable_bend_and_light_timer_cannot_hide_a_merge(self):
        self.rules.blind_until = 5
        cut = dict(name="right", box=[590, 0, 50, 60], score=.96)
        self.assertEqual(self.rules.update(1, [cut], frame=11), [])
        cut.update(name="left", bend="left")
        self.assertEqual(self.rules.update(2, [cut], frame=12),
                         [dict(cmd="arrow_vote", frame=12, move="left")])

    def test_bend_evidence_requires_a_head_offset_from_the_stem(self):
        import cv2
        from .arrow_shape import check_turn_detections, read_bend
        sign = np.zeros((80, 80, 3), np.uint8)
        cv2.circle(sign, (40, 40), 32, (175, 65, 15), -1)
        box = (0, 0, 80, 80)
        straight = sign.copy()
        cv2.arrowedLine(straight, (40, 62), (40, 19), (225, 225, 225), 6)
        self.assertIsNone(read_bend(straight, box))
        arrow = [(34,65), (43,65), (43,38), (55,38), (55,43), (65,33), (55,23), (55,28), (34,28)]
        cv2.fillPoly(sign, [np.array(arrow)], (225, 225, 225))
        self.assertEqual(read_bend(sign, box), "right")
        mirrored = cv2.flip(sign, 1)
        self.assertEqual(read_bend(mirrored, box), "left")
        dets = [dict(name=n, box=box, score=.95) for n in ("right", "straight", "stop")]
        check_turn_detections(mirrored, dets)
        self.assertEqual([d["name"] for d in dets], ["left", "straight", "stop"])
        self.assertEqual(dets[0]["model_name"], "right")

    def test_incomplete_merge_majority_is_visible_in_decision_log(self):
        c = self.ctrl
        c.first_south_entry = False
        c.arrow_votes.append((1, ("east", "W"), "right"))
        d = c._decide_visit(2, ("east", "W"))
        self.assertEqual(d.source, "default")
        self.assertEqual(d.arrow_evidence["result"], "insufficient_votes")
        self.assertEqual(c.policy.log[-1]["arrow_evidence"]["votes"], {"right": 1})

    def test_center_exit_sign_selects_each_merge_in_both_directions(self):
        self.ctrl.visit, self.ctrl.active, self.ctrl.phase = ("center", "S"), True, "EXIT"
        for arm, pose, target in (("E", [5, 0, pi/2], ("east", "W")),
                                  ("W", [-5, 0, -pi/2], ("west", "E")),
                                  ("N", [0, 5, 0], ("north", "S")),
                                  ("S", [0, -5, pi], ("south", "N"))):
            self.ctrl.decision = SimpleNamespace(exit_arm=arm)
            for move in ("left", "right"):
                for i in range(3):
                    self.assertEqual(self.vote(i, move, pose), target)
                decision = self.decide(target)
                self.assertEqual((decision.move, decision.source), (move, "command"))

    def test_merge_rejects_unrelated_frames_and_falls_back(self):
        pose, target = [5, 0, pi/2], ("east", "W")
        self.ctrl.visit, self.ctrl.active = ("center", "S"), True
        self.ctrl.decision = SimpleNamespace(exit_arm="E")
        self.ctrl.phase = "TRAVERSE"
        self.assertIsNone(self.vote(0, "right", pose))
        self.ctrl.phase = "EXIT"
        self.assertIsNone(self.vote(0, "right", [-5, 0, -pi/2]))
        for lap, default in (("cw", "right"), ("ccw", "left")):
            self.ctrl.policy.lap_direction = lap
            for moves in ([], ["left", "right"], ["right", "right", "left"],
                          ["left", "right"] * 3, ["straight"] * 4):
                for i, move in enumerate(moves):
                    self.vote(i, move, pose)
                decision = self.decide(target)
                self.assertEqual((decision.move, decision.source), (default, "default"))

    def test_policy_rejects_vote_from_another_arm_or_junction(self):
        arrow = dict(move="left", source="vision_approach", junction="north", arm="E")
        for junction, arm in (("west", "N"), ("north", "W")):
            decision = self.ctrl.policy.decide(5, junction, arm, arrow=arrow)
            self.assertEqual((decision.move, decision.source), ("straight", "default"))
        self.assertEqual(self.ctrl.policy.decide(5, "north", "E", arrow=arrow).move, "left")

    def test_first_corner_south_entry_is_scoped_and_consumed(self):
        c = self.ctrl
        c.first_south_entry, c.corners, c.side = True, [], "E"
        self.assertEqual(c._decide_visit(1, ("south", "E")).move, "straight")
        c.corners, c.side = [dict(side="S")], "S"
        self.assertEqual(c._decide_visit(2, ("north", "E")).move, "straight")
        self.assertNotEqual(c._decide_visit(3, ("south", "N")).source, "first_south_entry")
        c.push_direction(4, "straight")
        d = c._decide_visit(5, ("south", "E"))
        self.assertEqual((d.move, d.exit_arm, d.source), ("right", "N", "first_south_entry"))
        self.assertFalse(c.policy.queue)
        self.assertEqual(c._decide_visit(6, ("south", "E")).move, "straight")
        c.first_south_entry = True
        c.corners = [dict(side="N"), dict(side="S")]
        self.assertEqual(c._decide_visit(7, ("south", "W")).move, "straight")

    def test_fixed_demo_rejects_conflicting_arrows_through_the_outer_lap(self):
        p = self.ctrl.policy
        p.demo_stage = "south"
        visits = [("south", "E", "right"), ("center", "S", "right"), ("east", "W", "left"),
                  ("north", "E", "straight"), ("west", "N", "straight"), ("south", "W", "straight")]
        for i, (j, arm, expected) in enumerate(visits):
            opposite = next(m for m in p.options(j, arm) if m != expected)
            sign = dict(t=i, junction=j, arm=arm, move=opposite)
            d = p.decide(i, j, arm, arrow=sign)
            self.assertEqual((d.source, d.move), ("rule" if j == "center" else "demo_override", expected))
        self.assertEqual(p.demo_stage, "outer")

    def test_demo_adds_only_missing_votes_at_the_designated_visit(self):
        c = self.ctrl
        hit = ("east", "W")
        for moves, source, added in [(["left"] * 3, "command", 0), (["left"] * 2, "demo_votes", 1),
                                     ([], "demo_votes", 3), (["right"] * 5, "demo_override", 0)]:
            c.policy.demo_stage = "east"
            c.arrow_votes.extend((1, hit, m) for m in moves)
            arrow = c.take_arrow(2, hit)
            d = c.policy.decide(2, *hit, arrow=arrow, arrow_evidence=c.arrow_evidence)
            self.assertEqual((d.move, d.source), ("left", source))
            self.assertEqual(sum(d.arrow_evidence["votes"].values()), len(moves))
            self.assertEqual(d.arrow_evidence.get("demo_votes", {}).get("left", 0), added)
            self.assertFalse(c.arrow_votes)
        c.policy.demo_stage = "south"
        self.assertIsNone(c.take_arrow(2, ("north", "E")))

    def test_confirmed_red_and_map_fallback_share_one_hold(self):
        from .pi_script import ScriptOrchestrator, parse
        red = [dict(name=n, box=[0, 0, 20, 20]) for n in ("red", "cross")]
        for first_stop, trigger in ((14.1, "vision_timer"), (11.0, "central_decision")):
            script = ScriptOrchestrator(parse("red:S:1", "cw"), Track().data)
            script.events[0]["demo"] = True
            rules = Rules()
            for f, t in enumerate((10, 10.1)):
                script.remember_demo_signal(f, t)
                cmds = rules.update(t, red, frame=f, signal_eligible=True, demo_signal=True)
            msg, = cmds
            cmd = parse_command(json.dumps(msg).encode())
            self.assertEqual(cmd["kind"], "demo_red_confirmed")
            self.assertFalse(script.confirm_demo_red(10.1, 999))
            self.assertTrue(script.confirm_demo_red(10.1, cmd["arg"]))
            self.assertFalse(script.confirm_demo_red(10.2, cmd["arg"]))
            self.assertEqual(script.tick(10.9, [0, -45, 0], 1), [])
            if trigger == "central_decision":
                script.ensure_demo_red(first_stop)
            self.assertEqual(script.tick(first_stop, None, None), [("stop", None, "red_light")])
            script.ensure_demo_red(first_stop + .1)
            self.assertEqual(script.tick(first_stop + 1, None, None), [("resume", None, "red_light")])
            self.assertEqual(rules.tick(20), [])
            self.assertEqual((script.log[0]["spec"]["source"], script.log[0]["spec"]["trigger"]), ("vision", trigger))

    def test_demo_red_served_once_with_or_without_crosswalk_pose(self):
        from .pi_script import ScriptOrchestrator, parse
        for pose in ([0, -45, 0], None):
            script = ScriptOrchestrator(parse("red:S:1", "cw"), Track().data)
            script.events[0]["demo"] = True
            commands = script.tick(10, pose, 1)
            script.ensure_demo_red(10)
            commands += script.tick(10, None, None)
            script.ensure_demo_red(11)
            commands += script.tick(11, None, None)
            self.assertEqual(commands, [("stop", None, "red_light"), ("resume", None, "red_light")])
            script.remember_demo_signal(99, 11)
            self.assertFalse(script.confirm_demo_red(11.1, 99))
            self.assertEqual(script.log[0]["spec"]["source"], "demo_fallback")
        dets = [dict(name=n, box=b) for n,b in [("stop",[10,10,40,70]), ("dashline",[200,180,240,30]),
                                               ("slow",[20,20,40,60]), ("horn",[60,20,40,60])]]
        for t in (0, .1, .2):
            self.rules.update(t, dets, signal_eligible=False)
        actions = self.rules.tick(3)
        self.assertIn(dict(cmd="stop", reason="stop_sign"), actions)
        self.assertTrue(any(c.get("cmd") == "speed" and c["scale"] < 1 for c in actions))
        self.assertIn(dict(local="horn", on=True), actions)
