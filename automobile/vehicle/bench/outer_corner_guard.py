"""Optional sign check for a sustained steering reversal during an established outer bend."""
import math


class OuterCornerGuard:
    def __init__(self, mixer):
        self.mixer = mixer
        self.reset()

    def reset(self):
        self.last_t = None
        self.lap = None
        self.turn_since = None
        self.last_confirmed = -math.inf
        self.opposite_since = None

    def correct(self, t, lap, pose, diag, weight, cnn, out):
        """Return wheel duties and whether the guard intervened. Positive L-R turns right."""
        if self.last_t is None or not 0 < t - self.last_t <= 0.2 or lap != self.lap:
            self.reset()
        sign = 1 if lap == "cw" else -1
        age = diag.get("obs_age")
        if not (lap in ("cw", "ccw") and pose is not None and min(abs(pose[0]), abs(pose[1])) >= 50
                and (diag.get("corner") or 0) >= 0.5 and sign * (diag.get("k_ff") or 0) >= 0.02
                and sign * (diag.get("k_mapf") or 0) >= 0.01 and weight >= 0.5
                and diag.get("sxy", math.inf) <= 2 and age is not None and 0 <= age <= 1.0):
            self.reset()
            return out, False
        self.last_t, self.lap = t, lap
        cnn_turn = sign * (cnn[0] - cnn[1])
        applied_turn = sign * (out[0] - out[1])
        if min(cnn_turn, applied_turn) >= 0.12 and age <= 0.3:
            if self.turn_since is None:
                self.turn_since = t
            if t - self.turn_since >= 0.2:
                self.last_confirmed = t
        else:
            self.turn_since = None
        if cnn_turn >= 0 or t - self.last_confirmed > 2.5:
            self.opposite_since = None
            return out, False
        if self.opposite_since is None:
            if age > 0.3:
                return out, False
            self.opposite_since = t
        if t - self.opposite_since < 0.15 or cnn_turn > -0.05:
            return out, False
        # Use the route curvature and heading correction through the existing motor
        # allocator. Merely reflecting the wrong command can leave the car understeering.
        k = max(-0.085, min(0.085, diag["k_mapf"]))
        wheels, _ = self.mixer.mix(min(sum(out), sum(cnn)) / 2, k, 0.66)
        return wheels, True
