"""Simulation-only G1 release styles. Commands use only target and encoder history."""

from pathlib import Path

import numpy as np

from ..runtime.hashing import file_sha256
from . import grip_history as grip
from .grip_history import START
from .motion import CUP_END

# Pitch axes are invariant under reflection in the sagittal plane.
ORDER = np.r_[6:12, 0:6, 12:15, 22:29, 15:22]
SIGNS = np.array(
    [1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + [1, -1, -1, 1, -1, 1, -1] * 2
)
WINDOW = CUP_END - START


def mirror_joints(angles):
    values = np.asarray(angles)
    if values.shape[-1:] != (29,):
        raise ValueError("Expected the 29 G1 joints")
    return SIGNS * values[..., ORDER]


def mirror_ready(pose):
    """Reflect just G1 and its ball before court placement. Leave the net alone."""
    q = pose.copy()
    q[7:36] = mirror_joints(q[7:36])
    # For each free body, y changes sign and q=(w,x,y,z) maps to (w,-x,y,-z).
    q[[1, 4, 6, 37, 40, 42]] *= -1
    return q


class _EncoderNetwork:
    """Two-output network exported without a training runtime."""

    SHAPES = dict(
        center=(197,),
        transform=(197, 50),
        w0=(50, 96),
        b0=(96,),
        w1=(96, 64),
        b1=(64,),
        w2=(64, 2),
        b2=(2,),
    )

    def __init__(self, data):
        for key, shape in self.SHAPES.items():
            a = np.array(data[key], dtype=float, copy=True)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid encoder network")
            a.flags.writeable = False
            setattr(self, key, a)

    def __call__(self, obs):
        z = (obs - self.center) @ self.transform
        for w, b in ((self.w0, self.b0), (self.w1, self.b1)):
            h = z @ w + b
            z = h / (1 + np.exp(-np.clip(h, -50, 50)))
        return z @ self.w2 + self.b2


class AimCorrection(_EncoderNetwork):
    def __call__(self, obs):
        return 0.02 * super().__call__(obs)


class DemandGate(_EncoderNetwork):
    """Optional pre-release decision to keep D21 when the estimated load is high."""

    def __init__(self, data):
        super().__init__(data)
        self.threshold = float(data["threshold"])
        if not np.isfinite(self.threshold):
            raise ValueError("Invalid fallback threshold")

    def score(self, obs):
        out = super().__call__(obs)
        if not np.isfinite(out).all():
            raise ValueError("Invalid demand estimate")
        # A regression of peak demand and a logit for the high load tail.
        return out[..., 0] + 0.25 * out[..., 1]

    def __call__(self, obs):
        return self.score(obs) >= self.threshold

    @classmethod
    def load(cls, path, grid):
        with np.load(path, allow_pickle=False) as z:
            if z["grid"].item() != file_sha256(grid):
                raise ValueError("Fallback gate trained for another release")
            return cls(z)


class ReleaseTable:
    """Piecewise linear interpolation of bounded actions in controller coordinates."""

    def __init__(self, distances, waves, calibration=None, *, gate=None):
        self.gate = gate
        if gate is not None and calibration is None:
            raise ValueError("Fallback requires encoder calibration")
        self.distances = np.array(distances, dtype=float, copy=True)
        self.waves = np.array(waves, dtype=float, copy=True)
        d = self.distances
        w = self.waves
        if (
            d.ndim != 1
            or d.size < 2
            or not np.isfinite(d).all()
            or d[0] != 2
            or d[-1] != 3.2
            or not (np.diff(d) > 0).all()
            or w.shape != (len(d), WINDOW, 29)
            or not np.isfinite(w).all()
            or w[:, :, :22].any()
            or w[:, :, 26].any()
            or w[:, 0].any()
            or w[:, 67:].any()
            or np.max(abs(w)) > 0.105
        ):
            raise ValueError("Invalid release grid or unbounded arm pulse")
        w.flags.writeable = False
        d.flags.writeable = False

        self.aim = None
        if calibration is not None:
            self.axes = np.array(calibration["axes"], dtype=float, copy=True)
            a = self.axes
            if (
                a.shape != (*w.shape, 2)
                or not np.isfinite(a).all()
                or a[:, :, :22].any()
                or a[:, :, 26].any()
                or a[:, 0].any()
                or a[:, 67:].any()
                or abs(a).max() > 2.0
            ):
                raise ValueError("Invalid release directions")
            self.axes.flags.writeable = False
            self.aim = AimCorrection(calibration)

    def at(self, target, angles=None):
        v = np.asarray(target, dtype=float)
        if v.shape != (2,) or not np.isfinite(v).all() or v[0] <= 0:
            raise ValueError("Expected a forward G1 shot target")
        d = np.linalg.norm(v)
        if d < 2 - 1e-12 or d > 3.2 + 1e-12:
            raise ValueError("Shot range outside the measured grid")
        d = np.clip(d, 2, 3.2)
        k = int(np.clip(self.distances.searchsorted(d), 1, len(self.distances) - 1))
        a, b = self.distances[k - 1 : k + 1]
        ratio = (d - a) / (b - a)
        base = (1 - ratio) * self.waves[k - 1] + ratio * self.waves[k]
        if angles is None:
            return base
        if (
            self.aim is None
            or np.shape(angles) != (grip.WIDTH,)
            or not np.isfinite(angles).all()
        ):
            raise ValueError("Expected a calibrated grid and a closed grip observation")
        obs = np.r_[v, angles]
        if self.gate is not None and self.gate(obs):
            return np.zeros_like(base)
        adjust = self.aim(obs)
        direction = (1 - ratio) * self.axes[k - 1] + ratio * self.axes[k]
        extra = direction @ adjust
        if not np.isfinite(extra).all():
            raise ValueError("Nonfinite aim correction")
        scale = min(
            1.0,
            0.016 / max(1e-10, abs(extra).max()),
            0.085 / max(1e-10, np.linalg.norm(adjust)),
        )
        return np.clip(base + scale * extra, -0.105, 0.105)

    @classmethod
    def load(cls, path, bundle, *, guard=None):
        gate = DemandGate.load(guard, path) if guard is not None else None
        with np.load(path, allow_pickle=False) as z:
            if z["parent"].item() != file_sha256(Path(bundle) / "manifest.json"):
                raise ValueError("Release calibrated for a different deployment")
            if set(z.files) == {"parent", "style", "distances", "waves"}:
                return cls(z["distances"], z["waves"], gate=gate)
            if set(z.files) != {
                "parent",
                "style",
                "distances",
                "waves",
                "axes",
                *AimCorrection.SHAPES,
            }:
                raise ValueError("Incomplete calibration payload")
            return cls(z["distances"], z["waves"], z, gate=gate)


class StyleController:
    def __init__(self, controller, wave, left, limits, table=None, target=None):
        self.base = controller
        self.wave = wave
        self.left = left
        self.limits = limits
        self.table = table
        if table is not None and table.aim is not None:
            self.target = np.array(target, copy=True)
            self.history = np.empty((grip.READOUT - grip.FIRST + 1, grip.CHANNELS))

    @property
    def finished(self):
        return self.base.finished

    def step(self, tick, ball=None, joints=None):
        if self.left and joints is not None:
            joints = mirror_joints(joints)
        command = self.base.step(tick, ball, joints)
        if (
            self.table is not None
            and self.table.aim is not None
            and grip.FIRST <= tick <= grip.READOUT
        ):
            self.history[tick - grip.FIRST] = joints[grip.JOINTS]
            if tick == grip.READOUT:
                self.wave = self.table.at(self.target, grip.means(self.history))
        if self.wave is not None and START <= tick < CUP_END:
            command = command + self.wave[tick - START]
        if self.left:
            command = mirror_joints(command)
        low, high = self.limits
        if (
            not np.isfinite(command).all()
            or (command < low).any()
            or (command > high).any()
        ):
            raise ValueError("G1 command outside joint limits")
        return command


class StyledShot:
    """Wrap a frozen adaptive deployment and choose the shooting hand at reset."""

    def __init__(self, actor, table=None, *, left=False):
        if actor.form != "adaptive" or type(left) is not bool:
            raise ValueError(
                "Expected adaptive G1 deployment and a Boolean hand selection"
            )
        self.form = actor.form
        self.model = actor.model
        self.base = actor
        self.table = table
        self.left = left
        self.limits = actor.model().jnt_range[1:30].T.copy()

    def controller(self, target, *, inference_executor=None):
        v = np.asarray(target)
        wave = self.table.at(v) if self.table is not None else None
        local = v * [1, -1] if self.left else v
        c = self.base.controller(local, inference_executor=inference_executor)
        return StyleController(c, wave, self.left, self.limits, self.table, local)


class BankShot(StyledShot):
    """A stationary bank attempt from a pre-aligned stance, facing the board.

    The ball centre is one radius in front of the board at first contact.
    Interpolate the middle of the successful lateral band on that plane.
    The extra 30 cm sets the D21 launch range, not the actual rim location.
    """

    ANGLES = (0, 20, 40, 60)
    RANGES = (2.0, 2.2, 2.4, 2.6)
    AIM_Y = np.array(
        [
            [0.06, 0.00, -0.05, -0.08],
            [0.04, 0.00, -0.06, -0.10],
            [0.04, -0.02, -0.07, -0.11],
            [0.04, -0.03, -0.08, -0.14],
        ]
    )

    def __init__(self, actor, distance, angle):
        if not (2 <= distance <= 2.6 and -60 <= angle <= 60):
            raise ValueError("Bank shot requires 2.0 to 2.6 m and at most 60 degrees")
        super().__init__(actor, left=angle < 0)
        sign = -1 if self.left else 1
        y = np.interp(
            distance,
            self.RANGES,
            [np.interp(abs(angle), self.ANGLES, row) for row in self.AIM_Y],
        )
        self.distance = distance
        self.angle = angle
        self.board_y = sign * y
        a = np.deg2rad(angle)
        ray = np.array(
            [distance * np.cos(a) + 0.261, distance * np.sin(a) + self.board_y]
        )
        self.heading = np.rad2deg(np.arctan2(ray[1], ray[0]))
        self.aim_range = np.linalg.norm(ray) + 0.30

    def align(self, spot):
        if spot["distance"] != self.distance or spot["angle"] != self.angle:
            raise ValueError("Bank controller and ready stance disagree")
        return dict(
            spot, aim_error=spot.get("aim_error", 0.0) + self.angle - self.heading
        )

    def controller(self, target, *, inference_executor=None):
        if not np.isclose(np.linalg.norm(target), self.distance, atol=1e-10, rtol=0):
            raise ValueError("Bank shot range changed after reset")
        error = np.arctan2(target[1], target[0]) - np.deg2rad(self.angle - self.heading)
        return super().controller(
            self.aim_range * np.array([np.cos(error), np.sin(error)]),
            inference_executor=inference_executor,
        )
