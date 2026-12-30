"""Causal encoder input shared by the adaptive shot and its training prefix.

Ticks count measured poses, with the initial pose at tick zero. Each window
is closed on its final tick. No encoder angles after READOUT are available
to the policy, including when applying motor delay in a training rollout.
"""

from dataclasses import dataclass

import numpy as np

START = 220
STANCE = 268  # Earliest post-release leg correction, before motor delay.
RECOVERY = 272  # First adjustable pitch target in the foot-load refinement.
READOUT = START - 8
WINDOWS = 13
SAMPLES = 16
FIRST = READOUT - SAMPLES * WINDOWS + 1
JOINTS = slice(14, 29)  # Waist pitch and both arms in G1 actuator order
CHANNELS = JOINTS.stop - JOINTS.start
WIDTH = WINDOWS * CHANNELS
RESOLUTION_RAD = 1e-6


@dataclass(frozen=True)
class Pickup:
    """Read a closed prefix and add a bounded pulse before the shot."""

    windows: int
    output: str
    preset: int = 0
    stop: int = START
    first_motor: int = 12

    @property
    def readout(self):
        return FIRST - 1 + self.windows * SAMPLES

    @property
    def width(self):
        return self.windows * CHANNELS

    @property
    def start(self):
        return self.readout + (START - READOUT) - self.preset

    @property
    def feedback_start(self):
        """First command that may depend on the current reading."""
        return self.start + self.preset

    @property
    def steps(self):
        return self.stop - self.start

    def contract(self):
        return {
            "output": self.output,
            "encoder_steps": [FIRST, self.readout],
            "mean_count": self.width,
            "fill_target_and_later_windows": 0,
            "add_to_reference_rad": [self.start, self.stop - 1],
            **(
                {"prequeued_ticks": [self.start, self.feedback_start - 1]}
                if self.preset
                else {}
            ),
            "actuators": list(range(self.first_motor, 29)),
        }


# Pickup decisions share the shot's encoder input. The support pulse starts
# first, so the lift decision sees its actual effect on the measured pose.
QUICK_SUPPORT = Pickup(2, "support_delta")
SUPPORT = Pickup(3, "support_delta")
# The first eight rows of this plan are independent of sensor readings.
# Materialize them at reset. The feedback deadline stays at tick 44.
PREPARED_SUPPORT = Pickup(2, "support_delta", preset=START - READOUT)
SUPPORT_WINDOWS = (QUICK_SUPPORT, SUPPORT, PREPARED_SUPPORT)
LIFT = Pickup(8, "lift_delta")
# A third reading may adjust both arms after support, up to the lift.
WRIST = Pickup(3, "wrist_delta", stop=LIFT.start, first_motor=15)
EARLY_WINDOWS = LIFT.windows
EARLY_READOUT = LIFT.readout
EARLY_WIDTH = LIFT.width
EARLY_START = LIFT.start
EARLY_STEPS = LIFT.steps


def support_from_steps(count):
    """Infer the exact readout and queue schedule from the saved pulse length."""
    for window in SUPPORT_WINDOWS:
        if count == window.steps:
            return window
    raise ValueError("Incompatible three-finger support length")


def support_from_contract(timing):
    for window in SUPPORT_WINDOWS:
        if timing == window.contract():
            return window
    raise ValueError("Incompatible three-finger support contract")


def lift_contract():
    """Second output of the same graph, queried with a closed prefix only."""
    return LIFT.contract()


def contract(model):
    return {
        "observation_m": ["hoop_forward", "hoop_left"],
        "observation_steps": [FIRST, READOUT],
        "encoder_history": {
            "append_mean_rad": [
                model.actuator(i).name for i in range(JOINTS.start, JOINTS.stop)
            ],
            "samples_per_window": SAMPLES,
            "mean_resolution_rad": RESOLUTION_RAD,
            "window_ends": list(range(FIRST + SAMPLES - 1, READOUT + 1, SAMPLES)),
            "layout": "time-major",
        },
    }


def means(angles, *, windows=WINDOWS):
    """Reduce only the specified portion of the joint trace, optionally batched."""
    if windows not in (
        QUICK_SUPPORT.windows,
        SUPPORT.windows,
        EARLY_WINDOWS,
        WINDOWS,
    ) or angles.shape[-2:] != (
        windows * SAMPLES,
        CHANNELS,
    ):
        raise ValueError("Incomplete adaptive grip history")
    blocks = angles.reshape(*angles.shape[:-2], windows, SAMPLES, CHANNELS)
    # Serialize the means on a fixed microradian grid. Sub-nanoradian
    # differences between native engines can otherwise straddle a float32
    # rounding boundary before the network subtracts the reference.
    average = blocks.mean(axis=-2).reshape(*angles.shape[:-2], windows * CHANNELS)
    return np.rint(average / RESOLUTION_RAD) * RESOLUTION_RAD


def encoder_noise(shape, seed, *, windows=WINDOWS):
    """Draw independent sensor jitter plus a per-joint bias for every shot.

    All decision times reserve the same random sequence for each member
    of a batch. A single replay can then reproduce a particular member.
    """
    if windows not in (QUICK_SUPPORT.windows, SUPPORT.windows, EARLY_WINDOWS, WINDOWS):
        raise ValueError("Invalid encoder window count")
    rng = np.random.default_rng(seed)
    bias = rng.normal(size=(*shape, 1, CHANNELS)) * 0.25
    jitter = rng.normal(size=(*shape, WINDOWS * SAMPLES, CHANNELS))
    return jitter[..., : windows * SAMPLES, :] + bias


def measure(joints, *, first_step, sigma=0.0, seed=0, windows=WINDOWS):
    """Read the same channels from a rollout with or without an initial state."""
    start = FIRST - first_step
    if start < 0 or joints.shape[-1] != 29:
        raise ValueError("Expected G1 encoders through the complete grip window")
    angles = joints[..., start : start + windows * SAMPLES, JOINTS]
    if sigma:
        angles = angles + sigma * encoder_noise(
            angles.shape[:-2], seed, windows=windows
        )
    return means(angles, windows=windows)
