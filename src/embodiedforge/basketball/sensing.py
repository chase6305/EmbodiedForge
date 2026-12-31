"""Choose the overhead feedback path from measurements available at the hold.

The camera and encoders may have very different noise levels. One decision
per attempt keeps the grip, lift and release policies in agreement. It does
not alter the sampling schedule or supply simulator state to the controller.
"""

from dataclasses import dataclass

import numpy as np

from .arm_sensors import ArmFilter, bins, joint_variance
from .grip import BALL, HOLD, identify_phase
from .motion import SETTLE

# Engineering thresholds for this simulation and the v3 grip calibration.
JOINT_MRAD = 0.145
CAMERA_MM = 0.65
DISCARD_MM = 3.25


def contract():
    return {
        "encoder_through": HOLD,
        "packet_through": HOLD - 1,
        "dense_through": SETTLE,
        "camera_residual_mm": CAMERA_MM,
        "reject_above_mm": DISCARD_MM,
        "minimum_packets": 2,
    }


@dataclass(frozen=True)
class Selection:
    joint_mrad: float
    residual_mm: float | None
    count: int
    rejected: bool
    joints: ArmFilter
    off_axis: bool = False

    @property
    def track(self):
        return (
            self.off_axis
            or self.joint_mrad > JOINT_MRAD
            or (self.residual_mm is not None and self.residual_mm > CAMERA_MM)
        )

    def metrics(self):
        return {
            "high_encoder_jitter": self.joint_mrad > JOINT_MRAD,
            "hold_joint_rms_mrad": self.joint_mrad,
            "hold_camera_residual_mm": self.residual_mm,
            "hold_quality_packets": self.count,
            "camera_rejected": self.rejected,
            "tracking_active": self.track,
        }

    def selected(self, camera):
        return self.joints if self.rejected else camera

    def read(self, camera, packets, encoders, early=None):
        active = self.selected(camera)
        projection = active.first if early is None else active.late
        readout = projection.noisy if self.track else projection.regular
        return readout(packets[:0] if active.encoder_only else packets, encoders, early)


def measured_ticks(camera):
    # Leave out the delivery at the decision boundary. The dense input
    # path shares its first SETTLE samples with the batch scorer, before
    # either uses the averaged ball observations in the lift window.
    deadline = SETTLE if camera.profile.period == 1 else HOLD - 1
    ticks = camera.first.ticks
    return ticks[ticks + camera.profile.latency <= deadline]


def assess(joints, camera, packets, angles, *, off_axis=False):
    """Estimate variability from the measured hold, before commanding the lift."""
    joint_mrad = 1000 * joint_variance(angles) ** 0.5
    if camera.encoder_only:
        return Selection(joint_mrad, None, 0, False, joints, off_axis)
    ticks = measured_ticks(camera)
    count = len(ticks)
    samples = packets[:count]
    if samples.shape != (count, 2) or not np.isfinite(samples).all():
        raise ValueError("Expected all available hold packets")
    if count < 2:
        return Selection(joint_mrad, None, count, True, joints, off_axis)
    phase = identify_phase(
        bins(camera.joints(angles[:HOLD])), camera.first.noisy.phases
    )
    expected = camera.grip.mean[phase, :BALL].reshape(-1, 2)[ticks - 1]
    # Remove the ball's physical motion before measuring scatter. A
    # constant placement or localization bias is not independent jitter.
    delta = samples - expected
    delta -= delta.mean(axis=0)
    residual = float(1000 * np.sqrt(np.sum(delta**2) / (2 * (count - 1))))
    return Selection(
        joint_mrad, residual, count, residual > DISCARD_MM, joints, off_axis
    )
