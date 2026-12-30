"""Reconstruct an audited controller run from delivered sensor readings only.

The model defines the kinematic limits but is never stepped. Keep the input
archive separate from the scored states, applied targets and contact forces.
"""

import numpy as np

from .camera import CameraProfile
from .motion import STEPS
from .recovery import HOLD_STEPS
from .scene import DT

READINGS = (
    "target_m",
    "measured_rad",
    "packets_m",
    "delivery_ticks",
    "capture_ticks",
    "delay_ticks",
    "dt",
)


def sensor_inputs(trace, rate, phase, latency, allow_packet_loss):
    return {k: trace[k] for k in READINGS} | dict(
        rate_hz=rate or 0,
        phase_ticks=phase or 0,
        latency_ticks=latency if rate else 0,
        allow_packet_loss=bool(allow_packet_loss and rate),
    )


def _scalar(data, key, kind):
    value = np.asarray(data[key])
    if value.shape or value.dtype.kind not in kind:
        raise ValueError(f"Invalid sensor setting {key}")
    return value.item()


def replay_inputs(deployment, data):
    """Infer the requests and reconstruct the delayed queue of a settle audit."""
    if set(data) != set(READINGS) | {
        "rate_hz",
        "phase_ticks",
        "latency_ticks",
        "allow_packet_loss",
    }:
        raise ValueError("Expected only the sensor input fields")
    rate = _scalar(data, "rate_hz", "iu")
    phase = _scalar(data, "phase_ticks", "iu")
    latency = _scalar(data, "latency_ticks", "iu")
    loss = _scalar(data, "allow_packet_loss", "b")
    delay = _scalar(data, "delay_ticks", "iu")
    if _scalar(data, "dt", "f") != DT or not 0 <= delay <= 10:
        raise ValueError("Unexpected controller period or motor queue")
    target, joints, packets, delivery, capture = (
        np.asarray(data[k]) for k in READINGS[:5]
    )
    if (
        target.shape != (2,)
        or joints.shape != (STEPS, 29)
        or delivery.ndim != 1
        or capture.shape != delivery.shape
        or packets.shape != (len(delivery), 2)
        or any(
            a.dtype.kind != "f" or not np.isfinite(a).all()
            for a in (target, joints, packets)
        )
        or any(a.dtype.kind != "i" for a in (delivery, capture))
        or (delivery < 0).any()
        or (delivery >= STEPS).any()
        or (np.diff(delivery) <= 0).any()
        or not np.array_equal(capture, delivery - latency)
    ):
        raise ValueError("Invalid sensor readings or delivery order")
    camera = None
    if rate:
        profile = CameraProfile.from_hz(rate, phase=phase, latency=latency, bias_mm=0.3)
        camera = deployment.camera_filter(profile)
        ticks = camera.late.ticks
        if not np.isin(capture, ticks).all() or (
            not loss and len(capture) != len(ticks)
        ):
            raise ValueError("Packet timestamps disagree with the configured camera")
    elif len(capture) or phase or latency or loss:
        raise ValueError("Joint-only input cannot contain camera data")
    controller = deployment.controller(
        target, camera=camera, encoder_only=not rate, allow_packet_loss=loss
    )
    incoming = dict(zip(delivery, packets, strict=True))
    requested = np.empty((STEPS + HOLD_STEPS, 29))
    for k, angles in enumerate(joints):
        requested[k] = controller.step(k, incoming.pop(k, None), angles)
    if incoming or not controller.finished:
        raise RuntimeError("Incomplete recorded sensor stream")
    requested[STEPS:] = requested[STEPS - 1]
    queued = requested[np.maximum(0, np.arange(len(requested)) - delay)]
    return requested, queued
