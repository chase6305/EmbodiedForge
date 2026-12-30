"""Reconstruct controller commands without stepping a simulation."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.tape import replay_inputs, sensor_inputs


class RecordedController:
    """A controller with no physics, receiving one observation at a time."""

    def camera_filter(self, profile):
        return SimpleNamespace(late=SimpleNamespace(ticks=profile.captures(130)))

    def controller(self, target, *, camera, encoder_only, allow_packet_loss):
        np.testing.assert_allclose(target, [2.9, -0.17])
        self.camera = camera
        self.encoder_only = encoder_only
        self.loss = allow_packet_loss
        self.packets = []
        self.done = 0
        return self

    def step(self, k, packet, angles):
        assert k == self.done
        self.done += 1
        if packet is not None:
            self.packets.append((k, packet.tolist()))
        return angles * 2

    @property
    def finished(self):
        return self.done == STEPS


def inputs(rate=60, *, lost=False, delay=7):
    capture = (
        CameraProfile.from_hz(rate, phase=3, latency=6).captures(130)
        if rate
        else np.empty(0, dtype=int)
    )
    if lost:
        capture = capture[1:]
    trace = dict(
        target_m=np.array([2.9, -0.17]),
        measured_rad=np.arange(STEPS * 29, dtype=float).reshape(STEPS, 29) * 1e-4,
        packets_m=np.column_stack((capture * 0.01, capture * 0.02)),
        delivery_ticks=capture + 6,
        capture_ticks=capture,
        delay_ticks=delay,
        dt=DT,
        requested_rad=None,
        states=None,
    )
    return sensor_inputs(trace, rate, 3 if rate else None, 6, lost)


@pytest.mark.parametrize("rate,lost", [(None, False), (60, False), (30, True)])
def test_replay_from_observations_preserves_queue_and_packet_times(
    tmp_path, rate, lost
):
    source = inputs(rate, lost=lost)
    assert "states" not in source and "requested_rad" not in source
    path = tmp_path / "inputs.npz"
    np.savez_compressed(path, **source)
    actor = RecordedController()
    with np.load(path, allow_pickle=False) as data:
        requested, applied = replay_inputs(actor, data)
    assert actor.done == STEPS and actor.encoder_only == (rate is None)
    assert actor.loss == lost
    assert actor.packets == list(
        zip(source["delivery_ticks"], source["packets_m"].tolist(), strict=True)
    )
    assert requested.shape == applied.shape == (STEPS + HOLD_STEPS, 29)
    np.testing.assert_array_equal(requested[:STEPS], source["measured_rad"] * 2)
    np.testing.assert_array_equal(requested[STEPS:] - requested[STEPS - 1], 0)
    np.testing.assert_array_equal(applied[:7] - requested[0], 0)
    np.testing.assert_array_equal(applied[7:], requested[:-7])
    other = dict(source, delay_ticks=0)
    undelayed, sent = replay_inputs(RecordedController(), other)
    np.testing.assert_array_equal(requested, undelayed)
    np.testing.assert_array_equal(requested, sent)


@pytest.mark.parametrize(
    "key,value",
    [
        ("states", np.empty(0)),
        ("requested_rad", None),
        ("dt", 0.001),
        ("delay_ticks", 11),
        ("delay_ticks", 2.5),
        ("phase_ticks", 2),
        ("target_m", np.array([2.8, np.inf])),
        ("measured_rad", np.zeros((950, 30))),
        ("latency_ticks", 3),
        ("capture_ticks", np.zeros(3)),
        ("allow_packet_loss", 0),
        ("rate_hz", 0),
    ],
)
def test_reject_privileged_or_malformed_data(key, value):
    with pytest.raises(ValueError):
        replay_inputs(RecordedController(), inputs() | {key: value})


def test_detect_missing_reordered_or_spurious_packets():
    data = inputs(lost=True)
    with pytest.raises(ValueError, match="timestamps"):
        replay_inputs(RecordedController(), data | {"allow_packet_loss": False})
    for k in ("packets_m", "delivery_ticks", "capture_ticks"):
        data[k] = data[k][::-1]
    with pytest.raises(ValueError, match="delivery order"):
        replay_inputs(RecordedController(), data)
    with pytest.raises(ValueError, match="Joint-only"):
        replay_inputs(RecordedController(), inputs(None) | {"phase_ticks": 5})
