"""Paired reset, calibration and stance checks for the tilted palm slides."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def seat(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.11")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_seat

    return fit_g1_seat


@pytest.mark.parametrize("mount", [0, 9, 90])
def test_tilt_is_mirrored_and_passive(seat, mount):
    config = list(seat.mounts())[mount]
    results = []
    for left in (False, True):
        hand = seat.Mounted(SimpleNamespace(left=left), None, config=config)
        root = ET.fromstring(
            f'<mujoco><worldbody><body><geom name="{hand.side}_palm_contact" type="capsule" /></body></worldbody></mujoco>'
        )
        geom = hand.attach_pad(root)
        points = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        points[:, 1] *= -1 if left else 1
        results.append(points * 1000)
        assert root.find('.//joint[@name="compression"]').get("type") == "slide"
        assert root.find(".//actuator") is None
    np.testing.assert_array_equal(results[0], results[1])
    _, extension, x, z, tilt = config
    np.testing.assert_allclose(
        results[0],
        [
            [77 + x, 9.5 + extension - tilt, 4 + z],
            [100 + x, 9.5 + extension + tilt, 4 + z],
        ],
    )


def test_mount_weights_bound_to_geometry(seat, tmp_path):
    parent = tmp_path / "base.npz"
    parent.write_bytes(b"parent")
    out = tmp_path / "data.npz"
    seat.save(out, parent, 9, obs=[1, 2])
    np.testing.assert_array_equal(seat.read(out, parent, 9)["obs"], [1, 2])
    with pytest.raises(ValueError):
        seat.read(out, parent, 90)
    parent.write_bytes(b"changed")
    with pytest.raises(ValueError):
        seat.read(out, parent, 9)


def test_earlier_support_never_advances_first_nonzero_tick(seat):
    for left in (True, False):
        for distance in (2.0, 2.35, 2.59):
            old = seat.fit.cup.high_support("high", distance, left)
            new = seat.support("high", distance, left)
            assert np.flatnonzero(new.any(1))[0] == np.flatnonzero(old.any(1))[0] == 279
            assert abs(new).max() == abs(old).max()
            assert abs(new).max(1).argmax() == 294
            assert not new[310:].any()
        assert seat.support("high", 2.6, left) is None
        assert seat.support("base", 2, left) is None


def test_height_pairs_change_only_vertical_offset(seat):
    pairs = list(zip(seat.trials("low"), seat.trials("elevated"), strict=True))
    assert len(pairs) == 256
    for (s, left, a, f), (other, side, b, g) in pairs:
        assert (s, left, f) == (other, side, g)
        assert a["offset"][-1] == -0.002
        assert dict(a, offset=[*a["offset"][:2], 0.002]) == b
