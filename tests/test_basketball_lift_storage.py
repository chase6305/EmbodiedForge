"""Lift calibration must reject off-grid values and inconsistent readbacks."""

import errno
import hashlib
from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball.grip_history import RESOLUTION_RAD


@pytest.fixture
def storage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_lift_storage

    return g1_lift_storage


def _rows(n=7, paired=True):
    fields = ["angles", "nominal_angles"] if paired else ["angles"]
    data = np.zeros((n, 28), dtype=[(k, "<f8", (195,)) for k in fields])
    data["angles"] = np.arange(195) * RESOLUTION_RAD
    return data


@pytest.mark.parametrize("paired", [False, True])
def test_lift_batches_match_numpy_bytes_and_reject_truncation(
    storage, tmp_path, paired
):
    rows = _rows(35, paired)
    path = tmp_path / "rows.npy"
    canonical = tmp_path / "canonical.npy"
    np.save(canonical, rows)
    batch = rows[:3], rows[3:8], rows[8:]
    value = storage.write_trials(path, rows.dtype, rows.shape, batch)
    assert canonical.read_bytes() == path.read_bytes()
    assert value == hashlib.sha256(canonical.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Expected 35 lift profiles, got 8"):
        storage.write_trials(tmp_path / "cut.npy", rows.dtype, rows.shape, batch[:2])
    with pytest.raises(FileExistsError):
        storage.write_trials(path, rows.dtype, rows.shape, batch)


@pytest.mark.parametrize("key", ["angles", "nominal_angles"])
def test_lift_grid_detects_single_bit_change_before_hashing(storage, tmp_path, key):
    rows = _rows(72)
    rows[key][68, 22, 192] = -1032602 * RESOLUTION_RAD
    storage.check_readings(rows)
    rows[key].view("<u8")[68, 22, 192] ^= np.uint64(1 << 31)
    with pytest.raises(ValueError, match=f"{key} at profile 68, shot 22, channel 192"):
        storage.write_trials(
            tmp_path / "invalid.npy", rows.dtype, rows.shape, [rows[:2], rows[2:]]
        )


def test_lift_producer_hash_survives_reread_disagreement(
    storage, tmp_path, monkeypatch
):
    rows = _rows()
    monkeypatch.setattr(storage, "_direct_hash", lambda *_: "0" * 64)
    with pytest.raises(ValueError, match="Direct read"):
        storage.write_trials(tmp_path / "bad.npy", rows.dtype, rows.shape, [rows])


def test_lift_readback_does_not_mask_io_errors(storage, tmp_path, monkeypatch):
    if not hasattr(storage.os, "O_DIRECT") or not storage.sys.platform.startswith(
        "linux"
    ):
        pytest.skip("No direct I/O support")
    path = tmp_path / "snapshot.npy"
    np.save(path, _rows())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    open_file = storage.os.open

    def reject(path, flags, *args, **kwargs):
        if flags & storage.os.O_DIRECT:
            raise OSError(reason, "Direct read")
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(storage.os, "open", reject)
    reason = errno.EOPNOTSUPP
    storage.verify_samples(path, digest)
    reason = errno.EIO
    with pytest.raises(OSError, match="Direct read"):
        storage.verify_samples(path, digest)


def test_lift_digest_precedes_disk_readback(storage, tmp_path):
    rows = _rows()
    path = tmp_path / "raw.npy"

    def batches():
        yield rows[:5]
        with path.open("r+b") as file:
            file.seek(5000)
            file.write(b"\xff")
        yield rows[5:]

    with pytest.raises(ValueError, match="changed during calibration"):
        storage.write_trials(path, rows.dtype, rows.shape, batches())


def test_noncontiguous_inverse_labels_match_original_numpy_bytes(tmp_path, storage):
    rows = np.random.default_rng(23851).normal(size=(401, 2, 28, 107)).astype("<f4")
    subset = rows[..., :-1]
    assert not subset.flags.c_contiguous
    source = tmp_path / "source.npy"
    np.save(source, subset, allow_pickle=False)
    path = tmp_path / "samples.npy"
    digest = storage.write_array(path, subset)
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(path), subset)
    with pytest.raises(FileExistsError):
        storage.write_array(path, subset)
    with pytest.raises(ValueError, match="numeric"):
        storage.write_array(tmp_path / "unsafe.npy", np.array([object()]))
