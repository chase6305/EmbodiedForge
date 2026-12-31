"""Stream G1 lift rows and check both the serialized bytes and sensor grid."""

import errno
import hashlib
import io
import mmap
import os
import sys
from pathlib import Path

import numpy as np

from embodiedforge.basketball.grip_history import RESOLUTION_RAD
from embodiedforge.runtime.hashing import (
    file_identity,
    file_sha256,
    snapshot_file_hashes,
)


def bundle_identity(bundle):
    """Hash all files used by the fixed-hand G1 rollout, including recovery."""
    paths = sorted(
        [
            *bundle.glob("*.onnx"),
            *bundle.glob("recovery.npz"),
            bundle / "manifest.json",
            bundle / "court.xml",
        ]
    )
    return {path.name: file_sha256(path) for path in paths}


def _direct_hash(path, snapshot):
    """Request an independent read on Linux filesystems supporting direct I/O."""
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECT"):
        return None
    flags = os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
        try:
            if file_identity(os.fstat(fd)) != file_identity(snapshot):
                raise ValueError(f"Lift data changed before direct read at {path}")
            remaining = snapshot.st_size
            digest = hashlib.sha256()
            # An anonymous mapping gives readv a page-aligned, bounded buffer.
            with mmap.mmap(-1, 1024 * 1024) as buf:
                while remaining:
                    count = os.readv(fd, [buf])
                    if not 0 < count <= remaining:
                        raise ValueError(f"Incomplete direct read at {path}")
                    digest.update(buf[:count])
                    remaining -= count
            return digest.hexdigest()
        finally:
            os.close(fd)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        return None


def verify_samples(path, expected):
    """Compare against the producer digest before and after a long calibration."""
    path = Path(path)
    value, _, snapshot = snapshot_file_hashes(path)
    if value != expected:
        raise ValueError(
            f"Lift data changed during calibration at {path}, expected {expected}, read {value}"
        )
    direct = _direct_hash(path, snapshot)
    if direct is not None and direct != expected:
        raise ValueError(
            f"Direct read of lift data disagrees with producer at {path}, "
            f"expected {expected}, read {direct}"
        )
    if file_identity(path.lstat()) != file_identity(snapshot):
        raise ValueError(f"Lift data changed during readback at {path}")


def check_readings(rows, *, first=0):
    """An off-grid angle cannot come from grip_history.means, even with noise."""
    if rows.dtype.names is None:
        return
    for start in range(0, len(rows), 64):
        block = rows[start : start + 64]
        for key in ("angles", "nominal_angles"):
            if key not in rows.dtype.names:
                continue
            x = block[key]
            if x.dtype == np.dtype("<i4"):
                # The pickup prefix is already encoded in whole microradians.
                continue
            expected = np.rint(x / RESOLUTION_RAD) * RESOLUTION_RAD
            valid = np.isfinite(x) & (expected == x)
            if not valid.all():
                i, shot, channel = np.unravel_index(valid.argmin(), x.shape)
                raise ValueError(
                    f"Off-grid {key} at profile {first + start + i}, "
                    f"shot {shot}, channel {channel}"
                )


def write_array(path, values):
    """Serialize an in-memory numeric array in bounded row-major blocks."""
    if values.ndim == 0 or values.dtype.hasobject:
        raise ValueError("Expected a numeric array with a sample dimension")
    rows = max(1, 8 * 1024**2 // max(1, values[0:1].nbytes))
    blocks = (values[i : i + rows] for i in range(0, len(values), rows))
    return write_trials(path, values.dtype, values.shape, blocks)


def write_trials(path, dtype, shape, batches):
    """Hash each batch *before* writing. Never bless a damaged readback as source."""
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        dict(
            descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape
        ),
    )
    digest = hashlib.sha256(header.getvalue())
    done = 0
    with Path(path).open("xb") as stream:
        stream.write(header.getvalue())
        for rows in batches:
            if (
                rows.dtype != dtype
                or rows.shape[1:] != shape[1:]
                or done + len(rows) > shape[0]
            ):
                raise ValueError("Unexpected lift data batch")
            check_readings(rows, first=done)
            block = np.ascontiguousarray(rows).view(np.uint8)
            digest.update(block)
            if stream.write(block) != block.nbytes:
                raise OSError(f"Incomplete lift data write at {path}")
            done += len(rows)
        if done != shape[0]:
            raise ValueError(f"Expected {shape[0]} lift profiles, got {done}")
        stream.flush()
        os.fsync(stream.fileno())
    expected = digest.hexdigest()
    verify_samples(path, expected)
    return expected
