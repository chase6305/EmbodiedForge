"""Convert named 50 Hz G1 NPZ clips into the Motphys 71-column compact format."""

import tempfile
from pathlib import Path

import numpy as np


def reference_rows(path, joint_names):
    """Place named joints and the pelvis world state in the SDK's action order."""
    with np.load(path, allow_pickle=False) as motion:
        fps = motion["fps"]
        if fps.size != 1 or fps.item() != 50:
            raise ValueError(f"{path}: expected 50 Hz")
        names = motion["joint_names"].tolist()
        if not isinstance(names, list) or sorted(names) != sorted(joint_names):
            raise ValueError(f"{path}: joint_names must match the 29 G1 joints")
        order = (
            slice(None)
            if names == list(joint_names)
            else [names.index(name) for name in joint_names]
        )
        bodies = motion["body_names"].tolist()
        if not isinstance(bodies, list) or bodies.count("pelvis") != 1:
            raise ValueError(f"{path}: expected exactly one pelvis")
        pelvis = bodies.index("pelvis")
        position = motion["joint_pos"]
        if (
            position.dtype.kind not in "fiu"
            or position.ndim != 2
            or position.shape[1] != 29
            or position.shape[0] < 2
        ):
            raise ValueError(
                f"{path}: expected at least two frames of 29 joint positions"
            )
        frames = position.shape[0]
        rows = np.empty((frames, 71), dtype=np.float16)
        # Decompress one body channel at a time. Slices never retain the complete
        # all-body arrays beyond this assignment.
        with np.errstate(over="ignore", invalid="ignore"):
            rows[:, 7:36] = position[:, order]
            velocity = motion["joint_vel"]
            if velocity.dtype.kind not in "fiu" or velocity.shape != position.shape:
                raise ValueError(f"{path}: joint_vel shape differs from joint_pos")
            rows[:, 42:71] = velocity[:, order]
            del position, velocity
            for name, first, width in (
                ("body_pos_w", 0, 3),
                ("body_quat_w", 3, 4),
                ("body_lin_vel_w", 36, 3),
                ("body_ang_vel_w", 39, 3),
            ):
                channel = motion[name]
                if channel.dtype.kind not in "fiu" or channel.shape != (
                    frames,
                    len(bodies),
                    width,
                ):
                    raise ValueError(f"{path}: unexpected {name} shape {channel.shape}")
                rows[:, first : first + width] = channel[:, pelvis]
                del channel
        if not np.isfinite(rows).all():
            raise ValueError(f"{path}: reference is non-finite or exceeds fp16 range")
        if np.any(~np.any(rows[:, 3:7], axis=1)):
            raise ValueError(f"{path}: zero pelvis quaternion")
        return rows


def recovery_intervals(rows):
    """Find merged lead-in / recovery intervals for sustained non-upright poses (50 Hz)."""
    quat = rows[:, 3:7].astype(np.float32)
    up_z = 1 - 2 * np.square(quat[:, 1:3]).sum(axis=1) / np.square(quat).sum(axis=1)
    low_or_tilted = (rows[:, 2] < 0.45) | (up_z < 0.5)
    edges = np.flatnonzero(np.diff(low_or_tilted.astype(np.int8), prepend=0, append=0))
    intervals = []
    for begin, end in edges.reshape(-1, 2):
        if end - begin < 8:
            continue
        for frame in (int(begin), int(end) - 1):
            left, right = max(0, frame - 50), min(len(rows), frame + 101)
            if intervals and left <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(right, intervals[-1][1]))
            else:
                intervals.append((left, right))
    return intervals


def pack_library(motions, output, joints, *, recovery_windows=False):
    import torch

    paths = sorted(motions.glob("*.npz"))
    if not paths:
        raise ValueError(f"No NPZ clips in {motions}")
    names, starts, lengths = [], [], []
    windows = []
    source_names = {path.stem for path in paths}
    total = 0
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        raw = Path(temporary) / "reference.bin"
        with raw.open("wb") as stream:
            for path in paths:
                rows = reference_rows(path, joints)
                rows.tofile(stream)
                names.append(path.stem)
                starts.append(total)
                lengths.append(len(rows))
                total += len(rows)
                if recovery_windows:
                    for begin, end in recovery_intervals(rows):
                        name = f"{path.stem}__recovery_{begin}_{end}"
                        if name in source_names:
                            raise ValueError(
                                f"Recovery window name collides with source clip: {name}"
                            )
                        rows[begin:end].tofile(stream)
                        names.append(name)
                        starts.append(total)
                        lengths.append(end - begin)
                        total += end - begin
                        windows.append(
                            {
                                "source": path.stem,
                                "name": name,
                                "start": begin,
                                "end": end,
                            }
                        )
                del rows
        reference = torch.from_file(
            str(raw), size=total * 71, dtype=torch.float16
        ).reshape(total, 71)
        payload = dict(ref=reference, starts=starts, lengths=lengths, names=names)
        staging = Path(temporary) / "library.pt"
        torch.save(payload, staging)
        staging.replace(output / "library.pt")
    result = {
        "library": "library.pt",
        "clips": len(names),
        "frames": total,
        "fps": 50,
        "dtype": "float16",
    }
    if recovery_windows:
        result.update(source_clips=len(paths), recovery_windows=windows)
    return result
