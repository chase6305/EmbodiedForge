"""Keep the macro film synchronized with the pre-step MuJoCo samples."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def movie(monkeypatch):
    for module in ("mujoco", "PIL", "scipy", "torch", "trimesh"):
        pytest.importorskip(module)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import render_g1_hand_camera

    return render_g1_hand_camera


@pytest.mark.parametrize("detail,clean", [(True, False), (False, False), (False, True)])
def test_repeated_images_and_view_changes_share_physics_time(movie, detail, clean):
    from review_g1_shot import camera_clock

    rows = list(movie.schedule(detail_only=detail, clean=clean))
    chapters = []
    frames = 0
    previous = None
    for row in rows:
        assert row["frame"] == frames
        assert row["count"] > 0
        frames += row["count"]
        if row["held"] or row["view"] != previous:
            chapters.append(dict(frame=row["frame"], title=movie.title(row)))
        previous = row["view"]
        row["image_sha256"] = "a" * 64
    film = dict(
        kind="g1-hand-camera-film",
        detail_only=detail,
        clean=clean,
        dt=0.002,
        fps=50,
        frames=frames,
        chapters=chapters,
        timeline=rows,
    )
    clock = camera_clock(film, detail_only=detail, clean=clean)
    cam = clock["camera"]
    assert [clock["frames"][i] for i, _ in clock["events"]] == [
        c["frame"] for c in chapters
    ]
    assert cam["ticks"][-98:] == list(range(180, 278))
    assert len(rows) == (98 if detail else 283)
    if not detail:
        assert cam["ticks"].count(228) == 3
        assert len(set(cam["views"])) == 4
        assert [r["tick"] for r in rows if r["view"] == "left"] == list(range(205, 261))
    if clean:
        assert not any(r["held"] for r in rows)
    else:
        assert all(
            r["held"] for r in rows if r["view"] == "detail" and 226 <= r["tick"] <= 229
        )
    # The same number of video frames can hide a swap of two adjacent poses.
    rows[-2]["tick"] = rows[-1]["tick"]
    with pytest.raises(ValueError, match="sequence"):
        camera_clock(film, detail_only=detail, clean=clean)


def test_camera_table_checks_both_gaps_and_does_not_infer_load(movie):
    meta = dict(
        kind="g1-hand-camera",
        scene_sha256="a",
        count=3,
        release=2,
        dt=0.002,
        sides=["left", "right"],
        tips=["index", "middle", "ring"],
        positive_rays=0,
        positive_colliders=0,
    )
    spec = dict(kind="g1-hand-camera-frames", scene_sha256="a", width=1440, height=810)
    force = np.zeros((3, 2, 3))
    visual = np.full_like(force, 0.5)
    contact = np.full_like(force, 0.6)
    visual[0, 1, 0] = -0.03  # No normal force on this pose.
    force[1, 1, 0], visual[1, 1, 0], contact[1, 1, 0] = 6.64, -0.40, -0.28
    hand = force.sum(-1)
    args = meta, spec, force, visual, contact, hand
    movie.validate(*args)
    for arr, value in (
        (visual, 0.01),
        (contact, 0.01),
        (force, -1.0),
        (force, float("nan")),
        (force, 7.0),
    ):
        saved = arr[1, 1, 0]
        arr[1, 1, 0] = value
        with pytest.raises(ValueError, match="fingertip"):
            movie.validate(*args)
        arr[1, 1, 0] = saved
    meta["sides"].reverse()
    with pytest.raises(ValueError, match="camera"):
        movie.validate(*args)


def test_guide_only_on_little_pad_is_visible_without_inferred_load(movie):
    meta = dict(
        kind="g1-hand-camera",
        scene_sha256="c",
        count=3,
        release=2,
        dt=0.002,
        sides=["left", "right"],
        tips=list(movie.EXTENDED_TIPS),
        positive_rays=0,
        positive_colliders=0,
    )
    spec = dict(kind="g1-hand-camera-frames", scene_sha256="c", width=1440, height=810)
    force = np.zeros((3, 2, 4))
    gap = np.full_like(force, 0.6)
    touch = gap.copy()
    force[0, 0, 3], gap[0, 0, 3], touch[0, 0, 3] = 6.398, -0.652, -0.610
    gap[0, 0, 2], touch[0, 0, 2] = -0.255, -0.223
    hand = force.sum(-1)
    movie.validate(meta, spec, force, gap, touch, hand)
    touch[0, 0, 3] = 0.02
    with pytest.raises(ValueError, match="fingertip"):
        movie.validate(meta, spec, force, gap, touch, hand)
    with pytest.raises(ValueError, match="fingertip"):
        movie.validate(meta, spec, force[:, :, :3], gap, touch, hand)


def test_mesh_transforms_preserve_the_native_body_order(movie):
    from capture_g1_hand_camera import pose

    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    native = SimpleNamespace(
        geom_xmat=np.stack([np.eye(3), turn]).reshape(2, 9),
        geom_xpos=np.array([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]]),
    )
    a = pose(native, np.array([1, 0]))
    np.testing.assert_allclose(
        a @ np.array([1.0, 0, 0, 1.0]), [[1, 3, 3, 1], [1.1, 0.2, 0.3, 1]]
    )


def test_camera_frame_requires_matching_sidecar(movie, tmp_path):
    from PIL import Image

    row = dict(view="detail", tick=227)
    path = tmp_path / "detail-0227.png"
    Image.new("RGB", movie.IMAGE).save(path)
    path.with_suffix(".sha256").write_text(movie.file_sha256(path))
    img, _ = movie.image(tmp_path, row)
    assert img.size == movie.IMAGE
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        movie.image(tmp_path, row)
