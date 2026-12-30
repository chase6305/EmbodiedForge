"""Timing, derivatives and deployment integrity for the two-arm hold."""

import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs/experiments/assets"
PRIOR = "g1-arc-20261225"


@pytest.fixture
def original(tmp_path):
    pytest.importorskip("mujoco", minversion="3.10")
    from embodiedforge.basketball.recovery import Recovery
    from embodiedforge.basketball.scene import build_scene

    xml = tmp_path / "court.xml"
    with ZipFile(ASSETS / (PRIOR + ".zip")) as archive:
        xml.write_bytes(archive.read(f"{PRIOR}/bundle/court.xml"))
        manifest = json.loads(archive.read(f"{PRIOR}/soft/manifest.json"))
        data = archive.read(f"{PRIOR}/bundle/recovery.npz")
        early = archive.read(f"{PRIOR}/soft/wrist.npz")
    model = build_scene(xml, form="overhead")
    base = Recovery.load(data, model, manifest["checkpoint_sha256"])
    return model, manifest, base, early


def _arrays():
    from embodiedforge.basketball.recovery import START
    from embodiedforge.basketball.wrist import HOLD_FIRST, HOLD_STOP, PITCH_STOP

    motion = np.zeros((HOLD_STOP - HOLD_FIRST, 29))
    pitch = np.zeros(PITCH_STOP - START)
    return motion, pitch


def test_composite_preserves_wrist_prefix_and_terminal_targets(original):
    from embodiedforge.basketball import wrist
    from embodiedforge.basketball.recovery import FOLLOW, START

    model, manifest, base, early = original
    before = wrist.apply(early, manifest, model, base)
    motion, pitch = _arrays()
    split = START - wrist.HOLD_FIRST
    motion[split - 8 : split + 9, 18] = 0.0003
    pitch[:11] = 0.0004
    data = wrist.with_hold(early, manifest, motion, pitch)
    full = dict(manifest, wrist={"sha256": sha256(data).hexdigest()})
    after = wrist.apply(data, full, model, base)
    assert not any(
        x.flags.writeable for x in (after.targets, after.expected, after.follow)
    )
    stop = wrist.HOLD_FIRST + 1 - FOLLOW
    assert after.follow[:stop].tobytes() == before.follow[:stop].tobytes()
    np.testing.assert_allclose(
        after.follow[-split:] - before.follow[-split:], motion[:split], atol=1e-15
    )
    np.testing.assert_allclose(
        after.targets[: len(motion) - split] - before.targets[: len(motion) - split],
        motion[split:],
        atol=1e-15,
    )
    np.testing.assert_allclose(
        after.expected[: len(pitch)] - before.expected[: len(pitch)], pitch, atol=1e-15
    )
    assert np.array_equal(
        after.targets[len(motion) - split :], base.targets[len(motion) - split :]
    )
    assert np.array_equal(after.expected[len(pitch) :], base.expected[len(pitch) :])
    with pytest.raises(ValueError, match="without a hold"):
        wrist.with_hold(data, full, motion, pitch)
    with pytest.raises(ValueError, match="verified"):
        wrist.with_hold(early + b"x", manifest, motion, pitch)
    with pytest.raises(ValueError, match="base deployment"):
        wrist.apply(data, dict(full, policy_sha256="0" * 64), model, base)


def test_hold_rejects_partial_or_unsafe_transitions(original):
    from embodiedforge.basketball import wrist

    model, manifest, base, early = original
    for tick, value in ((0, 0.01), (-1, 0.01), (5, np.nan), (80, 1.5)):
        motion, pitch = _arrays()
        motion[tick, 18] = value
        with pytest.raises(ValueError, match="transition"):
            wrist.apply(
                wrist.with_hold(early, manifest, motion, pitch), manifest, model, base
            )
    for idx, value in ((-1, 0.001), (15, np.inf), (22, 0.3)):
        motion, pitch = _arrays()
        pitch[idx] = value
        with pytest.raises(ValueError, match="transition"):
            wrist.apply(
                wrist.with_hold(early, manifest, motion, pitch), manifest, model, base
            )
    whole = wrist.with_hold(early, manifest, *_arrays())
    with np.load(io.BytesIO(whole), allow_pickle=False) as source:
        fields = dict(source)
    for key in ("hold_first", "pitch_change", "hold"):
        out = io.BytesIO()
        np.savez_compressed(out, **{k: v for k, v in fields.items() if k != key})
        with pytest.raises(ValueError, match="base deployment"):
            wrist.apply(out.getvalue(), manifest, model, base)


def test_hold_kinematics_and_adjoint(original):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import mujoco as mj

    from embodiedforge.basketball.contacts import ArmPoses
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import PADS

    model, _, _, _ = original
    q, _ = reference(model)
    data = mj.MjData(model)
    data.qpos[:] = q
    mj.mj_kinematics(model, data)
    axes = np.stack(
        [data.xmat[model.geom(name).bodyid[0]].reshape(3, 3)[:, 0] for name in PADS]
    )
    x = torch.tensor(q[None, None], requires_grad=True)
    fn = ArmPoses(model, finger_axis=True)
    pose = fn(x)
    assert torch.equal(pose[..., :12], ArmPoses(model)(x))
    np.testing.assert_allclose(pose[0, 0, :, 12:].detach().numpy(), axes, atol=1e-14)
    direction = torch.zeros_like(x)
    direction[:, :, 22:36] = torch.linspace(-0.7, 0.9, 14, dtype=x.dtype)
    grad = torch.autograd.grad(pose[..., 12:].sum(), x)[0]
    step = 1e-6
    with torch.no_grad():
        diff = fn(x + step * direction) - fn(x - step * direction)
    assert (grad * direction).sum().item() == pytest.approx(
        diff[..., 12:].sum().item() / (2 * step), abs=1e-8
    )


def test_recipe_includes_both_feedback_paths(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "examples"))
    from train_g1_arc import recipe

    args = (Path("previous"), Path("run"), "mjbatch", 4)
    soft = list(recipe(*args, refine_wrist=True))
    full = list(recipe(*args, hold=True))
    assert full[: len(soft)] == soft
    tail = dict(full[len(soft) :])
    assert len(tail) == 6
    fit = tail["hold"]
    assert fit[0] == "fit-hold"
    assert fit[fit.index("--threads") + 1] == 2
    assert fit[fit.index("--bundle") + 1] == Path("run/deploy-soft")
    export = tail["deploy-hold"]
    assert export[export.index("--wrist") + 1] == Path("run/hold")
    for mode in ("hold-eval", "hold-joints"):
        assert ("--encoder-only" in tail[mode]) == mode.endswith("joints")
        assert tail["audit-" + mode][-1] == Path("run") / mode
