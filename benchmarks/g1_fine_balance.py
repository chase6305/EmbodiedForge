"""Use only training profiles to refine the G1 stance on two integration clocks.

Launch rows store a sensor history and a native state at the arrival of
motor command 220. The saved crossing labels predate the last aim fit.
Recompute commands and all scores for each policy under comparison.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import g1_foot_load as ft
import g1_foot_loss as loss
import g1_substep_release as rs
import g1_substep_trials as trials
import numpy as np
from fit_g1_fine_contact import read
from fit_g1_foot_load import solve
from g1_lift_storage import check_readings, verify_samples, write_array

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.motion import reference
from embodiedforge.runtime.artifacts import write_json

CLOCKS = (2, 4)
WEIGHT_LIMIT = 4.25


def launch_data(fine):
    samples = fine / "samples"
    manifest = read(fine / "frozen.json")
    verify_samples(samples / "run.json", manifest["samples"])
    info = read(samples / "run.json")
    data = []
    seen = set()
    for tag in ("profiles", "additional"):
        folder = samples / tag
        for leaf in ("run.json", "launch.npy"):
            verify_samples(folder / leaf, info["files"][f"{tag}/{leaf}"])
        doc = read(folder / "run.json")
        grid = np.load(folder / "launch.npy", mmap_mode="r", allow_pickle=False)
        if (
            doc["source"] != info["labels"]
            or doc["sha"] != info["files"][f"{tag}/launch.npy"]
            or grid.dtype != trials.LAUNCH_FORMAT
            or grid.shape != (len(doc["cases"]), trials.SHOTS)
        ):
            raise ValueError("Mismatched launch archive")
        check_readings(grid)
        for i, (label, rows) in enumerate(zip(doc["cases"], grid, strict=True)):
            split, kind, index, factor = label
            key = (kind, index, factor)
            if (
                split not in ("train", "development")
                or factor not in CLOCKS
                or type(factor) is not int
                or key in seen
            ):
                raise ValueError("Invalid or repeated launch profile")
            seen.add(key)
            data.append(((tag, i, *label), rows))
    return data


def prepare(actor, xml, rows, factor):
    if (
        type(factor) is not int
        or factor not in CLOCKS
        or not len(rows)
        or any(np.any(rows[k] != rows[k][0]) for k in ("dynamic", "shift"))
    ):
        raise ValueError("Expected a single profile and a refined integration clock")
    model = ft.instrumented_profile(
        xml, rows["dynamic"][0], rows["shift"][0, 0], rows["shift"][0, 1:]
    )
    # Reference targets are specified on the motor clock.
    base = reference(model)[1]
    model.opt.timestep = ft.DT / factor
    commands = rs.commands(actor, rows)
    tail = np.broadcast_to(
        base[ft.CUP_END : ft.END], (len(rows), ft.END - ft.CUP_END, model.nu)
    )
    actions = np.concatenate((commands, tail), axis=1).repeat(factor, axis=1)
    return model, rows["state"].copy(), actions


def choose(scores, cases, limit=16):
    """Rank within each clock. Retain representative weak soles and load peaks."""
    if (
        type(limit) is not int
        or limit < 1
        or scores.shape != (len(cases), trials.SHOTS, len(ft.FIELDS))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Unexpected stance scores")
    sel = defaultdict(list)
    factors = np.array([k[-1] if k[2] == "train" else 0 for k in cases])
    for f in (2, 4):
        eligible = np.flatnonzero(factors == f)
        if not len(eligible):
            raise ValueError("Missing training data for a refined clock")
        for col, sign, count in [
            (4, -1, limit),
            (5, -1, max(2, limit // 3)),
            (0, 1, 3),
            (9, -1, 2),
        ]:
            values = scores[eligible, :, col] * sign
            taken = 0
            for k in np.argsort(values.ravel(), kind="stable"):
                i, j = map(int, np.unravel_index(k, values.shape))
                i = int(eligible[i])
                if len(sel[i]) >= (2 if col == 4 else 3) or j in sel[i]:
                    continue
                sel[i].append(j)
                taken += 1
                if taken == count:
                    break
    return dict(sel)


def recover(source, teacher, actor, data, rows, selection):
    programs = ContactPrograms()
    basis = loss.controls(actor)
    groups = []
    for i, js in selection.items():
        case, z = rows[i]
        if case[2] != "train":
            raise ValueError("A development case cannot be used for training")
        f = case[-1]
        m, x, u = prepare(teacher, source, z[js], f)
        paths, scores = ft.measure(m, x, u, substeps=f)
        np.testing.assert_allclose(data[i, js], scores, rtol=1e-7, atol=1e-8)
        if np.max(scores[:, 12]) >= ft.START - 1:
            raise ValueError("Sole correction would overlap hand support")
        t = ft.WINDOW * f
        g = loss.Recovery(
            m,
            paths[:, t - 1, 1:],
            u[:, t:],
            np.ones((len(js), 1)),
            basis.repeat(f, axis=0),
            programs,
        )
        groups.append(g)
    return groups


def stance(out, xml, teacher, actor, rows, data, workers, *, polish=False):
    """Fit one shared increment in the existing near and far pitch banks."""
    key = [k for k, r in rows]
    selection = choose(data, key)
    write_json(
        out / "samples.json",
        dict(rows=[[i, key[i], js] for i, js in selection.items()]),
    )
    groups = recover(xml, teacher, actor, data, rows, selection)
    weights = np.zeros((1, groups[0].directions.shape[-1]))
    checks = []
    for group in groups:
        group.reinforce = True
    for factor in CLOCKS:
        group = next(
            g
            for g in groups
            if len(g.initial) == 1 and round(ft.DT / g.sim.model.opt.timestep) == factor
        )
        checks.append(
            dict(factor=factor, **loss.audit(group, weights, 141023 + factor))
        )
    write_json(out / "checks.json", dict(reports=checks))
    history = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in solve(
            groups,
            6 if polish else 10,
            weights,
            step_limit=0.29 if polish else 0.73,
            weight_limit=1.5 if polish else WEIGHT_LIMIT,
            pool=pool,
        ):
            history.append(dict(weights=weights.tolist(), **item))
            print("stance", item["step"], item["min_force_n"], flush=True)
    if len(history) < 2:
        raise ArithmeticError("No accepted stance update")
    write_json(out / "history.json", dict(history=history))
    return weights


def install_stance(actor, weights):
    """Adding the same increment at both ends cancels the range interpolation."""
    dims = loss.controls(actor)
    if (
        weights.shape != (1, dims.shape[-1])
        or not np.isfinite(weights).all()
        or abs(weights).max() > WEIGHT_LIMIT
    ):
        raise ValueError("Invalid post-release leg correction")
    if actor.stance_rate is None or actor.stance_near is None:
        raise ValueError("Expected the two distance-conditioned stance banks")
    system = np.vstack((weights, np.zeros_like(weights)) * 2)
    loss.apply(actor, system)
    return dims @ weights[0]


def verify_change(a, b, expected):
    """Check *all* untouched targets exactly, including the pre-release legs."""
    if (
        a.shape != b.shape
        or a.ndim != 3
        or not a.shape[0]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or expected.shape != a.shape[1:]
        or not np.isfinite(expected).all()
    ):
        raise ValueError("Incompatible command windows")
    fixed = expected == 0
    if not np.array_equal(a[:, fixed], b[:, fixed]):
        raise ArithmeticError("A fixed motor target changed")
    error = np.max(np.abs(b - a - expected))
    if not error <= 3e-7:
        raise ArithmeticError("ONNX increment does not match the fitted command")
    return float(error)


def scan(rows, actor, xml, out, workers, *, base=None, expected=None):
    """Replay the release and identify the limiting actuator before clipping."""
    if (base is None) != (expected is None):
        raise ValueError("A command comparison requires a parent and an increment")

    def one(item):
        case, z = item
        f = case[-1]
        m, x, u = prepare(actor, xml, z, f)
        error = 0.0
        if base is not None:
            error = verify_change(
                rs.commands(base, z), u[:, ::f][:, : rs.WINDOW], expected
            )
        path, scores = ft.measure(m, x, u, substeps=f)
        pre = np.concatenate((x[:, None], path[:, :-1]), axis=1)
        effort = (
            (u - pre[:, :, 8:37]) * m.actuator_gainprm[:, 0]
            + pre[:, :, 50:79] * m.actuator_biasprm[:, 2]
        ) / m.actuator_forcerange[:, 1]
        i = np.arange(len(x))
        t, joint = divmod(abs(effort).reshape(len(x), -1).argmax(1), m.nu)
        peak = effort[i, t, joint]
        np.testing.assert_allclose(abs(peak), scores[:, 10], atol=1e-9, rtol=1e-9)
        return scores, np.column_stack((peak, t / f + ft.grip.START, joint)), error

    with ThreadPoolExecutor(max_workers=workers) as pool:
        measures, limits, errors = zip(*pool.map(one, rows), strict=True)
    scores = np.stack(measures)
    peaks = np.stack(limits)
    keys = [key for key, z in rows]
    stats = {}
    for split in ("train", "development"):
        for factor in CLOCKS:
            mask = [k[2] == split and k[-1] == factor for k in keys]
            group = scores[mask]
            stats[f"{split}-{factor}"] = dict(
                **ft.summarize(group), saturated=int((group[..., 10] >= 1.0).sum())
            )
    if scores[..., 12].max() >= ft.START - 1:
        raise ArithmeticError("Post-release pulse no longer clear of hand contact")
    write_json(
        out / "run.json",
        dict(
            cases=keys,
            fields=ft.FIELDS,
            values=write_array(out / "values.npy", scores),
            peaks=write_array(out / "peaks.npy", peaks),
            peak_fields=["signed_request", "tick", "joint"],
            summary=stats,
            conversion_rad=max(errors),
        ),
    )
    return scores, peaks
