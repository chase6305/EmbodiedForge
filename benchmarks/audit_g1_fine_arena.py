"""Audit the sixteen G1 shots on an independent flexible net for each reset.

The same four exported graphs run at 500 Hz throughout. Each measurement
uses the native solver clock. Only the optional visual archive is sampled
at 100 Hz, with one ball and one deformable net per trajectory.
"""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as court
import g1_fine_slip as slip
import numpy as np
from g1_fine_momentum import SOURCES
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.court import KNOTS
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import RISE, SUPPORT
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import CUP_END, SPOTS, STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

STEP = 5
FPS = round(1 / (DT * STEP))


def measured(trace, delay, factor):
    """Use distal solver rows in the same order as the training sensors."""
    if (
        type(delay) is not int
        or not 0 <= delay <= 10
        or type(factor) is not int
        or factor not in (2, 4)
        or trace.right_slip_m_s is None
    ):
        raise ValueError("Expected a fine-clock contact recording")
    use = slice((RISE.start + delay) * factor, (CUP_END + delay) * factor)
    digits = [REGIONS.index(t) for t in SUPPORT[:2]]
    load = trace.distal_n[use, slip.RIGHT][:, digits]
    v = slip.signals(load, trace.right_slip_m_s[use], substeps=factor)
    return {k: float(x) for k, x in v.items()}


def checked_shot(
    actor, key, slot, fixed_ticks, expected, motion, *, return_trace=False, mesh=None
):
    """Restore one exact grid member in the court, including its shared noise stream."""
    from audit_g1_fine_grip_surface import condition

    f = key[-1]
    trial = condition(key, slot)
    if fixed_ticks is not None:
        if type(fixed_ticks) is not int or fixed_ticks != 3:
            raise ValueError("Unexpected fixed queue")
        trial["delay"] = fixed_ticks
    delay = trial["delay"]
    if delay != expected["queue"]:
        raise ValueError("The saved motor queue does not match this shot")
    result, trace = court.shoot(
        actor, trial, f, record=True, court="arena", balance=True
    )
    result["slip"] = measured(trace, delay, f)
    if mesh is not None:
        points, closest = mesh.measure(trace, f, radius=trial["radius"])
        result["surface"] = contact_gaps(points, closest)
    check = {
        k: result["hold"][k]
        for k in ("six_n", "pair_n", "pair_missing_ms", "six_longest_ms")
    }
    check["guide_recontacts"] = result["guide_recontacts"]
    check["error_mm"] = 10 * result["free_radial_cm"]
    for actual, reference in ((check, expected), (result["slip"], motion)):
        for name, value in actual.items():
            # The grid uses the local launch origin. Here the hoop is in world coordinates.
            atol = 1.0e-3 if name == "error_mm" else 2.0e-5
            np.testing.assert_allclose(
                value, reference[name], rtol=0, atol=atol, err_msg=name
            )
    return (result, trace) if return_trace else result


def replay_warnings(before, after, data, affected, fixed_ticks, *, surfaces=False):
    """Count actual outcomes for the union of warnings. Never extrapolate to a hit rate."""
    result = {}
    for label, folder, (grid, motion) in zip(
        ("before", "after"), (before, after), data, strict=True
    ):
        actor = Deployment(folder / "deploy")
        mesh = None
        if surfaces:
            from audit_g1_fine_surface import Surfaces

            mesh = Surfaces(actor.model(), None)
        rows = []
        for case in affected:
            i, j = case["index"], case["slot"]
            shot = checked_shot(
                actor,
                case["profile"],
                j,
                fixed_ticks,
                grid[i, j],
                motion[i, j],
                mesh=mesh,
            )
            rows.append(shot)
            case.setdefault("arena", {})[label] = shot
        result[label] = dict(
            shots=len(rows),
            made=sum(bool(x["made"]) for x in rows),
            swishes=sum(bool(x["swish"]) for x in rows),
            cleared_net=sum(bool(x["net"]["cleared_below_net"]) for x in rows),
        )
        if surfaces:
            result[label]["contact"] = {
                name: sum(row["surface"][name] for row in rows)
                for name in ("samples", "visible_gaps", "positive_collider")
            }
        print("arena", label, result[label], flush=True)
    return result


def capture(trace, factor):
    if trace.net is None or trace.net.shape != (STEPS * factor + 1, *KNOTS.shape):
        raise ValueError("Expected one complete physical net")
    step = slice(None, None, factor * STEP)
    return trace.states[step, :43].copy(), trace.net[step].copy()


FOCUS = tuple(range(len(SPOTS)))
HAND_SAMPLES = 320 * 4


def contact_gaps(patches, closest):
    """Report signed gaps only for the distal samples carrying real force."""
    if (
        patches.ndim != 2
        or patches.shape[1] != 6
        or not len(patches)
        or not np.isfinite(patches).all()
        or np.any(patches[:, 3] <= court.EPS_N)
        or np.any(np.diff(patches[:, 0]) < 0)
        or not np.all(np.isin(patches[:, 1], [0, 1]))
        or not np.all(np.isin(patches[:, 2], np.arange(len(court.TIPS))))
    ):
        raise ValueError("Incomplete or invalid surface sample")
    mismatch = patches[:, 4] - patches[:, 5]
    return dict(
        samples=len(patches),
        visible_gap_mm=[float(patches[:, 4].min()), float(patches[:, 4].max())],
        collider_gap_mm=[float(patches[:, 5].min()), float(patches[:, 5].max())],
        visible_gaps=int((patches[:, 4] > 0).sum()),
        positive_collider=int((patches[:, 5] > 0).sum()),
        gap_difference_mm=[float(mismatch.min()), float(mismatch.max())],
        closest_mm=closest,
    )


def verify_patches(folder, record):
    doc = record["patches"]
    path = folder / doc["file"]
    dt = record["integration_us"] / 1000
    if (
        dt not in (0.5, 1.0, 2.0)
        or tuple(doc["tips"]) != tuple(court.TIPS)
        or tuple(doc["sides"]) != tuple(court.SIDES)
        or doc["columns"]
        != ["ms", "side", "tip", "normal_n", "visible_mm", "collider_mm"]
    ):
        raise ValueError("Unknown clock or contact layout")
    if file_sha256(path) != doc["sha256"] or len(record["shots"]) != len(SPOTS):
        raise ValueError("Wrong contact archive")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {str(i) for i in FOCUS}:
            raise ValueError("Expected an archive for all sixteen positions")
        for i, row in enumerate(record["shots"]):
            p = z[str(i)]
            report = row["shot"]["surface"]
            if (
                contact_gaps(p, report["closest_mm"]) != report
                or np.any(p[:, 0] < 0)
                or np.any(p[:, 0] != np.rint(p[:, 0] / dt) * dt)
                or np.any(p[:, 0] >= STEPS * DT * 1000)
            ):
                raise ValueError("Inconsistent surface measurements")


def hand_capture(surfaces, trace, trial, closest):
    """Retain incoming poses and loads at 2 kHz through separation."""
    n = HAND_SAMPLES
    if not 0 < trace.release < n or (trace.distal_n[n:] > court.EPS_N).any():
        raise ArithmeticError("Separation outside the hand close-up")
    from g1_wrist_mesh import from_poses

    centers = from_poses(surfaces.m, trace.states[:n])
    proximal = np.empty((n, 2, 2))
    for i, side in enumerate(court.SIDES):
        for j, name in enumerate(("palm", "thumb")):
            distance, _ = surfaces.proximal[i, name].nearest(centers[:, i])
            gap = 1000 * (distance - trial["radius"])
            np.testing.assert_allclose(
                gap[: trace.release].min(), closest[f"{side}_{name}"], atol=1e-8, rtol=0
            )
            proximal[:, i, j] = gap
    data = dict(
        qpos=trace.states[:n, :43].copy(),
        proximal=proximal,
        distal=trace.distal_n[:n].copy(),
        hands=trace.regions[:n].sum(axis=-1),
        wrist=trace.guard_peak_n[:n].copy(),
        tangent=trace.right_slip_m_s[:n].copy(),
        force=trace.ball_forces_n[:n, :, :].copy(),
        inferred=trace.inferred_force_n[:n].copy(),
    )
    return data


def load_hands(folder, rec, states):
    """Validate a hand replay against the independently stored court movie."""
    doc = rec["hands"]
    path = folder / "hands.npz"
    if (
        rec["integration_us"] != 500
        or rec["delay_ticks"] != 0
        or tuple(doc["spots"]) != FOCUS
        or tuple(doc["digits"]) != tuple(court.TIPS)
        or doc["file"] != path.name
        or doc["sha256"] != file_sha256(path)
    ):
        raise ValueError("Wrong hand replay or sensing clock")
    with np.load(path, allow_pickle=False) as z:
        arrays = dict(z)
    dims = dict(
        qpos=(43,),
        proximal=(2, 2),
        distal=(2, len(court.TIPS)),
        hands=(2,),
        wrist=(2,),
        tangent=(2, 3),
        force=(len(SOURCES), 3),
        inferred=(3,),
    )
    if set(dims) != set(arrays) or any(
        a.shape != (len(FOCUS), HAND_SAMPLES, *dims[k])
        or not np.isfinite(a).all()
        or (k in ("distal", "hands", "wrist") and a.min() < 0)
        for k, a in arrays.items()
    ):
        raise ValueError("Invalid physical hand recording")
    if np.any(arrays["distal"].sum(axis=-1) > arrays["hands"] + 1e-7):
        raise ValueError("Distal forces exceed total hand loads")
    np.testing.assert_allclose(
        arrays["force"].sum(axis=2), arrays["inferred"], rtol=0, atol=2e-5
    )
    stride = 4 * STEP
    coarse = arrays["qpos"][:, ::stride]
    np.testing.assert_array_equal(coarse, states[list(FOCUS), : coarse.shape[1]])
    digits = [REGIONS.index(t) for t in SUPPORT[:2]]
    ticks = slice(4 * RISE.start, 4 * CUP_END)
    for i, index in enumerate(FOCUS):
        shot = rec["shots"][index]["shot"]
        count = np.count_nonzero(arrays["distal"][i] > court.EPS_N)
        if count != shot["surface"]["samples"]:
            raise ValueError("Mismatched surface samples")
        normal = arrays["distal"][i, ticks, 1][:, digits]
        slip_data = slip.signals(normal, arrays["tangent"][i, ticks], substeps=4)
        for k, x in slip_data.items():
            np.testing.assert_allclose(x, shot["slip"][k], rtol=0, atol=1e-9)
    return arrays


def court_pass(actor, factor, delay, archive, surfaces=None, patches=None):
    results = []
    poses, nets, hands = [], [], []
    observations = {}
    for trial in court.sample(0, 0, False):
        trial["delay"] = delay
        shot, trace = court.shoot(
            actor, trial, factor, record=True, court="arena", balance=True
        )
        if factor in (2, 4):
            shot["slip"] = measured(trace, delay, factor)
            np.testing.assert_allclose(
                shot["slip"]["pair_loaded_ms"] + shot["hold"]["pair_missing_ms"],
                240.0,
                atol=1e-10,
                rtol=0,
            )
        if archive or patches:
            points, closest = surfaces.measure(trace, factor, radius=trial["radius"])
            shot["surface"] = contact_gaps(points, closest)
            if patches:
                observations[str(len(results))] = points
        if archive:
            pose, net = capture(trace, factor)
            poses.append(pose)
            nets.append(net)
            hands.append(hand_capture(surfaces, trace, trial, closest))
        results.append({"trial": trial, "shot": shot})
    summary = court.summarize([r["shot"] for r in results])
    if factor in (2, 4):
        summary["mean_slip"] = {
            k: float(np.mean([r["shot"]["slip"][k] for r in results]))
            for k in slip.METRICS
        }
    doc = dict(
        integration_us=round(1e6 * DT / factor),
        delay_ticks=delay,
        shots=results,
        summary=summary,
    )
    if patches:
        np.savez_compressed(patches, **observations)
        doc["patches"] = dict(
            file=patches.name,
            sha256=file_sha256(patches),
            columns=["ms", "side", "tip", "normal_n", "visible_mm", "collider_mm"],
            sides=court.SIDES,
            tips=tuple(court.TIPS),
        )
        verify_patches(patches.parent, doc)
    if archive:
        np.savez_compressed(archive, states=np.stack(poses), net=np.stack(nets))
        doc["video"] = dict(file=archive.name, sha256=file_sha256(archive), fps=FPS)
        path = archive.with_name("hands.npz")
        np.savez_compressed(
            path, **{k: np.stack([v[k] for v in hands]) for k in hands[0]}
        )
        doc["hands"] = dict(
            file=path.name,
            sha256=file_sha256(path),
            spots=FOCUS,
            digits=tuple(court.TIPS),
        )
    return doc


def fingerprints(report):
    """Keep applied commands, robot and ball states, and court outcomes per spot."""
    if (
        report["kind"] != "g1-fine-arena"
        or report["simulation_only"] is not True
        or report["control_period_us"] != 2000
        or not report["records"]
    ):
        raise ValueError("Expected a 500 Hz G1 arena report")
    records = {}
    for key, rec in report["records"].items():
        q, us = rec["delay_ticks"], rec["integration_us"]
        if (
            q not in (0, 3)
            or us not in (500, 1000, 2000)
            or key != f"q{q}_s{2000 // us}"
        ):
            raise ValueError("Inconsistent shot clock")
        rows = []
        for item, spot in zip(rec["shots"], SPOTS, strict=True):
            trial, shot = item["trial"], item["shot"]
            if trial["delay"] != q or trial["spot"]["name"] != spot.name:
                raise ValueError("Inconsistent shot order or delay")
            rows.append(
                dict(
                    spot=spot.name,
                    commands=shot["commands_sha256"],
                    states=shot["states_sha256"],
                    made=shot["made"],
                    swish=shot["swish"],
                    cleared=shot["net"]["cleared_below_net"],
                )
            )
        records[key] = rows
    return dict(frozen=report["frozen"], records=records)


def check_reference(report, expected):
    """Compare every requested clock, allowing a subset of the reference clocks."""
    current = fingerprints(report)
    if expected["frozen"] != current["frozen"]:
        raise ValueError("Reference is for a different frozen G1 model")
    for key, rows in current["records"].items():
        if key not in expected["records"]:
            raise ValueError(f"Missing reference clock {key}")
        for actual, saved in zip(rows, expected["records"][key], strict=True):
            if actual != saved:
                changed = [k for k, v in actual.items() if saved.get(k) != v]
                raise ValueError(
                    f"Replay differs at {key} {actual['spot']} fields {changed}"
                )


def run(
    model,
    output,
    *,
    movie=False,
    surfaces=False,
    clocks=(1, 2, 4),
    delays=(0, 3),
    reference=None,
):
    if (
        not clocks
        or any(type(f) is not int or f not in court.FACTORS for f in clocks)
        or len(set(clocks)) != len(clocks)
        or not delays
        or any(type(q) is not int or q not in (0, 3) for q in delays)
        or len(set(delays)) != len(delays)
        or movie
        and (4 not in clocks or 0 not in delays)
    ):
        raise ValueError("Invalid arena clocks, delays or movie request")
    source = model / "frozen.json"
    sha = file_sha256(source)
    spec = json.loads(source.read_bytes())
    if spec["simulation_only"] is not True or spec["deploy"] != bundle_identity(
        model / "deploy"
    ):
        raise ValueError("Unrecognized simulation policy")
    actor = Deployment(model / "deploy")
    output.mkdir(parents=True, exist_ok=False)
    meshes = None
    if surfaces or movie:
        from audit_g1_fine_surface import Surfaces

        meshes = Surfaces(actor.model(), None)
    rows = {}
    for delay in delays:
        for f in clocks:
            name = f"q{delay}_s{f}"
            archive = (
                output / "arena.npz" if (movie and f == 4 and delay == 0) else None
            )
            path = output / f"tips_{name}.npz" if surfaces else None
            rows[name] = court_pass(actor, f, delay, archive, meshes, path)
            s = rows[name]["summary"]
            print(
                name,
                s["made"],
                s["swishes"],
                s["net"],
                s["hold"],
                s["peak_demand_fraction"],
                flush=True,
            )
    if (
        file_sha256(source) != sha
        or bundle_identity(model / "deploy") != spec["deploy"]
    ):
        raise ValueError("Changed policy during physical scoring")
    report = dict(
        simulation_only=True,
        kind="g1-fine-arena",
        frozen=sha,
        source=spec["deploy"],
        control_period_us=2000,
        records=rows,
    )
    if reference is not None:
        check_reference(report, json.loads(reference.read_bytes()))
        print("Matched recorded commands, states and outcomes", flush=True)
    write_json(output / "run.json", report)
    if movie:
        rec, states, _ = load_movie(output)
        load_hands(output, rec, states)
    return report


def load_movie(folder):
    doc = json.loads((folder / "run.json").read_bytes())
    rec = doc["records"]["q0_s4"]
    movie = rec["video"]
    archive = folder / "arena.npz"
    if (
        doc["kind"] != "g1-fine-arena"
        or doc["simulation_only"] is not True
        or doc["control_period_us"] != 2000
        or rec["delay_ticks"] != 0
        or rec["integration_us"] != 500
        or movie["fps"] != FPS
        or movie["file"] != archive.name
        or file_sha256(archive) != movie["sha256"]
        or [item["trial"] for item in rec["shots"]] != list(court.sample(0, 0, False))
    ):
        raise ValueError("Changed physical replay or target sequence")
    with np.load(archive, allow_pickle=False) as a:
        states, net = a["states"], a["net"]
    shape = (len(SPOTS), STEPS // STEP + 1)
    if (
        states.shape != (*shape, 43)
        or net.shape != (*shape, *KNOTS.shape)
        or not np.isfinite(states).all()
        or not np.isfinite(net).all()
    ):
        raise ValueError("Invalid physical movie arrays")
    return rec, states, net


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--movie",
        action="store_true",
        help="Keep 100 Hz poses for the 0.5 ms nominal shots",
    )
    p.add_argument(
        "--surfaces",
        action="store_true",
        help="Check all loaded fingertip samples and archive their gaps on each clock",
    )
    p.add_argument("--clocks", type=int, nargs="+", default=court.FACTORS)
    p.add_argument("--delays", type=int, nargs="+", default=(0, 3))
    p.add_argument(
        "--reference",
        type=Path,
        help="Check each shot against saved arena fingerprints",
    )
    run(**vars(p.parse_args()))
