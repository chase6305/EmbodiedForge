"""Check the two finger-contact films and the recovered-stance replay.

Bind each film to its own training or evaluation controller. Time in the
training film is measured at the motors, while the comparison films begin
at reset and include each trial's measured delay.
"""

import numpy as np
from g1_palm_review import read, verified

from embodiedforge.basketball.arm_return import START
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256

END = STEPS + HOLD_STEPS


def learning(folder, film, source):
    view, _ = film(folder / "learning")
    fit = read(folder / "history/run.json")
    sample = read(folder / "samples/samples.json")
    verified(folder / "history/run.json", view["source_sha256"])
    verified(folder / "history/weights.npz", fit["sha256"])
    verified(folder / "samples/lift.npz", sample["sha256"])
    verified(folder / "learning/trace.npz", view["trace_sha256"])
    plan = view["timeline"]
    n = len(view["history"])
    if (
        view["kind"] != "g1-finger-pair-learning"
        or fit["kind"] != "g1-finger-pair-fit"
        or not sample["teacher"] == fit["teacher"] == source["base_checkpoint"]
        or sample["policy"] != source["base_policy"]
        or not sample["sha256"]
        == fit["samples"]
        == view["samples_sha256"]
        == source["pair_samples"]
        or fit["sha256"] != source["pair_weights"]
        or view["source_sha256"] != source["pair_history"]
        or n != source["pair_step"] + 1
        or sample["split"] != "train"
        or view["sample"] not in sample["cases"]
        or not sample["entries"] == fit["entries"] == len(sample["cases"])
        or not 0 <= view["delay"] <= 10
        or view["dt"] != DT
        or not view["start"] <= view["focus_tick"] < view["stop"]
        or list(dict.fromkeys(r["mode"] for r in plan))
        != ["compare", "section", "weights"]
        or [r["version"] for r in plan if r["mode"] == "weights"] != list(range(n))
        or any(
            not view["start"] <= r["tick"] < view["stop"]
            or (
                r["tick"] != view["focus_tick"]
                if r["mode"] == "weights"
                else r["version"] != n - 1
            )
            for r in plan
        )
    ):
        raise ValueError("Training recording and calibrated throw disagree")
    for mode in ("compare", "section"):
        ticks = [r["tick"] for r in plan if r["mode"] == mode]
        if view["focus_tick"] not in ticks or ticks != list(
            range(ticks[0], ticks[-1] + 1)
        ):
            raise ValueError("Missing training time sample")
    for i, (a, b) in enumerate(zip(fit["history"], view["history"], strict=True)):
        if (
            not a["step"] == b["step"] == i
            or a["weak"] != b["weak"]
            or b["entries"] != fit["entries"]
        ):
            raise ValueError("Unmatched training checkpoint")
        np.testing.assert_allclose(
            [a["min_pair"], a["max_demand"]],
            [b["min_pair_n"], b["max_demand"]],
            atol=1e-7,
            rtol=0,
        )
    with np.load(folder / "learning/trace.npz", allow_pickle=False) as z:
        values = np.stack(
            [z[k] for k in ("mesh_mm", "collider_mm", "middle_n", "index_n")], axis=-1
        )
    if (
        values.shape != (n, view["stop"] - view["start"], 4)
        or not np.isfinite(values).all()
        or np.any(values[..., 2:] < 0)
        or np.any((values[..., 2] > 1e-6) & (values[..., 1] > 1e-6))
    ):
        raise ValueError("Invalid middle finger recording")
    view["readings"] = values.tolist()
    return view


def compare(folder, film, policies, *, recovery=None):
    view, frames = film(folder)
    verified(folder / "trace.npz", view["trace_sha256"])
    returning = recovery is not None
    expected = "g1-arm-return-comparison" if returning else "g1-contact-comparison"
    modes = ["court", "compare", "rest"] if returning else ["close", "court"]
    if view["kind"] != expected or view["dt"] != DT or not view["cases"]:
        raise ValueError("Incompatible comparison film")
    plan = view["timeline"]
    if list(dict.fromkeys(row["index"] for row in plan)) != list(
        range(len(view["cases"]))
    ):
        raise ValueError("Missing comparison trial")
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        for i, case in enumerate(view["cases"]):
            results = case["results"]
            rows = [r for r in plan if r["index"] == i]
            if (
                [r["policy"] for r in results] != policies
                or [r.get("recovery_sha256") for r in results] != [None, recovery]
                or case["trial"][0] not in ("train", "development")
                or any(
                    r["delay_ticks"] != case["delay"]
                    or r["shard"] != case["trial"][2]
                    or r["index"] != case["trial"][3]
                    for r in results
                )
                or list(dict.fromkeys(r["mode"] for r in rows)) != modes
            ):
                raise ValueError("Wrong comparison bundle or motor delay")
            times = {
                mode: [
                    t
                    for k, t in frames
                    if plan[k]["index"] == i and plan[k]["mode"] == mode
                ]
                for mode in modes
            }
            if times["court"] != list(range(0, END, 10)):
                raise ValueError("Incomplete real-time comparison")
            if returning:
                return_series(z, case, times)
            else:
                contact_series(z, case, times)
    return view


def return_series(z, case, times):
    key = case["name"]
    states = z[key + "_states"]
    tips = z[key + "_tips"]
    if (
        states.shape != (2, END + 1, 84)
        or not np.isfinite(states).all()
        or tips.shape != (2, STEPS, 2, 3)
        or not np.isfinite(tips).all()
        or times["compare"] != list(range(250, END, 10))
        or set(times["rest"]) != {END}
    ):
        raise ValueError("Incomplete arm return trace")
    np.testing.assert_array_equal(tips[0], tips[1])
    stop = START + case["delay"] + 1
    np.testing.assert_array_equal(states[0, :stop], states[1, :stop])
    speed = np.linalg.norm(states[:, :, 43:46], axis=2)
    rate = np.linalg.norm(states[:, :, 46:49], axis=2)
    for j, row in enumerate(case["results"]):
        m = row["metrics"]
        np.testing.assert_allclose(
            [speed[j, -251:].max(), rate[j, -251:].max()],
            [m["rest_speed_m_s"], m["rest_rate_rad_s"]],
            rtol=1e-10,
            atol=1e-12,
        )
    case["speed_cm_s"] = (speed[:, ::10] * 100).round(6).tolist()


def contact_series(z, case, times):
    key = case["key"]
    start, stop, focus = case["start"], case["stop"], case["focus"]
    field, index = {
        "middle": ("tips", (1, 1)),
        "wrist": ("wrist", (1,)),
        "stance": ("feet", (1,)),
        "basket": ("ring", ()),
    }[key]
    values = z[key + "_" + field][(..., *index)]
    np.testing.assert_array_equal(values, z[key + "_detail"])
    line = values[:, start:stop]
    if (
        not 0 <= start <= focus < stop
        or line.shape != (2, stop - start)
        or not np.isfinite(line).all()
        or sorted(set(times["close"])) != list(range(start, stop))
        or values[0, focus] != line[0].min()
    ):
        raise ValueError("Unmatched comparison instant")
    case["detail"] = line.tolist()


def checkpoints(root, film, base, entry):
    frozen = read(entry / "frozen.json")
    for name, digest in frozen["inputs"].items():
        verified(entry / name, digest)
    verified(root / "frozen.json", frozen["previous"])
    source = read(base / "calibration.json")
    policy = frozen["policy_sha256"]
    recovery = frozen["recovery"]["sha256"]
    fit = read(entry / "history/run.json")
    for name in ("samples.json", "weights.npz", "recovery.npz"):
        verified(entry / "history" / name, fit[name.split(".")[0] + "_sha256"])
        verified(
            entry / ("deploy" if name == "recovery.npz" else "") / name,
            fit[name.split(".")[0] + "_sha256"],
        )
    if (
        frozen["kind"] != "g1-adaptive-arm-return"
        or policy != source["policy_sha256"]
        or fit["split"] != "train"
        or fit["recovery_sha256"] != recovery
        or not source["checkpoint_sha256"]
        == frozen["checkpoint_sha256"]
        == fit["checkpoint_sha256"]
        or fit["files"] != read(base / "training/run.json")["files"]
        or file_sha256(entry / "deploy/policy.onnx") != policy
    ):
        raise ValueError("Wrong adaptive throw or arm return")
    return dict(
        learning=learning(root / "pair", film, source),
        comparison=compare(root / "comparison", film, [source["base_policy"], policy]),
        recovery=compare(
            entry / "comparison", film, [policy, policy], recovery=recovery
        ),
    )
