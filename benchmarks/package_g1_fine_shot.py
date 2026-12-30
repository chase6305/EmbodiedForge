"""Pack an offline simulation of the fine-clock G1 throw for Linux CPython 3.12.

Include the deployed controller and the imported simulation sources only.
Training checkpoints, optimizer inputs and visual assets stay in the study.
"""

import argparse
import json
import tempfile
from pathlib import Path

from audit_g1_fine_arena import fingerprints
from g1_lift_storage import bundle_identity
from package_g1_entry import REPO, runtime_archive

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TOOLS = (
    "audit_g1_fine_arena",
    "audit_g1_ball_balance",
    "audit_g1_substeps",
    "evaluate_g1_ball_transfer",
    "evaluate_g1_drive_transfer",
    "g1_fine_momentum",
    "g1_fine_slip",
    "g1_finger_loads",
    "g1_lift_storage",
)
# Keep the package independent of a checkout, training SDK or external G1 XML.
MODULES = {
    "runtime": "__init__ artifacts hashing process records",
    "basketball": (
        "__init__ arm_return arm_sensors bearing camera control court deploy encoders "
        "evaluation finger_loads grip grip_history hand_geometry hands jitter motion "
        "observer pickup plan_guard range_guard recording recovery relaxed_lift replay residual "
        "scene sensing spin split_feedback steering trim wrist"
    ),
}
MOTIONS = ("adaptive", "cradle_lift", "cupped", "overhead", "relaxed_lift", "throw")


def sources():
    items = {
        "README.md": REPO / "docs/experiments/g1-shot-offline.md",
        "g1_paced.py": REPO / "examples/g1_paced.py",
        "embodiedforge/__init__.py": REPO / "src/embodiedforge/__init__.py",
    }
    for name in TOOLS:
        items[f"{name}.py"] = REPO / "benchmarks" / f"{name}.py"
    for submodule, names in MODULES.items():
        for name in names.split():
            path = f"embodiedforge/{submodule}/{name}.py"
            items[path] = REPO / "src" / path
    for name in MOTIONS:
        path = f"embodiedforge/basketball/{name}.json"
        items[path] = REPO / "src" / path
    return items


def deployment(model, arena):
    spec = model / "frozen.json"
    frozen = json.loads(spec.read_bytes())
    deploy = model / "deploy"
    identity = bundle_identity(deploy)
    report = json.loads((arena / "run.json").read_bytes())
    if (
        frozen["kind"] != "g1-fine-finish"
        or frozen["simulation_only"] is not True
        or frozen["deploy"] != identity
        or frozen["control_period_us"] != 2000
        or frozen["integration_us"] != [1000, 500]
        or report["frozen"] != file_sha256(spec)
        or report["source"] != identity
        or set(report["records"]) != {f"q{q}_s{f}" for q in (0, 3) for f in (1, 2, 4)}
    ):
        raise ValueError("Expected the six recorded clocks of the frozen throw")
    actor = Deployment(deploy)
    if (
        actor.form != "adaptive"
        or actor.manifest["checkpoint_sha256"] != frozen["checkpoint_sha256"]
    ):
        raise ValueError("Expected the recorded four-graph deployment")
    paths = {"frozen.json": spec, **{f"deploy/{k}": deploy / k for k in identity}}
    return paths, fingerprints(report)


def pack(model, arena, runtime, output):
    files, expected = deployment(model, arena)
    files.update(sources())
    pins = (runtime / "pin-runtime.txt").read_text().splitlines()
    wheels = sorted((runtime / "wheelhouse").glob("*.whl"))
    pairs = {tuple(line.lower().replace("-", "_").split("==")) for line in pins}
    if (
        not {"mujoco", "numpy", "onnxruntime"} <= {p[0] for p in pairs}
        or {tuple(p.name.lower().split("-")[:2]) for p in wheels} != pairs
    ):
        raise ValueError("Mismatched or missing runtime wheels")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "reference.json"
        write_json(path, expected)
        files[path.name] = path
        runtime_archive(files, runtime, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "arena", "runtime", "output"):
        cli.add_argument(arg, type=Path)
    pack(**vars(cli.parse_args()))
