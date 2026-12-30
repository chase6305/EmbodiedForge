"""Select a simulated G1 controller for an explicit solver clock, then shoot.

The integration choice is an operator setting. It is never inferred from
ball motion, actual crossing error or a future encoder window.
"""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as audit
from compare_g1_substeps import outcome_changes, read
from g1_lift_storage import bundle_identity as identity

from embodiedforge.basketball import COURTS
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FINE_POLICIES = {
    "finer": "g1-fine-contact",
    "balance": "g1-fine-balance",
    "clearance": "g1-fine-grip",
    "margin": "g1-fine-margin",
    "traction": "g1-fine-traction",
    "delay": "g1-fine-delay",
    "finish": "g1-fine-finish",
}


def select(finger, factor, *, variant="finer"):
    if type(factor) is not int or factor not in audit.FACTORS:
        raise ValueError("Choose 1, 2 or 4 native steps per control tick")
    if variant not in FINE_POLICIES:
        raise ValueError("Unknown fine integration policy")
    if variant != "finer" and factor == 1:
        raise ValueError("This controller requires 2 or 4 native steps")
    manifest = json.loads((finger / variant / "frozen.json").read_bytes())
    if (
        manifest.get("kind") != FINE_POLICIES[variant]
        or manifest.get("simulation_only") is not True
        or manifest.get("control_period_us") != 2000
        or manifest.get("integration_us") != [1000, 500]
    ):
        raise ValueError("Invalid simulator or motor period")
    path, key = ("arm_return", "teacher") if factor == 1 else (variant, "deploy")
    bundle = finger / path / "deploy"
    if identity(bundle) != manifest[key]:
        raise ValueError(f"Changed deployment for {factor} integration steps")
    return bundle


def shoot(finger, substeps, output, *, variant="finer", court="original"):
    bundle = select(finger, substeps, variant=variant)
    actor = Deployment(bundle)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for trial in audit.sample(0, None, False):
        result = audit.shoot(actor, trial, substeps, check=substeps == 1, court=court)
        rows.append(dict(trial=trial, result=result))
    summary = audit.summarize([r["result"] for r in rows])
    write_json(
        output / "run.json",
        dict(
            kind="g1-selected-integration",
            policy=identity(bundle),
            factor=substeps,
            **({"court": court} if court != "original" else {}),
            control_dt_s=audit.DT,
            integration_dt_s=audit.DT / substeps,
            shots=rows,
            summary=summary,
        ),
    )
    return summary


def compare(finger, results, output):
    """Use the verified primary trajectory at 2 ms, switch only at finer rates."""
    frozen = finger / "finer/frozen.json"
    config = json.loads(frozen.read_bytes())
    old = Deployment(select(finger, 1))
    new = Deployment(select(finger, 2))
    if old.manifest["court_sha256"] != new.manifest["court_sha256"]:
        raise ValueError("Different courts")
    reports = {}
    for series, cohorts in config["tests"].items():
        datasets = {}
        for label, (count, seed) in cohorts.items():
            if label not in ("random", "boundary") or series not in (
                "comparison",
                "fresh",
            ):
                raise ValueError("Unexpected evaluation set")
            folder = results / series / label
            left, a = read(folder / "primary", old, label)
            right, b = read(folder / "fine", new, label)
            if (
                a["seed"] != seed
                or b["seed"] != seed
                or len(left) != count
                or len(right) != count
            ):
                raise ValueError("Incorrect seed or count")
            datasets[label] = dict(
                primary=a, experiment=b, changes=outcome_changes(left, right, (2, 4))
            )
        reports[series] = datasets
    result = dict(
        kind="g1-two-controller-study", frozen=file_sha256(frozen), sets=reports
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--substeps", type=int, choices=audit.FACTORS)
    group.add_argument(
        "--compare",
        type=Path,
        help="Directory containing the two paired perturbation series",
    )
    parser.add_argument(
        "--variant",
        choices=tuple(FINE_POLICIES),
        default="finer",
        help="frozen fine-clock deployment to run with --substeps",
    )
    parser.add_argument("--court", choices=COURTS, default="original")
    args = parser.parse_args()
    if args.compare and args.court != "original":
        parser.error("The paired comparison uses the original court")
    if args.compare and args.variant != "finer":
        parser.error("Only the original finer study supports --compare")
    if args.compare:
        summary = compare(args.finger, args.compare, args.output)
        print(summary["frozen"])
    else:
        print(
            shoot(
                args.finger,
                args.substeps,
                args.output,
                variant=args.variant,
                court=args.court,
            )
        )
