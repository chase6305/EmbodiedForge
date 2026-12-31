"""Train or rebuild a G1 policy for one or half a millisecond per physics step.

Input is the finger_contact directory. Unless --rebuild is used, regenerate
the training selections from the parent deployment and its launch samples.
The stance and arm updates preserve the original motor period of 2 ms.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import fit_g1_fine_contact as fit
import g1_fine_balance as legs
import g1_fine_reserve as arm
import g1_foot_load as ft
import g1_substep_release as rs
import numpy as np
import torch
from evaluate_g1_fine_contact import select
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def actor_from(folder, policy):
    return fit.load_actor(policy, folder / "train/checkpoint.json")


def run(finger, output, workers, *, rebuild=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    fine = finger / "finer"
    teacher = Deployment(select(finger, 2))
    net = actor_from(fine, teacher)
    xml = fine / "deploy/court.xml"
    output.mkdir(parents=True, exist_ok=False)
    if rebuild:
        source = finger / "balance"
        manifest = fit.read(source / "frozen.json")
        if manifest["parent"] != file_sha256(fine / "frozen.json") or manifest[
            "history"
        ] != fit.hashes(source / "history"):
            raise ValueError("Changed base policy or balance fit")
        history = source / "history"
        weights = np.asarray(
            fit.read(history / "stance/history.json")["history"][-1]["weights"]
        )
        legs.install_stance(net, weights)
        wave = np.load(history / "second/pulses.npy", allow_pickle=False)[-1]
        arm.install_arm(net, wave)
        fit.publish(output, teacher, net, xml, manifest["deploy"])
        return
    rows = legs.launch_data(fine)

    def create(tag):
        path = output / tag
        path.mkdir(parents=True)
        print(tag, flush=True)
        return path

    data, peaks = legs.scan(rows, teacher, xml, create("scores/parent"), workers)
    weights = legs.stance(
        create("history/stance"), xml, teacher, net, rows, data, workers
    )
    delta = legs.install_stance(net, weights)
    expected = np.zeros((rs.WINDOW, 29))
    expected[ft.WINDOW :] = delta[: ft.CUP_END - ft.START]

    with TemporaryDirectory(dir=output) as scratch:
        mid = Path(scratch)
        stance, _ = fit.export_actor(mid, teacher, net, xml)
        post, _ = legs.scan(
            rows,
            stance,
            xml,
            create("scores/stance"),
            workers,
            base=teacher,
            expected=expected,
        )
        # Pre-correction pressure and the last physical touch must be identical.
        np.testing.assert_array_equal(post[:, :, [6, 7, 12]], data[:, :, [6, 7, 12]])
        first = arm.train(
            create("history/first"), xml, stance, net, rows, peaks, workers
        )
        arm.install_arm(net, first)
        trial, _ = fit.export_actor(mid / "trial", teacher, net, xml)
        _, additional = legs.scan(
            rows,
            trial,
            xml,
            create("scores/first"),
            workers,
            base=teacher,
            expected=expected + first,
        )
        net = actor_from(mid, stance)
        second = arm.train(
            create("history/second"),
            xml,
            stance,
            net,
            rows,
            peaks,
            workers,
            additional=additional,
            warm=first,
        )
        arm.install_arm(net, second)
        final, margin = fit.export_actor(output, teacher, net, xml)
    keys = bundle_identity(output / "deploy")
    for k, v in bundle_identity(fine / "deploy").items():
        if (k == "court.xml" or k.endswith("_delta.onnx")) and keys[k] != v:
            raise ArithmeticError("A pickup graph or the court changed")
    legs.scan(
        rows,
        final,
        xml,
        create("scores/final"),
        workers,
        base=teacher,
        expected=expected + second,
    )
    write_json(
        output / "training.json",
        dict(
            kind="g1-fine-balance",
            simulation_only=True,
            parent=file_sha256(fine / "frozen.json"),
            control_period_us=2000,
            integration_us=[1000, 500],
            history=fit.hashes(output / "history"),
            deploy=keys,
            command_margin=margin,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.finger, args.output, args.workers, rebuild=args.rebuild)
