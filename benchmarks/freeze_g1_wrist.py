"""Record the exact G1 wrist controller before drawing a held-out profile."""

import argparse
from pathlib import Path

import audit_g1_wrist_feedback as audit
import torch

from embodiedforge.runtime.artifacts import write_json


def freeze(initial, root):
    path = root / "frozen.json"
    if path.exists():
        raise FileExistsError(path)
    actors = audit.verify(initial, root)
    snapshot = audit.snapshot(initial, root, actors)
    write_json(path, snapshot)
    audit.check_snapshot(initial, root, actors)
    return snapshot


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(freeze(args.initial, args.root)["entry"]["policy_sha256"])
