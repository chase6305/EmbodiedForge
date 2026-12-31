"""Build a local contact viewer from the five measured fingertip channels."""

import argparse
import json
from pathlib import Path

import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.runtime.hashing import file_sha256


def read(p):
    return json.loads(p.read_bytes())


def encode(samples, f):
    if (
        samples.ndim != 2
        or samples.shape[1] != 6
        or not len(samples)
        or not np.isfinite(samples).all()
        or np.any(samples[:, 3] <= 1e-6)
        or np.any(samples[:, 0] < 0)
    ):
        raise ValueError("Missing or invalid loaded tips")
    cells = samples[:, :3] * [f / 2, 1, 1]
    index = cells.astype(np.int64)
    if (
        not np.array_equal(index, cells)
        or np.any(index[:, 1:] < 0)
        or np.any(index[:, 1:] >= [2, 5])
        or len(np.unique(index, axis=0)) != len(index)
    ):
        raise ValueError("Duplicate contact or incorrect integration clock")
    # Resolve substeps in half-millisecond units. Store forces, signed mesh
    # and collision gaps to 0.001 N and 0.0001 mm in the HTML only.
    return np.rint(samples * [2, 1, 1, 1000, 10000, 10000]).astype(np.int64).tolist()


def generate(finger, output):
    root = finger / "finer"
    frozen = file_sha256(root / "frozen.json")
    paired = read(root / "paired/run.json")
    if paired["frozen"] != frozen:
        raise ValueError("Study belongs to another fit")
    data = {}
    for f in [1, 2, 4]:
        src = root / "fingertips" / str(f)
        rec = read(src / "run.json")
        shots = read(root / "nominal" / str(f) / "run.json")
        selected = "arm_return" if f == 1 else "finer"
        if (
            rec["frozen"] != frozen
            or rec["factor"] != f
            or shots["policy"] != bundle_identity(finger / selected / "deploy")
            or rec["sha256"] != file_sha256(src / "tips.npz")
            or rec["parts"] != ["middle", "index", "ring", "little", "thumb"]
            or rec["sides"] != ["left", "right"]
        ):
            raise ValueError("Different hand channels, controller or native signals")
        base = rec["summary"]
        traces = {}
        with np.load(src / "tips.npz", allow_pickle=False) as z:
            for r, s in zip(rec["records"], shots["shots"], strict=True):
                spot = s["trial"]["spot"]
                k = spot["name"]
                x = z[k]
                if k != r["spot"] or len(x) != r["loaded"]:
                    raise ValueError("Inconsistent shot")
                traces[k] = dict(
                    distance=spot["distance"],
                    release=s["result"]["release_ms"],
                    points=encode(x, f),
                )
        if sum(len(q["points"]) for q in traces.values()) != base["loaded"]:
            raise ValueError("Different sample count")
        data[f] = dict(summary=base, traces=traces)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if html.count("/*CONTACTS*/") != 1:
        raise ValueError("Invalid page template")
    with output.open("x", encoding="utf8") as stream:
        stream.write(html.replace("/*CONTACTS*/", payload))
    return file_sha256(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    print(generate(**vars(parser.parse_args())))
