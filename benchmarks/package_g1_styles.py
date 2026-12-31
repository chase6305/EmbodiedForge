"""Combine the pinned D21 runtime and style evidence using only the standard library."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/experiments/assets"
BASE = "EmbodiedForge-G1-Shot-linux-x86_64-py312"
NAME = "EmbodiedForge-G1-Styles-linux-x86_64-py312"
D21_SHA = "0c3d623e2fd5165d3b1c0a5c506c6716158aa4bf2ba7a432f344195965c0fa77"
EVIDENCE_SHA = "6cfe48623158b5dd7870568381660bb152142d4850850428a568e1996cd14d28"


def sha(file):
    digest = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


WRIST_MODELS = {
    "queue": "81177b21d4489c23636dec1cf827c07e2b302611e60ed89cd32ffe2e644e8d90",
    "wrist": "5107e38f70ada6e8ae33a615782fec310a9bc1d7772007ebac614478c732cd5f",
}


REPAIR_SHA = "9ecbe347260215acc0d8400874f74592bfb2568910d783a30dbf3e04e07d146b"
FLEX_SHA = "8b40e5d605616c54428b1877feb384c480501ce6ece0be3679f99e43ee189aa7"
FLEX_REPAIR_SHA = "217c00afded1bdca85b6483f0291b26cb01e417fb34da6cd02c98a13b592863c"
CUP_SHA = "f542ec8d679f76475213188cffef4be94b5681c8c96479ec249235a2cda4fb14"


def build(output, *, wrist=False, cup=False, flex=False, seat=False):
    models = WRIST_MODELS.copy()
    if seat:
        flex = True
        models["seat-9"] = (
            "9f99d9db06167c23babe95916d888009cda04732b484b8360c4b9a30d8a127c9"
        )
        models["seat-90"] = (
            "20e2376ffee7df7cb4d3136511dd4623dddfdfc6ed6c410b367c3578b32b7ac4"
        )
    if flex:
        cup = True
        models["flex"] = FLEX_SHA
        models["flex-repair"] = FLEX_REPAIR_SHA
    if cup:
        wrist = True
        models.update(cup=CUP_SHA, repair=REPAIR_SHA)
    base = ASSETS / "g1-shot-20261230/shot/offline" / f"{BASE}.zip"
    evidence = ASSETS / "g1-styles-20261230/evidence.zip"
    if sha(base) != D21_SHA or sha(evidence) != EVIDENCE_SHA:
        raise ValueError("Expected the recorded D21 runtime and style evidence")
    additions = {
        "README.md": ROOT / "docs/experiments/g1-styles-offline.md",
        "embodiedforge/basketball/shot_styles.py": ROOT
        / "src/embodiedforge/basketball/shot_styles.py",
        "embodiedforge/basketball/court.py": ROOT
        / "src/embodiedforge/basketball/court.py",
        "g1_paced.py": ROOT / "examples/g1_paced.py",
    }
    for script in (
        "audit_g1_bank",
        "audit_g1_shot_styles",
        "audit_g1_substeps",
        "audit_g1_stance",
    ):
        additions[f"{script}.py"] = ROOT / f"benchmarks/{script}.py"
    if wrist:
        for script in (
            "audit_g1_digits",
            "audit_g1_palm_pad",
            "fit_g1_digits",
            "g1_wrist_feedback",
            "pace_g1_wrist",
            "fit_g1_wrist_feedback",
        ):
            additions[f"{script}.py"] = ROOT / f"benchmarks/{script}.py"
    if cup:
        for script in (
            "g1_cup_feedback",
            "fit_g1_cup",
            "pace_g1_cup",
            "audit_g1_cup_packets",
        ):
            additions[f"{script}.py"] = ROOT / f"benchmarks/{script}.py"
    if flex:
        for script in ("g1_flex_pad", "fit_g1_flex", "calibrate_g1_repeat"):
            additions[f"{script}.py"] = ROOT / f"benchmarks/{script}.py"
    if seat:
        additions["fit_g1_seat.py"] = ROOT / "benchmarks/fit_g1_seat.py"
    checksums = {}
    with tempfile.TemporaryDirectory(dir=output) as folder:
        temp = Path(folder) / f"{NAME}.zip"
        with ZipFile(temp, "x") as z:

            def add(name, data):
                if name in checksums:
                    raise ValueError(f"Duplicate file {name}")
                checksums[name] = hashlib.sha256(data).hexdigest()
                z.writestr(
                    ZipInfo(f"{NAME}/{name}"),
                    data,
                    compress_type=ZIP_DEFLATED,
                    compresslevel=5,
                )

            with ZipFile(base) as runtime:
                for full in sorted(runtime.namelist()):
                    path = full.removeprefix(BASE + "/")
                    if (
                        path == "SHA256SUMS"
                        or path in additions
                        and path != "README.md"
                    ):
                        continue
                    add("D21.md" if path == "README.md" else path, runtime.read(full))
            with ZipFile(evidence) as records:
                for style in ("high", "direct", "spin"):
                    for suffix in ("", "-guard"):
                        path = f"models/{style}{suffix}.npz"
                        add(path, records.read(f"evidence/{path}"))
            if wrist:
                for name, expected in models.items():
                    folder = {
                        "repair": "cup",
                        "flex-repair": "flex",
                        "seat-9": "seat",
                        "seat-90": "seat",
                    }.get(name, name)
                    with ZipFile(ASSETS / f"g1-styles-20261230/{folder}.zip") as source:
                        data = source.read(f"{folder}/{name}.npz")
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f"Unexpected {name} model")
                    add(f"models/{name}.npz", data)
            for path, src in sorted(additions.items()):
                add(path, src.read_bytes())
            text = "".join(
                f"{value}  {key}\n" for key, value in sorted(checksums.items())
            )
            z.writestr(ZipInfo(f"{NAME}/SHA256SUMS"), text.encode())
        dest = output / temp.name
        os.link(temp, dest)
    print(sha(dest), dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Existing destination directory")
    cli.add_argument(
        "--wrist",
        action="store_true",
        help="Include experimental wrist and finger inference",
    )
    cli.add_argument(
        "--cup",
        action="store_true",
        help="Include wrist inference and the experimental palm controller",
    )
    cli.add_argument(
        "--flex",
        action="store_true",
        help="Include the passive palm slide and its fitted tactile predictor",
    )
    cli.add_argument(
        "--seat",
        action="store_true",
        help="Include both tilted palm mounts and their fitted feedback models",
    )
    build(**vars(cli.parse_args()))
