"""Ordered and verified checkpoints for a basketball training replay."""

import json
from dataclasses import dataclass
from pathlib import Path

from ..runtime.hashing import file_sha256


@dataclass(frozen=True)
class Snapshot:
    file: Path
    digest: str
    stage: str
    updates: int


def checkpoints(directory):
    """Match a completed run's initial and updated weights to the metrics log."""
    root = Path(directory)
    run = json.loads((root / "run.json").read_bytes())
    entries = run.get("snapshots")
    if (
        run.get("kind") != "basketball-apg"
        or run.get("status") != "complete"
        or not isinstance(entries, list)
        or len(entries) < 2
    ):
        raise ValueError("Expected a completed basketball run trained with --snapshots")
    log = root / "metrics.jsonl"
    if file_sha256(log) != run.get("metrics_sha256"):
        raise ValueError("Training log digest mismatch")
    events = [("initial", 0)]
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            events.append((record["stage"], record["updates"]))
    if len(events) != len(entries):
        raise ValueError("Expected one snapshot per logged update and an initial state")
    result = []
    for index, (entry, event) in enumerate(zip(entries, events, strict=True)):
        name = f"snapshots/{index:04d}.json"
        if (
            entry.get("file") != name
            or (entry.get("stage"), entry.get("updates")) != event
        ):
            raise ValueError(f"Snapshot order mismatch at {index}")
        digest = file_sha256(root / name)
        if digest != entry.get("sha256"):
            raise ValueError(f"Snapshot digest mismatch at {index}")
        result.append(Snapshot(root / name, digest, *event))
    if result[-1].digest != run.get("checkpoint_sha256") or result[
        -1
    ].digest != file_sha256(root / "checkpoint.json"):
        raise ValueError("Final snapshot differs from the deployed training checkpoint")
    return result
