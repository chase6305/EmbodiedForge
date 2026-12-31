"""Optional CPU schedule for the final guarded overhead adjustment.

Graph extraction requires ONNX at export time. Running a prepared bundle
only requires ONNX Runtime. Keep the original graph as the numerical oracle.
"""

from hashlib import sha256

import numpy as np

from .grip import CENTER
from .steering import GUARDED, Adjustment, SplitAdjustment

SOURCE = GUARDED.stages[-1] + ".onnx"
AIM = "proposal178.onnx"
EFFORT = "protect179.onnx"


def _spec(source, aim, effort):
    return {
        "kind": "g1-split-final-v1",
        "observed_through": GUARDED.ticks[-1],
        "apply_from": GUARDED.steps[-1],
        "source_sha256": sha256(source).hexdigest(),
        "aim_sha256": sha256(aim).hexdigest(),
        "effort_sha256": sha256(effort).hexdigest(),
    }


def _rename(graph, old, new):
    """Standardize the internal tensor name on both sides of the split."""
    for node in graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                if name == old:
                    names[i] = new
    for info in (*graph.input, *graph.output, *graph.value_info):
        if info.name == old:
            info.name = new


def partition(source):
    """Cut the sum of the APG proposal and the arm effort adjustment."""
    import onnx

    model = onnx.load_model_from_string(source)
    producers = {name: node for node in model.graph.node for name in node.output}
    node = producers.get("joint_delta")
    if node is None or node.op_type != "Add" or len(node.input) != 2:
        raise ValueError("Expected a guarded tracking graph with a final addition")
    proposal = node.input[0]
    extractor = onnx.utils.Extractor(model)
    aim = extractor.extract_model(["history"], [proposal, "request"])
    effort = extractor.extract_model(["history", "request", proposal], ["joint_delta"])
    _rename(aim.graph, proposal, "joint_delta")
    _rename(effort.graph, proposal, "proposal")
    for part in (aim, effort):
        onnx.checker.check_model(part, full_check=True)
    return aim.SerializeToString(), effort.SerializeToString()


def publish(directory, graphs):
    if "trim.npz" not in graphs:
        raise ValueError("Split feedback requires the guarded final trim")
    source = graphs[SOURCE]
    aim, effort = partition(source)
    reference = Adjustment(source, GUARDED.stages[-1])
    split = SplitAdjustment(aim, effort)
    rng = np.random.default_rng(235741)
    probes = rng.normal(size=(64, reference.width))
    probes[:, :4] = [2.8, 0.05, *CENTER]
    for history in probes:
        expected = reference(history)
        for actual, original in zip(split(history), expected, strict=True):
            np.testing.assert_array_equal(actual, original)
    (directory / AIM).write_bytes(aim)
    (directory / EFFORT).write_bytes(effort)
    return _spec(source, aim, effort)


def load(directory, graphs, spec):
    if "trim.npz" not in graphs:
        raise ValueError("Split feedback requires the guarded final trim")
    aim = (directory / AIM).read_bytes()
    effort = (directory / EFFORT).read_bytes()
    if spec != _spec(graphs[SOURCE], aim, effort):
        raise ValueError("Incompatible split feedback or parent graph")
    return SplitAdjustment(aim, effort)
