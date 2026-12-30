"""Small CPU predictors and their ONNX export, used only during fitting."""

import numpy as np
import torch
from torch import nn

from ..runtime.artifacts import write_json
from .deploy import OPSET, _sha
from .steering import GUARDED, TRACK_STAGES, Adjustment, contract, parent_identity


def _constant(value):
    # Python literals may be rounded to float32 before ONNX casts to double.
    return torch.tensor(value, dtype=torch.float64)


def load_factors(peak, threshold):
    """Rectify local peaks and distinguish brief and sustained wrist demand."""
    wrist = peak[:, 9:14]
    high = (wrist.amax(1) - _constant(0.883)).clamp_min(0)
    sustained = (wrist.mean(1) - _constant(0.81)).clamp_min(0)
    extras = torch.stack(
        (
            high,
            sustained,
            high * ((sustained - _constant(0.02)) * 10).clamp(0, 1),
            wrist[:, :3].mean(1) - _constant(0.830),
            wrist[:, 2:].mean(1) - _constant(0.805),
        ),
        1,
    )
    local = (peak - _constant(threshold)).clamp_min(0).minimum(_constant(0.21))
    return torch.cat((local, extras.clamp_min(0).minimum(_constant(0.18))), 1)


def aim_factors(history, error, *, final=False):
    """Use a bounded correction in the local forward and lateral directions."""
    limits = _constant([0.175, 0.088] if final else [0.105, 0.08])
    a = -error.clamp(-limits, limits)
    d = (history[:, 0] - _constant(2.6)) / _constant(0.6)
    basis = torch.stack(
        (
            torch.ones_like(d),
            d,
            d * d - _constant(1 / 3),
            history[:, 1] / _constant(0.075),
        ),
        1,
    )
    linear = (a[:, :, None] * basis[:, None, :]).flatten(1)
    return torch.cat((linear, a.abs(), a.abs() * d[:, None]), 1)


def noisy_factors(history, error):
    """Account for the preceding shoulder and wrist adjustment under delay.

    The two most recent command averages are known at the decision, even
    when the corresponding encoder response has not arrived. Their products
    with the new request let APG redistribute load between joints.
    """
    linear = aim_factors(history, error, final=True)
    shift = linear[:, [0, 4]]
    normalized = shift / _constant(0.12)
    previous = history[:, -30:-15] + history[:, -15:]
    shoulder = previous[:, 8:9] / _constant(0.032)
    wrist = previous[:, 14:15] / _constant(0.028)
    return torch.cat(
        (
            linear,
            shift * normalized,
            shift[:, :1] * normalized[:, 1:],
            shoulder * shift,
            wrist * shift,
        ),
        1,
    )


class Predictor(nn.Module):
    """Whiten correlated motion samples, then apply a low-rank quadratic fit."""

    def __init__(self, mean, b, coef, p):
        super().__init__()
        for key, array in (("center", mean), ("project", b), ("weights", coef)):
            self.register_buffer(key, torch.as_tensor(array, dtype=torch.float64))
        rows, cols = np.triu_indices(int(p))
        self.register_buffer("rows", torch.as_tensor(rows))
        self.register_buffer("cols", torch.as_tensor(cols))

    def forward(self, history):
        z = ((history - self.center) @ self.project).clamp(-6, 6)
        products = z.index_select(1, self.rows) * z.index_select(1, self.cols)
        return torch.cat((torch.ones_like(z[:, :1]), z, products), 1) @ self.weights


class AdaptivePredictor(nn.Module):
    """The last input is the measured encoder jitter decision, shared by both arms."""

    def __init__(self, regular, noisy):
        super().__init__()
        self.regular = regular
        self.noisy = noisy

    def forward(self, history):
        values = history[:, :-1]
        return torch.where(
            history[:, -1:] > 0.5, self.noisy(values), self.regular(values)
        )


class Correction(nn.Module):
    def __init__(
        self,
        regressor,
        directions,
        *,
        threshold=None,
        noisy_aim=False,
        noisy_directions=None,
    ):
        super().__init__()
        self.regressor = regressor
        self.register_buffer(
            "directions", torch.as_tensor(directions, dtype=torch.float64)
        )
        self.threshold = threshold
        self.final = isinstance(regressor, AdaptivePredictor)
        self.noisy_aim = noisy_aim
        self.register_buffer(
            "noisy_directions",
            None
            if noisy_directions is None
            else torch.as_tensor(noisy_directions, dtype=torch.float64),
        )

    def forward(self, history):
        value = self.regressor(history)
        if self.threshold is not None:
            factors = load_factors(value, self.threshold)
        else:
            factors = aim_factors(history, value, final=self.final or self.noisy_aim)
        actions = factors @ self.directions.flatten(1)
        if self.noisy_directions is not None:
            extra = noisy_factors(history[:, :-1], value)
            actions = torch.where(
                history[:, -1:] > 0.5, extra @ self.noisy_directions.flatten(1), actions
            )
        commands = actions.reshape(-1, self.directions.shape[1], 29)
        return (commands, factors) if self.threshold is not None else (commands,)


@torch.no_grad()
def _convert(module, observations, *, stage=None):
    import onnx

    if stage is None:
        stage = "load" if module.threshold is not None else "aim"
        if module.final:
            stage = "final"
        if module.noisy_aim:
            stage = "noisy_aim"
    probes = torch.as_tensor(observations, dtype=torch.float64)
    outputs = ["joint_delta"]
    if stage == "load":
        outputs.append("load_factors")
    if stage in TRACK_STAGES or stage == GUARDED.stages[-1]:
        outputs.append("request")
    program = torch.onnx.export(
        module.eval(),
        (probes[:1].contiguous(),),
        opset_version=OPSET,
        input_names=["history"],
        output_names=outputs,
        dynamo=True,
        verbose=False,
        external_data=False,
        optimize=False,
    )
    model = program.model_proto
    model.graph.ClearField("metadata_props")
    for node in model.graph.node:
        node.ClearField("metadata_props")
    onnx.checker.check_model(model, full_check=True)
    graph = model.SerializeToString()
    execute = Adjustment(graph, stage)
    reference = module(probes)
    worst = np.zeros(len(outputs))
    for index, history in enumerate(observations):
        values = execute(history)
        diff = [
            np.max(np.abs(x[index].numpy() - y))
            for x, y in zip(reference, values, strict=True)
        ]
        worst = np.maximum(worst, diff)
    if not np.isfinite(worst).all() or worst.max() > 1e-8:
        raise ArithmeticError(f"Steering ONNX parity check failed: {worst}")
    return graph, {
        "observations": len(observations),
        "max_abs_error": dict(zip(outputs, worst.tolist(), strict=True)),
    }


def publish_tracking(directory, parent, manifest, grip, networks, probes):
    """Keep the normal branch and replace the noisy branch as a unit."""
    import io

    spec = dict(manifest["steering"])
    if spec.get("contract") != contract(final=True):
        raise ValueError("Expected the frozen adaptive overhead controller")
    for stage in ("load", "aim", "final"):
        path = parent / (stage + ".onnx")
        payload = path.read_bytes()
        if _sha(payload) != spec[stage + "_sha256"]:
            raise ValueError("Steering graph changed during fitting")
        (directory / path.name).write_bytes(payload)
    for key in ("noisy_aim_sha256", "noisy_aim_parity"):
        spec.pop(key, None)
    spec["contract"] = contract(final=True, tracking=True)
    stream = io.BytesIO()
    np.savez(stream, mean=grip.mean, factor=grip.factor)
    payload = stream.getvalue()
    spec["grip_sha256"] = _sha(payload)
    (directory / "grip.npz").write_bytes(payload)
    for name, network, values in zip(TRACK_STAGES, networks, probes, strict=True):
        graph, stats = _convert(network, values, stage=name)
        spec[name + "_sha256"] = _sha(graph)
        spec[name + "_parity"] = stats
        (directory / (name + ".onnx")).write_bytes(graph)
    write_json(directory / "steering.json", spec)
    return spec


def publish_guarded(directory, parent, manifest, effort, final, probes):
    """Freeze the first three tracking graphs and the calibrated follow-through."""
    spec = dict(manifest["steering"])
    if spec.get("contract") != contract(final=True, tracking=True):
        raise ValueError("Expected a tracking deployment without an effort guard")
    for name in ("load", "aim", "final", "grip", *TRACK_STAGES[:-1]):
        path = parent / (name + (".npz" if name == "grip" else ".onnx"))
        payload = path.read_bytes()
        if _sha(payload) != spec[name + "_sha256"]:
            raise ValueError("Tracking calibration changed during fitting")
        (directory / path.name).write_bytes(payload)
    for suffix in ("_sha256", "_parity"):
        spec.pop(TRACK_STAGES[-1] + suffix, None)
    spec["contract"] = contract(final=True, tracking=True, guarded=True)
    spec["recovery_sha256"] = manifest["recovery"]["sha256"]
    for name, module, rows in zip(
        ("effort166", GUARDED.stages[-1]), (effort, final), probes, strict=True
    ):
        payload, stats = _convert(module, rows, stage=name)
        spec[name + "_sha256"] = _sha(payload)
        spec[name + "_parity"] = stats
        (directory / (name + ".onnx")).write_bytes(payload)
    write_json(directory / "steering.json", spec)


def publish(directory, parent, load, aim, load_probes, aim_probes):
    spec = {"contract": contract(), "parent": parent_identity(parent)}
    for name, network, probes in (
        ("load", load, load_probes),
        ("aim", aim, aim_probes),
    ):
        graph, stats = _convert(network, probes)
        spec[name + "_sha256"] = _sha(graph)
        spec[name + "_parity"] = stats
        (directory / (name + ".onnx")).write_bytes(graph)
    write_json(directory / "steering.json", spec)
    return spec


def publish_final(directory, parent, noisy_aim, final, aim_probes, probes):
    """Carry forward the exact verified load and aim graphs used during fitting."""
    import json

    manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    spec = dict(manifest["steering"])
    for stage in ("load", "aim"):
        path = parent / (stage + ".onnx")
        payload = path.read_bytes()
        if _sha(payload) != spec[stage + "_sha256"]:
            raise ValueError("Steering graph changed during fitting")
        (directory / path.name).write_bytes(payload)
    spec.update(contract=contract(final=True))
    for name, module, data in (
        ("noisy_aim", noisy_aim, aim_probes),
        ("final", final, probes),
    ):
        graph, stats = _convert(module, data)
        spec[name + "_sha256"] = _sha(graph)
        spec[name + "_parity"] = stats
        (directory / (name + ".onnx")).write_bytes(graph)
    write_json(directory / "steering.json", spec)
    return spec
