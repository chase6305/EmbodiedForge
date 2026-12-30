"""Export a deterministic core actor and evaluate it without the training stack."""

import argparse
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .core import Config
from .envs.specs import validate_environment_spec, validate_policy_environment
from .runtime.artifacts import write_json
from .runtime.records import managed_run, run_identity

OPSET = 18
KIND = "core-actor-onnx"


def _contract(info):
    keys = ("kind", "algorithm", "env", "env_spec", "model_spec", "checkpoint_sha256")
    return json.dumps({k: info.get(k) for k in keys}, sort_keys=True, allow_nan=False)


class ActorBundle:
    """A one-step CPU policy with a dynamic batch of active environments."""

    def __init__(self, directory):
        root = Path(directory)
        info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        graph = (root / "actor.onnx").read_bytes()
        self.policy = _Actor(info, graph)
        self.env_config = Config(**info["env"])
        self.env_spec = info["env_spec"]
        self.sha256 = info["actor_sha256"]
        self.manifest = info
        self.validate_environment(self.env_spec)

    def validate_environment(self, spec):
        validate_policy_environment(self.env_spec, self.policy.model_spec, spec)


class _Actor:
    def __init__(self, info, graph):
        import onnxruntime as ort

        if (
            not isinstance(info, dict)
            or info.get("kind") != KIND
            or info.get("onnx_opset") != OPSET
            or info.get("actor_sha256") != hashlib.sha256(graph).hexdigest()
        ):
            raise ValueError("Incompatible core ONNX bundle or actor checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            graph, sess_options=options, providers=["CPUExecutionProvider"]
        )
        if session.get_modelmeta().custom_metadata_map.get(
            "embodiedforge"
        ) != _contract(info):
            raise ValueError("Core actor and inference contract disagree")
        self.model_spec = info["model_spec"]
        validate_environment_spec(info["env_spec"])
        self._session = session
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].name != "proprio"
            or outputs[0].name != "action"
            or inputs[0].type != "tensor(float)"
            or outputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 2
            or isinstance(inputs[0].shape[0], int)
            or inputs[0].shape[1:] != [self.model_spec["proprio_dim"]]
            or outputs[0].shape
            != [inputs[0].shape[0], 1, self.model_spec["action_dim"]]
        ):
            raise ValueError("Invalid core ONNX actor inputs or outputs")

    def act(self, observation):
        x = np.asarray(observation["proprio"], dtype=np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != self.model_spec["proprio_dim"]
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite matrix of proprioceptive observations")
        if not len(x):
            return np.empty((0, 1, self.model_spec["action_dim"]), dtype=np.float32)
        result = self._session.run(["action"], {"proprio": x})[0]
        if (
            result.shape != (len(x), 1, self.model_spec["action_dim"])
            or not np.isfinite(result).all()
            or (result < self.model_spec["action_low"]).any()
            or (result > self.model_spec["action_high"]).any()
        ):
            raise ArithmeticError("Invalid core ONNX actor action")
        return result


def _export_actor(bundle, info):
    import onnx
    import torch

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = bundle.policy.actor

        def forward(self, proprio):
            # Some vectorized tanh kernels can overshoot one by one float32
            # ULP. Keep the physical bounds in the portable graph itself.
            action = bundle.policy.to_action(self.actor(proprio))
            spec = bundle.policy.model_spec
            return action.clamp(spec["action_low"], spec["action_high"])[:, None, :]

    width = info["model_spec"]["proprio_dim"]
    program = torch.onnx.export(
        Actor().eval(),
        (torch.zeros(3, width, dtype=torch.float32),),
        input_names=["proprio"],
        output_names=["action"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        optimize=False,
        verbose=False,
    )
    graph = program.model_proto
    graph.graph.ClearField("metadata_props")
    for node in graph.graph.node:
        node.ClearField("metadata_props")
    onnx.helper.set_model_props(graph, {"embodiedforge": _contract(info)})
    onnx.checker.check_model(graph, full_check=True)
    return graph.SerializeToString()


def export(checkpoint, output):
    """Check dynamic batch shapes and numerical parity before publishing."""
    import torch

    from ._core_run import read_resume
    from .training import _policy_checkpoint

    torch.set_num_threads(1)
    path = Path(checkpoint)
    if path.is_dir():
        kind = json.loads((path / "run.json").read_text(encoding="utf-8")).get("kind")
        if kind not in ("core-apg", "core-shac", "core-ppo"):
            raise ValueError("Expected a core policy run")
        saved = read_resume(path, kind=kind)
    else:
        saved = read_resume(path)
    data = torch.load(
        io.BytesIO(saved["payload"]), map_location="cpu", weights_only=True
    )
    bundle = _policy_checkpoint(data, saved["sha256"])
    validate_environment_spec(bundle.env_spec)
    algorithm = data.get("apg", {}).get("algorithm", "ppo")
    if algorithm not in ("apg", "shac", "ppo") or (
        path.is_dir() and kind != f"core-{algorithm}"
    ):
        raise ValueError("Incompatible core policy algorithm")
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    info = {
        "kind": KIND,
        "algorithm": algorithm,
        "onnx_opset": OPSET,
        "checkpoint_sha256": bundle.sha256,
        "env": bundle.env_config.to_dict(),
        "env_spec": bundle.env_spec,
        "model_spec": bundle.policy.model_spec,
        "versions": {p: version(p) for p in ("torch", "onnx", "onnxruntime")},
    }
    identity = run_identity("core", "export", bundle.env_config.task)
    with managed_run(
        dest, identity, metadata={"kind": KIND, "algorithm": algorithm}
    ) as run:
        graph = _export_actor(bundle, info)
        info["actor_sha256"] = hashlib.sha256(graph).hexdigest()
        actor = _Actor(info, graph)
        rng = np.random.default_rng(87)
        sizes = [1, 3, 32, 127]
        error = 0.0
        for n in sizes:
            x = rng.normal(size=(n, info["model_spec"]["proprio_dim"])).astype(
                np.float32
            )
            obs = {"proprio": x}
            diff = abs(actor.act(obs) - bundle.policy.act(obs))
            if not np.isfinite(diff).all() or diff.max() > 2e-5:
                raise ArithmeticError("ONNX actions differ from the training policy")
            error = max(error, float(diff.max()))
        info.update(parity_batches=sizes, max_action_error=error)
        (dest / "actor.onnx").write_bytes(graph)
        write_json(dest / "manifest.json", info)
        run.update(
            checkpoint_sha256=bundle.sha256,
            manifest="manifest.json",
            actor_sha256=info["actor_sha256"],
            max_action_error=error,
        )
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(prog="embodiedforge export", description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="core run or checkpoint.pt"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new ONNX bundle directory"
    )
    args = parser.parse_args(argv)
    print(json.dumps(export(args.checkpoint, args.output), indent=2, allow_nan=False))
