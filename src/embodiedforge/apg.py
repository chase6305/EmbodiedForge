"""Core differentiable training, checkpoint publication and resume."""

import io
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ._core_run import publish_checkpoint, read_resume, training_packages, write_json
from .backends import physics_gradient
from .core import Config
from .differentiable import DifferentiableEnv
from .learning.apg import APGConfig, make_optimizer, update
from .learning.checkpoints import validate_adam_checkpoint
from .runtime.implementation import record_training_runtime
from .runtime.records import run_identity, run_lifecycle
from .training import ActorCritic, PolicyCheckpoint, _policy_checkpoint


@dataclass
class APGCheckpoint:
    bundle: PolicyCheckpoint
    config: APGConfig
    updates: int
    optimizer: dict
    source: str


def load_apg_checkpoint(path: str | Path, algorithm: str = "apg") -> APGCheckpoint:
    source = read_resume(path, kind=f"core-{algorithm}")
    data = torch.load(
        io.BytesIO(source["payload"]), map_location="cpu", weights_only=True
    )
    bundle = _policy_checkpoint(data, source["sha256"])
    if data["schema_version"] != 2 or not isinstance(data.get("apg"), dict):
        raise ValueError("Expected an APG or SHAC checkpoint")
    config = APGConfig(**data["apg"])
    if config.algorithm != algorithm or "schema_version" not in bundle.env_spec:
        raise ValueError("Incompatible algorithm or environment specification")
    count = data.get("updates")
    if (
        type(count) is not int
        or count <= 0
        or source["saved_updates"] not in (None, count)
    ):
        raise ValueError("Invalid checkpoint update count")
    validate_adam_checkpoint(
        make_optimizer(bundle.policy, config), data.get("optimizer")
    )
    return APGCheckpoint(bundle, config, count, data["optimizer"], source["source"])


def train_apg(
    env_config: Config,
    config: APGConfig,
    output: str | Path,
    *,
    resume: APGCheckpoint | str | Path | None = None,
    checkpoint_interval: int = 10,
) -> ActorCritic:
    if type(checkpoint_interval) is not int or checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be a positive integer")
    if resume is not None and not isinstance(resume, APGCheckpoint):
        resume = load_apg_checkpoint(resume, config.algorithm)
    start = resume.updates if resume else 0
    root = Path(output)
    torch.manual_seed(config.seed)
    with DifferentiableEnv(env_config) as env:
        spec = env.env.spec
        if resume:
            if resume.config.algorithm != config.algorithm:
                raise ValueError("Incompatible algorithm")
            resume.bundle.validate_environment(spec)
            model = deepcopy(resume.bundle.policy)
        else:
            model = ActorCritic(proprio_dim=spec["proprio_shape"][0])
        model.train()
        optimizer = make_optimizer(model, config)
        if resume:
            validate_adam_checkpoint(optimizer, resume.optimizer)
            optimizer.load_state_dict(deepcopy(resume.optimizer))
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
        settings = {"env": env_config.to_dict(), "apg": asdict(config)}
        metadata = {
            **settings,
            "schema_version": 1,
            "kind": f"core-{config.algorithm}",
            "run_contract": run_identity("core", "train", env_config.task),
            "physics_gradient": physics_gradient(env_config),
            "status": "running",
            "initial_updates": start,
            "completed_updates": start,
            "saved_updates": 0,
            "requested_updates": config.updates,
            "checkpoint_interval": checkpoint_interval,
            "resume": {"source": resume.source, "sha256": resume.bundle.sha256}
            if resume
            else None,
            "resume_semantics": "policy+optimizer; environment and RNG reset",
        }
        root.mkdir(parents=True, exist_ok=False)
        with run_lifecycle(
            metadata, lambda record: write_json(root / "run.json", record)
        ):
            write_json(root / "config.json", settings)
            record_training_runtime(
                root,
                environment=env,
                task=env.env.task,
                learner=update,
                physics_adapter=env.env.physics,
                physics=env_config.physics,
                core_vector_env=True,
                packages=training_packages(env_config.physics),
            )
            with (root / "metrics.jsonl").open("x") as metrics:
                for index in range(1, config.updates + 1):
                    count = start + index
                    metric = update(env, model, optimizer, config)
                    metric.update(
                        update=count,
                        transitions=index * env_config.num_envs * config.horizon,
                    )
                    line = json.dumps(metric, allow_nan=False)
                    print(line, file=metrics, flush=True)
                    print(line, flush=True)
                    metadata["completed_updates"] = count
                    if index in (1, config.updates) or count % checkpoint_interval == 0:
                        publish_checkpoint(
                            root,
                            {
                                **settings,
                                "schema_version": 2,
                                "updates": count,
                                "model_spec": model.model_spec,
                                "env_spec": spec,
                                "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                            },
                            optimizer,
                            metadata,
                        )
    return model
