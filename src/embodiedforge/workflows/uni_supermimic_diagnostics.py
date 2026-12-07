"""Read pre-reset G1 termination measurements from the native evaluator's transitions."""

import torch


class _PelvisHistory:
    """Keep just the last frames and simulated root measurements on the physics device."""

    def __init__(self, env, limit):
        self.mdp = env.supermimic_mdp
        # A row is reassigned when its clip ends. Larger requests need no extra storage.
        self.capacity = min(limit, int(self.mdp.motion.clip_len.max().item()) - 1)
        shape = (self.capacity, env.num_envs)
        self.frames = torch.empty(shape, device=env.device, dtype=torch.long)
        self.pelvis = torch.empty((*shape, 2), device=env.device)
        self.assigned_at = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )
        self.steps = 0

    def reset(self, rows):
        self.assigned_at[rows] = self.steps

    def append(self, transition):
        pos, rot = self.mdp.codec.unflatten(transition["s1"])[:2]
        slot = self.steps % self.capacity
        self.frames[slot].copy_(transition["f"])
        self.pelvis[slot, :, 0].copy_(pos[:, 2])
        self.pelvis[slot, :, 1].copy_(rot[:, 2, 2])
        self.steps += 1

    def read(self, row, clip):
        start = max(int(self.assigned_at[row].item()), self.steps - self.capacity)
        slots = (
            torch.arange(start, self.steps, device=self.frames.device) % self.capacity
        )
        frames = self.frames[slots, row] + 1
        simulated = self.pelvis[slots, row]
        motion = self.mdp.motion
        pos, rot = motion.ref_state(frames)[:2]
        return {
            "frame": (frames - motion.clip_start[clip]).tolist(),
            "reference_height_m": pos[:, 2].tolist(),
            "simulated_height_m": simulated[:, 0].tolist(),
            "reference_up_z": rot[:, 2, 2].tolist(),
            "simulated_up_z": simulated[:, 1].tolist(),
        }


class FailureRecorder:
    def __init__(self, env, transition_key, *, history=None):
        self.env = env
        self.transition_key = transition_key
        self.active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.failures = {}
        self.history = _PelvisHistory(env, history) if history else None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset_to_frames(self, frames, env_ids=None):
        result = self.env.reset_to_frames(frames, env_ids=env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self.active[rows] = True
        if self.history is not None:
            self.history.reset(rows)
        return result

    def step(self, action):
        state = self.env.step(action)
        transition = state.info[self.transition_key]
        if self.history is not None:
            self.history.append(transition)
        rows = (self.active & transition["term"]).nonzero(as_tuple=True)[0]
        # Upstream keeps stepping the entire physics batch, including rows whose
        # last assigned clip already ended. Only explicit assignments reactivate them.
        self.active.logical_and_(~transition["done"])
        if rows.numel():
            self._record(transition, rows)
        return state

    def _record(self, transition, rows):
        mdp = self.env.supermimic_mdp
        motion = mdp.motion
        current = transition["f"][rows]
        frames = current + 1
        clips = motion.clip_id[current]
        ref_pos, ref_rot = motion.ref_state(frames)[:2]
        pos, rot = mdp.codec.unflatten(transition["s1"][rows])[:2]
        values = torch.stack(
            (ref_pos[:, 2], pos[:, 2], ref_rot[:, 2, 2], rot[:, 2, 2]), dim=1
        )
        exceeded = torch.stack(
            (
                (values[:, 0] - values[:, 1]).abs() > mdp.cfg.term_height,
                (values[:, 2] - values[:, 3]).abs() > mdp.cfg.term_tilt,
            ),
            dim=1,
        )
        local_frames = (frames - motion.clip_start[clips]).tolist()
        clip_ids = clips.tolist()
        for clip, frame, (ref_h, sim_h, ref_z, sim_z), (height, tilt) in zip(
            clip_ids, local_frames, values.tolist(), exceeded.tolist(), strict=True
        ):
            self.failures[motion.names[clip]] = {
                "frame": frame,
                "reference_height_m": ref_h,
                "simulated_height_m": sim_h,
                "reference_up_z": ref_z,
                "simulated_up_z": sim_z,
                "height_exceeded": height,
                "tilt_exceeded": tilt,
            }
        if self.history is not None:
            for row, clip in zip(rows.tolist(), clip_ids, strict=True):
                self.failures[motion.names[clip]]["history"] = self.history.read(
                    row, clip
                )

    def result(self):
        cfg = self.env.supermimic_mdp.cfg
        return {
            "height_threshold_m": cfg.term_height,
            "up_z_threshold": cfg.term_tilt,
            "per_clip": self.failures,
        }
