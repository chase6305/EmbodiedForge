"""Read pre-reset G1 termination measurements from the native evaluator's transitions."""

import torch


class FailureRecorder:
    def __init__(self, env, transition_key):
        self.env = env
        self.transition_key = transition_key
        self.active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.failures = {}

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset_to_frames(self, frames, env_ids=None):
        result = self.env.reset_to_frames(frames, env_ids=env_ids)
        self.active[slice(None) if env_ids is None else env_ids] = True
        return result

    def step(self, action):
        state = self.env.step(action)
        transition = state.info[self.transition_key]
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
        for clip, frame, (ref_h, sim_h, ref_z, sim_z), (height, tilt) in zip(
            clips.tolist(),
            local_frames,
            values.tolist(),
            exceeded.tolist(),
            strict=True,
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

    def result(self):
        cfg = self.env.supermimic_mdp.cfg
        return {
            "height_threshold_m": cfg.term_height,
            "up_z_threshold": cfg.term_tilt,
            "per_clip": self.failures,
        }
