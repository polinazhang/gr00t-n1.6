#!/usr/bin/env python3
"""Run GR00T-N1.6 RoboCasa static inference over one Franka dataset."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path("/coc/testnvme/xzhang3205/vla-adaptation")
ROOT = REPO_ROOT / "models/gr00t-n1.6"
STATIC = REPO_ROOT / "static-inference"
FRANKA = STATIC / "franka"
sys.path[:0] = [str(FRANKA), str(STATIC), str(REPO_ROOT), str(ROOT)]
from franka.data import FrankaDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype

CHECKPOINT = REPO_ROOT / "checkpoints/gr00t/gr00t-n1.6"
EMBODIMENT = EmbodimentTag.ROBOCASA_PANDA_OMRON
HORIZON = 16
STEPS = 4
OVERFLOW = 12


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--save-meta", action="store_true")
    p.add_argument("--no-gradnorm", action="store_true")
    return p.parse_args()


def means(checkpoint):
    raw = json.loads((checkpoint / "statistics.json").read_text())["robocasa_panda_omron"]
    return (
        {k: np.asarray(v["mean"], np.float32) for k, v in raw["state"].items()},
        {k: np.asarray(v["mean"], np.float32) for k, v in raw["action"].items()},
    )


def build(policy, content, overflow):
    processed = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": content}])
    collated = _rec_to_dtype(policy.collate_fn([processed]), dtype=torch.bfloat16)
    inputs = collated["inputs"]
    inputs["action"][:, : len(overflow), OVERFLOW] = torch.as_tensor(
        overflow, device=inputs["action"].device, dtype=inputs["action"].dtype
    )
    time = inputs["action_mask"].any(dim=-1, keepdim=True)
    inputs["action_mask"].zero_()
    inputs["action_mask"][..., :7] = time
    inputs["action_mask"][..., OVERFLOW : OVERFLOW + 1] = time
    return collated


def save(path, values, shape):
    np.save(path, np.asarray(values, np.float32) if values else np.empty(shape, np.float32))


def main():
    a = parse_args()
    policy = Gr00tPolicy(embodiment_tag=EMBODIMENT, model_path=a.checkpoint, device=a.device)
    state_mean, action_mean = means(a.checkpoint)
    dataset = FrankaDataset(a.dataset_dir)
    episodes = list(dataset)[: a.max_episodes]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for ep in episodes:
        count = max(0, len(ep) - HORIZON + 1)
        count = min(count, a.max_frames) if a.max_frames is not None else count
        loss = [[] for _ in range(STEPS)]
        cos = [[] for _ in range(STEPS)]
        grad = [[] for _ in range(STEPS)]
        targets = []
        vel = [[] for _ in range(STEPS)]
        for frame in range(count):
            s = ep.state[frame]
            actions = ep.actions[frame : frame + HORIZON]
            grip = state_mean["gripper_qpos"].copy()
            grip[0] = s[7]
            content = VLAStepData(
                images={
                    "res256_image_side_0": [ep.image("observation.images.camera_front", frame)],
                    "res256_image_side_1": [ep.image("observation.images.camera_side", frame)],
                    "res256_image_wrist_0": [ep.image("observation.images.camera_wrist", frame)],
                },
                masks=None,
                states={
                    "end_effector_position_relative": s[:3][None],
                    "end_effector_rotation_relative": s[3:7][None],
                    "gripper_qpos": grip[None],
                    "base_position": state_mean["base_position"][None],
                    "base_rotation": state_mean["base_rotation"][None],
                },
                actions={
                    "end_effector_position": actions[:, :3],
                    "end_effector_rotation": actions[:, 3:6],
                    "gripper_close": actions[:, 7:8],
                    "base_motion": np.broadcast_to(action_mean["base_motion"], (HORIZON, 4)).copy(),
                    "control_mode": np.broadcast_to(
                        action_mean["control_mode"], (HORIZON, 1)
                    ).copy(),
                },
                text=ep.instruction,
                embodiment=EMBODIMENT,
            )
            result = policy.model.static_inference(
                **build(policy, content, actions[:, 6]), compute_gradnorm=not a.no_gradnorm
            )
            for step in range(STEPS):
                loss[step].append(result["final_loss"][step])
                cos[step].append(result["cosine"][step])
                grad[step].append(result["gradnorm_vision"][step])
            if a.save_meta:
                targets.append(result["u"][0, :HORIZON, [0, 1, 2, 3, 4, 5, 6, OVERFLOW]].numpy())
                for step in range(STEPS):
                    vel[step].append(
                        result["v"][step][0, :HORIZON, [0, 1, 2, 3, 4, 5, 6, OVERFLOW]].numpy()
                    )
        out = a.output_dir / f"episode_{ep.episode_index:03d}"
        out.mkdir(parents=True, exist_ok=True)
        for step in range(STEPS):
            save(out / f"final_loss_{step}.npy", loss[step], (0,))
            save(out / f"cosine_{step}.npy", cos[step], (0,))
            save(out / f"gradnorm_vision_step_{step}.npy", grad[step], (0,))
        if a.save_meta:
            meta = out / "meta"
            meta.mkdir(exist_ok=True)
            save(meta / "u.npy", targets, (0, HORIZON, 8))
            for step in range(STEPS):
                save(meta / f"v_{step}.npy", vel[step], (0, HORIZON, 8))
        (out / "trajectory_meta.json").write_text(
            json.dumps(
                {
                    "model": "gr00t-n1.6",
                    "embodiment": "robocasa_panda_omron",
                    "dataset_name": a.dataset_dir.name,
                    "episode_index": ep.episode_index,
                    "source_length": len(ep),
                    "action_horizon": HORIZON,
                    "num_frames_used": count,
                    "metric_dims": [0, 1, 2, 3, 4, 5, 6, 12],
                    "overflow_arm_dimension": 12,
                    "instruction": ep.instruction,
                },
                indent=2,
            )
            + "\n"
        )
        total += count
        dataset.clear_video_cache()
    (a.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "model": "gr00t-n1.6",
                "dataset_name": a.dataset_dir.name,
                "episodes": len(episodes),
                "frames": total,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
