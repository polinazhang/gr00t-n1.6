#!/usr/bin/env python3
"""Run native DROID static inference for GR00T-N1.6 on one trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path("/coc/testnvme/xzhang3205/vla-adaptation")
GR00T_ROOT = REPO_ROOT / "models/gr00t-n1.6"
STATIC_ROOT = REPO_ROOT / "static-inference"
sys.path[:0] = [str(STATIC_ROOT), str(REPO_ROOT), str(GR00T_ROOT)]

from droid.archive import DroidTrajectory, manifest_entry
from droid.contracts import droid_action, droid_state
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype

DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints/gr00t/gr00t-n1.6-droid"
EMBODIMENT = EmbodimentTag.OXE_DROID
ACTION_DIM = 8


def split_state(state: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "joint_position": state[:7][None],
        "gripper_position": state[7:8][None],
    }


def split_actions(actions: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "joint_position": actions[:, :7],
        "gripper_position": actions[:, 7:8],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trajectory-index", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save-meta", action="store_true")
    parser.add_argument("--no-gradnorm", action="store_true")
    return parser.parse_args()


def build_inputs(policy, content: VLAStepData):
    processed = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": content}])
    collated = _rec_to_dtype(policy.collate_fn([processed]), dtype=torch.bfloat16)
    return collated


def main():
    args = parse_args()
    entry = manifest_entry(args.manifest, args.trajectory_index)
    policy = Gr00tPolicy(embodiment_tag=EMBODIMENT, model_path=args.checkpoint, device=args.device)
    modality_config = policy.get_modality_config()
    action_indices = modality_config["action"].delta_indices
    horizon = len(action_indices)
    if action_indices != list(range(horizon)):
        raise ValueError("DROID runner requires contiguous action indices starting at zero")
    num_steps = policy.model.action_head.num_inference_timesteps
    args.output_dir.mkdir(parents=True, exist_ok=True)
    losses = [[] for _ in range(num_steps)]
    cosines = [[] for _ in range(num_steps)]
    gradnorms = [[] for _ in range(num_steps)]
    targets, velocities = [], [[] for _ in range(num_steps)]

    with DroidTrajectory(entry["archive_path"]) as trajectory:
        frame_count = max(0, len(trajectory) - horizon + 1)
        if args.max_frames is not None:
            frame_count = min(frame_count, args.max_frames)
        for frame in range(frame_count):
            native_state = droid_state(trajectory.arrays["observation_joint_position"][frame], trajectory.arrays["observation_gripper_position"][frame])
            native_actions = droid_action(
                trajectory.arrays["action_joint_position"][frame : frame + horizon],
                trajectory.arrays["action_gripper_position"][frame : frame + horizon],
            )
            content = VLAStepData(
                images={
                    key: [trajectory.image(key, frame)]
                    for key in modality_config["video"].modality_keys
                },
                masks=None,
                states=split_state(native_state),
                actions=split_actions(native_actions),
                text=trajectory.prompt,
                embodiment=EMBODIMENT,
            )
            result = policy.model.static_inference(**build_inputs(policy, content), compute_gradnorm=not args.no_gradnorm)
            for step in range(num_steps):
                losses[step].append(result["final_loss"][step])
                cosines[step].append(result["cosine"][step])
                gradnorms[step].append(result["gradnorm_vision"][step])
            if args.save_meta:
                targets.append(result["u"][0, :horizon, :ACTION_DIM].numpy())
                for step in range(num_steps):
                    velocities[step].append(result["v"][step][0, :horizon, :ACTION_DIM].numpy())

    for step in range(num_steps):
        np.save(args.output_dir / f"final_loss_{step}.npy", np.asarray(losses[step], dtype=np.float32))
        np.save(args.output_dir / f"cosine_{step}.npy", np.asarray(cosines[step], dtype=np.float32))
        np.save(args.output_dir / f"gradnorm_vision_step_{step}.npy", np.asarray(gradnorms[step], dtype=np.float32))
    if args.save_meta:
        meta = args.output_dir / "meta"
        meta.mkdir(exist_ok=True)
        np.save(meta / "u.npy", np.stack(targets).astype(np.float32))
        for step in range(num_steps):
            np.save(meta / f"v_{step}.npy", np.stack(velocities[step]).astype(np.float32))
    (args.output_dir / "trajectory_meta.json").write_text(json.dumps({
        "model": "gr00t-n1.6",
        "embodiment": EMBODIMENT.value,
        "checkpoint": str(args.checkpoint),
        "num_denoise_steps": num_steps,
        "trajectory_index": args.trajectory_index,
        "trajectory_id": entry["trajectory_id"],
        "source_length": entry["length"],
        "action_horizon": horizon,
        "num_frames_used": frame_count,
        "discarded_tail": min(horizon - 1, entry["length"]),
        "metric_dims_after_model_concatenation": list(range(ACTION_DIM)),
        "action_source": "joint_position + gripper_position",
        "model_action_representation": "normalized chunk-relative joint positions + absolute gripper position",
        "language_field": "language_instruction",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
