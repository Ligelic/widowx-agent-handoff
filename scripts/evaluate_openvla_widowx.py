"""Roll out an OpenVLA or Octo action server in SimplerEnv and save videos.

Run this in the simpler_env environment while the model server is serving
actions. For OpenVLA, the camera frame is resized to 256x256 with the same
Lanczos filter SimplerEnv uses for Octo, because Bridge training images are
256x256 and a raw 640x480 frame would be stretched. Rotation is converted from
Bridge Euler deltas to the axis-angle command used by the WidowX controller,
and the gripper is binarized to -1/1.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("DISPLAY", "")
os.environ.setdefault("VK_ICD_FILENAMES", str(Path(__file__).resolve().parents[1] / "config" / "nvidia_egl.json"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapy as media
import numpy as np
from PIL import Image
import requests
import tensorflow as tf
from transforms3d.euler import euler2axangle

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

import simpler_env
from grasp_features import FRAME_INTERVAL, TASKS, camera_frame
from widowx_skill_agent import SkillAgent
from widowx_vision_agent import VIDEO_POLICIES, VISION_POLICIES, VISION_SCHEDULES, VisionAgent
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_SEED = "greedy"
INNER_MONOLOGUE = "inner-monologue"
INNER_VISUAL_POLICIES = ("inner-monologue-roboprogress", "inner-monologue-rynnbrain")
INNER_POLICIES = (INNER_MONOLOGUE, *INNER_VISUAL_POLICIES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--video-server")
    parser.add_argument("--visual-planner-server")
    parser.add_argument("--planner-server")
    parser.add_argument("--action-backend", choices=("openvla", "octo"), default="openvla")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "openvla_widowx")
    parser.add_argument("--model-label", default="unknown")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-episode-steps", type=int, default=60)
    parser.add_argument("--control-freq", type=int, default=5)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "config" / "dev_layouts.json",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--policy", choices=["direct", "fixed", "affordance", "recover", *INNER_POLICIES, *VISION_POLICIES], default="direct")
    parser.add_argument("--vision-schedule", choices=VISION_SCHEDULES, default="legacy")
    parser.add_argument("--collect-grasp", action="store_true")
    parser.add_argument("--reconfigure-each-episode", action="store_true")
    return parser.parse_args()


def load_states(path: Path, tasks: list[str], episodes: int) -> tuple[dict[str, list[dict]], bool]:
    payload = json.loads(path.read_text())
    reset_from_seed = payload.get("reset_from_seed") is True
    selected = {}
    for task in tasks:
        rows = payload["tasks"][task][:episodes]
        if len(rows) < episodes:
            raise ValueError(f"{path} has {len(rows)} states for {task}, need {episodes}")
        layouts = [int(row["obj_episode_id"]) for row in rows]
        if any(not 0 <= layout < 24 for layout in layouts):
            raise ValueError(f"{task}: require layout IDs from 0 to 23")
        if not reset_from_seed and len(set(layouts)) != len(layouts):
            raise ValueError(f"{task}: require unique layout IDs from 0 to 23")
        if reset_from_seed and len({int(row["env_seed"]) for row in rows}) != len(rows):
            raise ValueError(f"{task}: seed replay requires a distinct seed per episode")
        selected[task] = rows
    return selected, reset_from_seed


def resize_for_openvla(image: np.ndarray, size: int) -> np.ndarray:
    resized = tf.image.resize(image, size=(size, size), method="lanczos3", antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8).numpy()


def bridge_action_to_widowx(action: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(action[3:6], dtype=np.float64)
    axis, angle = euler2axangle(float(roll), float(pitch), float(yaw))
    rotation = np.asarray(axis, dtype=np.float64) * float(angle)
    gripper = np.array([1.0 if action[6] >= 0.5 else -1.0], dtype=np.float64)
    return np.concatenate([np.asarray(action[:3], dtype=np.float64), rotation, gripper])


def query_action(server: str, image: np.ndarray, instruction: str, octo: bool = False):
    image = np.ascontiguousarray(image, dtype=np.uint8)
    payload = query_service(server, "", {
        "image": base64.b64encode(image.tobytes()).decode("ascii"),
        "shape": list(image.shape),
        "instruction": instruction,
    })
    action = np.asarray(payload["action"], dtype=np.float64)
    if octo:
        return action, np.asarray(payload["env_action"], dtype=np.float64)
    return action


def query_service(server: str, endpoint: str, body: dict) -> dict:
    response = requests.post(
        server.rstrip("/") + "/" + endpoint,
        json=body,
        timeout=120,
    )
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    response.raise_for_status()
    return payload


def query_grasp(server, rgb, commands):
    return query_service(server, "grasp", {
        "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
        "shape": list(rgb.shape), "command": commands.tolist(),
    })["probability"]


def query_video(server, frames, task, question=None, visual_plan=None):
    length = len(frames)
    indices = (np.rint(np.linspace(0, length - 1, 8)).astype(int).tolist() if length > 8
               else list(range(length)) + [length - 1] * (8 - length))
    clip = np.stack([frames[i] for i in indices])
    return query_service(server, "feedback", {
        "rgb": base64.b64encode(clip.tobytes()).decode("ascii"), "shape": list(clip.shape),
        "task": task, "frame_indices": indices, "frames": length,
        **({"visual_plan": visual_plan} if visual_plan is not None else {}),
        **({"question": question} if question is not None else {}),
    })


def video_frame(image):
    height, width = image.shape[:2]
    return np.asarray(Image.fromarray(image).resize((round(width * 240 / height), 240),
                                                   Image.Resampling.LANCZOS))


def run_episode(
    env,
    server: str,
    task: str,
    episode_id: int,
    env_seed: int,
    output_dir: Path,
    image_size: int,
    model_label: str,
    layout: int,
    policy: str,
    max_steps: int,
    reset_from_seed: bool = False,
    collect_grasp: bool = False,
    reconfigure: bool = False,
    video_server: str | None = None,
    action_backend: str = "openvla",
    vision_schedule: str = "legacy",
    visual_planner_server: str | None = None,
    planner_server: str | None = None,
) -> dict:
    started = time.perf_counter()
    options = {} if reset_from_seed else {"obj_init_options": {"episode_id": layout}}
    if reconfigure:
        options["reconfigure"] = True
    obs, reset_info = env.reset(seed=env_seed, options=options)
    if int(reset_info["episode_id"]) != layout:
        raise RuntimeError(f"Layout mismatch for {task}: requested {layout}, got {reset_info['episode_id']}")
    instruction = env.get_language_instruction()
    use_inner = policy in INNER_POLICIES
    use_vision = policy in VISION_POLICIES or use_inner
    use_video = policy in VIDEO_POLICIES or use_inner
    if use_inner:
        from widowx_inner_monologue import InnerMonologueAgent

        def visual_plan(frames, task, context):
            return query_video(visual_planner_server, frames, task, visual_plan=context)

        agent = InnerMonologueAgent(
            task, max_steps,
            lambda frames, task, question=None: query_video(video_server, frames, task, question),
            lambda prompt, plans: query_service(planner_server or video_server, "plan", {"prompt": prompt, "plans": plans})["answer"],
            request_visual_plan=visual_plan if policy in INNER_VISUAL_POLICIES else None,
        )
    elif use_vision:
        def plan(context, candidates):
            return query_service(planner_server or server, "plan", {"context": context, "candidates": candidates})["scores"]

        agent = VisionAgent(task, max_steps, lambda rgb, commands: query_grasp(server, rgb, commands),
                            plan if policy == "vision-llm" else None,
                            request_video=(lambda frames, task, **kwargs: query_video(video_server, frames, task, **kwargs))
                            if use_video else None, schedule=vision_schedule)
    else:
        agent = SkillAgent(task, policy, max_steps) if policy != "direct" else None
    inference_seconds = 0.0
    agent_seconds = 0.0
    stage_trace = []
    image = get_image_from_maniskill2_obs_dict(env, obs)
    initial_state = hashlib.sha256(env.unwrapped.get_state().tobytes()).hexdigest() if reconfigure else None
    initial_rgb = hashlib.sha256(image.tobytes()).hexdigest() if reconfigure else None
    frames = [image]
    grasp_frames = [camera_frame(image)] if use_vision or collect_grasp else []
    video_frames = [video_frame(image)] if use_video else []
    gripper = []
    raw_actions = []
    env_actions = []
    success = False
    truncated = False
    info = {}
    error = ""
    octo = action_backend == "octo"
    model_seed = env_seed if octo else MODEL_SEED
    try:
        if octo:
            query_service(server, "reset", {"seed": model_seed, "instruction": instruction})
        for step in range(max_steps):
            skill_instruction = instruction
            if agent is not None:
                action_started = time.perf_counter()
                if use_vision:
                    skill_instruction = agent.instruction(step, instruction,
                                                          video_frames if use_video else grasp_frames, gripper)
                else:
                    skill_instruction = agent.instruction(step, instruction)
                agent_seconds += time.perf_counter() - action_started
            model_image = image if octo else resize_for_openvla(image, image_size)
            action_started = time.perf_counter()
            if octo:
                raw_action, env_action = query_action(server, model_image, skill_instruction, octo=True)
            else:
                raw_action = query_action(server, model_image, skill_instruction)
            action_seconds = time.perf_counter() - action_started
            inference_seconds += action_seconds
            if raw_action.shape != (7,) or not np.isfinite(raw_action).all():
                raise ValueError(f"{action_backend} returned an invalid 7D action")
            if octo:
                if env_action.shape != (7,) or not np.isfinite(env_action).all() or env_action[6] not in (-1, 1):
                    raise ValueError("Octo returned an invalid WidowX action")
            else:
                env_action = bridge_action_to_widowx(raw_action)
            raw_actions.append(raw_action)
            obs, _reward, terminated, truncated, info = env.step(env_action)
            env_actions.append(env_action)
            gripper.append(int(env_action[6]))
            if "success" not in info:
                raise RuntimeError("The pinned WidowX environment must provide info['success']")
            if collect_grasp and "is_src_obj_grasped" not in info:
                raise RuntimeError("Grasp collection requires info['is_src_obj_grasped']")
            success = bool(info["success"])
            if agent is not None:
                action_started = time.perf_counter()
                agent.observe_action(env_action)
                agent_seconds += time.perf_counter() - action_started
            stage_trace.append({
                "step": step, "skill": agent.stage if agent else "direct", "instruction": skill_instruction,
                "raw_action": raw_action.tolist(), "executed_action": env_action.tolist(),
                "action_request_seconds": round(action_seconds, 6),
                "grasp_now_label": bool(info.get("is_src_obj_grasped")),
                "continuous_grasp_label": bool(info.get("consecutive_grasp")),
                "success": success,
            })
            image = get_image_from_maniskill2_obs_dict(env, obs)
            frames.append(image)
            if grasp_frames:
                grasp_frames.append(camera_frame(image))
            if use_video:
                video_frames.append(video_frame(image))
                stage_trace[-1]["video_feedback"] = agent.feedback
            if use_vision:
                stage_trace[-1].update(
                    grasp_probability=agent.probability if step > 0 and step % FRAME_INTERVAL == 0 else None,
                    estimated_grasp_state=agent.state,
                )
            new_instruction = env.get_language_instruction()
            if new_instruction != instruction:
                instruction = new_instruction
            if success or terminated or truncated:
                break
        else:
            truncated = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        success = False
    success = bool(success)
    rollout_seconds = time.perf_counter() - started
    video_name = f"{task}_layout_{layout}_seed_{env_seed}_success_{success}.mp4"
    video_path = output_dir / video_name
    if frames:
        media.write_video(str(video_path), frames, fps=5)
    raw = np.asarray(raw_actions, dtype=np.float64) if raw_actions else np.zeros((0, 7))
    executed = np.asarray(env_actions, dtype=np.float64) if env_actions else np.zeros((0, 7))
    if collect_grasp and not error:
        np.savez_compressed(
            video_path.with_suffix(".npz"),
            frames=np.stack(grasp_frames),
            gripper=executed[:, 6].astype(np.int8),
            grasp=np.array([row["grasp_now_label"] for row in stage_trace], dtype=bool),
        )
    return {
        "model": model_label,
        "task": task,
        "episode": episode_id,
        "env_seed": env_seed,
        "model_seed": model_seed,
        "instruction": instruction,
        "success": success,
        "truncated": bool(truncated),
        "control_steps": int(len(executed)),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "rollout_seconds": round(rollout_seconds, 6),
        "inference_seconds": round(inference_seconds, 6),
        "agent_seconds": round(agent_seconds, 6),
        "vision_seconds": round(agent.vision_seconds, 6) if use_vision else 0.0,
        "planner_seconds": round(agent.planner_seconds, 6) if use_vision else 0.0,
        "agent_plans": agent.plans if use_vision else 0,
        "layout": layout,
        "policy": policy,
        "agent_switches": sum(event.get("changed", True) for event in agent.events[1:]) if agent else 0,
        "agent_retries": agent.retries if agent else 0,
        "agent_events": agent.events if agent else [],
        "stage_trace": stage_trace,
        "exception": error,
        "mean_abs_xyz": float(np.mean(np.abs(raw[:, :3]))) if len(raw) else None,
        "gripper_close_fraction": float(np.mean(executed[:, 6] < 0)) if len(executed) else None,
        "reset_info": {key: str(value) for key, value in dict(reset_info).items()},
        "initial_state_sha256": initial_state,
        "initial_rgb_sha256": initial_rgb,
        "episode_stats": info.get("episode_stats", {}),
        "video": str(video_path),
    }


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def write_episodes_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "model",
        "task",
        "episode",
        "layout",
        "policy",
        "rollout_seconds",
        "inference_seconds",
        "agent_seconds",
        "vision_seconds",
        "planner_seconds",
        "agent_plans",
        "agent_switches",
        "agent_retries",
        "env_seed",
        "model_seed",
        "success",
        "control_steps",
        "truncated",
        "exception",
        "is_src_obj_grasped",
        "moved_correct_obj",
        "moved_wrong_obj",
        "src_on_target",
        "consecutive_grasp",
        "mean_abs_xyz",
        "gripper_close_fraction",
        "video",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            stats = record.get("episode_stats") or {}
            writer.writerow(
                {
                    "model": record["model"],
                    "task": record["task"],
                    "episode": record["episode"],
                    "layout": record["layout"],
                    "policy": record["policy"],
                    "rollout_seconds": record["rollout_seconds"],
                    "inference_seconds": record["inference_seconds"],
                    "agent_seconds": record["agent_seconds"],
                    "vision_seconds": record["vision_seconds"],
                    "planner_seconds": record["planner_seconds"],
                    "agent_plans": record["agent_plans"],
                    "agent_switches": record["agent_switches"],
                    "agent_retries": record["agent_retries"],
                    "env_seed": record["env_seed"],
                    "model_seed": record["model_seed"],
                    "success": record["success"],
                    "control_steps": record["control_steps"],
                    "truncated": record["truncated"],
                    "exception": record["exception"],
                    "is_src_obj_grasped": bool(stats.get("is_src_obj_grasped")),
                    "moved_correct_obj": bool(stats.get("moved_correct_obj")),
                    "moved_wrong_obj": bool(stats.get("moved_wrong_obj")),
                    "src_on_target": bool(stats.get("src_on_target")),
                    "consecutive_grasp": bool(stats.get("consecutive_grasp")),
                    "mean_abs_xyz": record["mean_abs_xyz"],
                    "gripper_close_fraction": record["gripper_close_fraction"],
                    "video": record["video"],
                }
            )


def main() -> None:
    args = parse_args()
    if (args.policy in VIDEO_POLICIES or args.policy in INNER_POLICIES) and not args.video_server:
        raise SystemExit("--video-server is required for video policies")
    if args.policy in INNER_VISUAL_POLICIES and not args.visual_planner_server:
        raise SystemExit("--visual-planner-server is required for Inner Monologue visual planning")
    if args.vision_schedule != "legacy" and args.policy not in VIDEO_POLICIES:
        raise SystemExit("--vision-schedule requires a video feedback policy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ready = requests.get(args.server, timeout=10)
    ready.raise_for_status()
    octo_history = ready.json().get("keep_history", False) if args.action_backend == "octo" else None
    states, reset_from_seed = load_states(args.eval_config, args.tasks, args.episodes)
    records = []
    for task in args.tasks:
        env = simpler_env.make(
            task,
            max_episode_steps=args.max_episode_steps,
            control_freq=args.control_freq,
        )
        for episode_id, row in enumerate(states[task]):
            record = run_episode(
                env,
                args.server,
                task,
                episode_id,
                int(row["env_seed"]),
                args.output_dir,
                args.image_size,
                args.model_label,
                int(row["obj_episode_id"]),
                args.policy,
                args.max_episode_steps,
                reset_from_seed,
                args.collect_grasp,
                args.reconfigure_each_episode,
                args.video_server,
                args.action_backend,
                args.vision_schedule,
                args.visual_planner_server,
                args.planner_server,
            )
            records.append(record)
            print(
                json.dumps(
                    {
                        key: record[key]
                        for key in ("model", "task", "env_seed", "success", "control_steps", "exception", "video")
                    }
                ),
                flush=True,
            )
        env.close()
    invalid = [record for record in records if record["exception"]]
    valid = [record for record in records if not record["exception"]]
    failures = [record for record in valid if not record["success"]]
    summary = {
        "model": args.model_label,
        "eval_config": str(args.eval_config),
        "policy": args.policy,
        "vision_schedule": args.vision_schedule if args.policy in VIDEO_POLICIES else None,
        "octo_keep_history": octo_history,
        "image_size": args.image_size,
        "control_freq": args.control_freq,
        "max_episode_steps": args.max_episode_steps,
        "model_seed": "env_seed per layout" if args.action_backend == "octo" else MODEL_SEED,
        "reconfigure_each_episode": args.reconfigure_each_episode,
        "episodes": len(records),
        "valid_episodes": len(valid),
        "invalid_episodes": len(invalid),
        "successes": sum(record["success"] for record in valid),
        "failures": len(failures),
        "failure_videos": [record["video"] for record in failures],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "episodes": records}, indent=2, default=json_default) + "\n"
    )
    write_episodes_csv(args.output_dir / "episodes.csv", records)
    print(json.dumps(summary, indent=2, default=json_default), flush=True)
    if invalid:
        raise SystemExit("Invalid episodes were recorded; fix the error and rerun before comparing success rates.")


if __name__ == "__main__":
    main()
