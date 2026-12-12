"""Evaluate RoboProgress on the matched T1/T2 formal rollouts.

The script keeps the final-task score and the prefix state checks separate:
the former asks whether the whole instruction is complete, while the latter
asks whether the object is currently being picked up.  Prefixes only contain
frames through the labelled state, so no later frames are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch
from PIL import Image

from roboprogress import RoboProgress


SUMMARIES = (
    ("direct", "results/vision-agent-matched-direct/direct/summary.json"),
    ("recover", "results/vision-agent-matched-recover/recover/summary.json"),
    ("vision-rule", "results/vision-agent-matched-vision-rule/vision-rule/summary.json"),
    ("vision-llm", "results/vision-agent-matched-vision-llm/vision-llm/summary.json"),
)

TASK_INFO = {
    "widowx_spoon_on_towel": {
        "name": "T1",
        "full": "put the spoon on the towel",
        "pick": "pick up the spoon",
    },
    "widowx_put_eggplant_in_basket": {
        "name": "T2",
        "full": "put the eggplant in the basket",
        "pick": "pick up the eggplant",
    },
}


def read_frames(video: Path) -> list[Image.Image]:
    with av.open(str(video)) as container:
        frames = [
            frame.to_image().resize(
                (round(frame.width * 240 / frame.height), 240),
                Image.Resampling.LANCZOS,
            )
            for frame in container.decode(video=0)
        ]
    return frames


def scalar_tail(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return scalar_tail(value[-1])
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def call(model, instruction: str, frames: list[Image.Image], warm: bool = False):
    if warm:
        model.predict(instruction, frames)
        torch.cuda.synchronize()
    before = perf_counter()
    result = model.predict(instruction, frames)
    torch.cuda.synchronize()
    elapsed = (perf_counter() - before) * 1000
    return result, elapsed


def episode_key(mode: str, episode: dict):
    return (mode, episode["task"], int(episode["layout"]), int(episode["env_seed"]))


def load_episodes(root: Path):
    rows = []
    seen = set()
    for mode, rel in SUMMARIES:
        path = root / rel
        data = json.loads(path.read_text(encoding="utf-8"))
        for episode in data["episodes"]:
            if episode["task"] not in TASK_INFO:
                continue
            key = episode_key(mode, episode)
            if key in seen:
                raise ValueError(f"duplicate episode: {key}")
            seen.add(key)
            rows.append((mode, episode))
    rows.sort(key=lambda x: (x[1]["task"], x[0], int(x[1]["layout"])))
    if len(rows) != 80:
        raise ValueError(f"expected 80 formal episodes, found {len(rows)}")
    return rows


def prefix_picks(episode: dict):
    trace = episode["stage_trace"]
    labels = [bool(x["grasp_now_label"]) for x in trace]
    close_empty = [
        i
        for i, x in enumerate(trace)
        if float(x["executed_action"][-1]) < 0 and not labels[i]
    ]
    holding = [i for i, label in enumerate(labels) if label]
    picks = []
    if close_empty:
        i = close_empty[0]
        picks.append(("empty_closed", i, False))
    if holding:
        # Prefer a continuously labelled holding state when one is available.
        sustained = [i for i, x in enumerate(trace) if bool(x["continuous_grasp_label"])]
        i = sustained[0] if sustained else holding[0]
        picks.append(("holding", i, True))
    # The final prefix documents what the model sees immediately before the
    # environment stops, and is retained even when no grasp was achieved.
    picks.append(("final", len(trace) - 1, labels[-1]))
    return picks


def auc(rows):
    pos = np.asarray([r["score"] for r in rows if r["label"]], dtype=float)
    neg = np.asarray([r["score"] for r in rows if not r["label"]], dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--processor", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = load_episodes(args.root)

    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = RoboProgress.from_pretrained(
        str(args.model),
        base_model_id=str(args.processor),
        attn_implementation="sdpa",
        device=device,
    )

    full_rows = []
    prefix_rows = []
    model_calls = 0
    timings = []
    warm = True
    for mode, episode in rows:
        task = TASK_INFO[episode["task"]]
        video = Path(episode["video"])
        if not video.is_absolute():
            video = args.root / video
        frames = read_frames(video)
        expected = len(episode["stage_trace"]) + 1
        if len(frames) != expected:
            raise ValueError(f"frame/trace mismatch {video}: {len(frames)} vs {expected}")

        result, milliseconds = call(model, task["full"], frames, warm=warm)
        warm = False
        model_calls += 1
        timings.append(milliseconds)
        full_rows.append(
            {
                "mode": mode,
                "task": episode["task"],
                "layout": episode["layout"],
                "env_seed": episode["env_seed"],
                "rollout_success": bool(episode["success"]),
                "frames": len(frames),
                "milliseconds": milliseconds,
                "progress_final": float(scalar_tail(result.progress)),
                "success_final": float(scalar_tail(result.success)),
                "subtask_final": str(scalar_tail(result.subtask)),
                "curve": result.to_dict(),
            }
        )

        for state, step, label in prefix_picks(episode):
            # Video frame 0 is reset; trace step i is represented by frame i+1.
            clip = frames[: step + 2]
            result, milliseconds = call(model, task["pick"], clip)
            model_calls += 1
            timings.append(milliseconds)
            prefix_rows.append(
                {
                    "mode": mode,
                    "task": episode["task"],
                    "layout": episode["layout"],
                    "env_seed": episode["env_seed"],
                    "state": state,
                    "step": step,
                    "label": bool(label),
                    "frames": len(clip),
                    "milliseconds": milliseconds,
                    "score": float(scalar_tail(result.success)),
                    "progress_final": float(scalar_tail(result.progress)),
                    "subtask_final": str(scalar_tail(result.subtask)),
                }
            )
        if len(full_rows) % 8 == 0:
            print(json.dumps(full_rows[-1], ensure_ascii=False), flush=True)

    report = {
        "model": str(args.model),
        "processor": str(args.processor),
        "episodes": len(full_rows),
        "model_calls": model_calls,
        "full": full_rows,
        "prefix": prefix_rows,
        "timing_ms": {
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
            "max": float(np.max(timings)),
        },
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    for task, info in TASK_INFO.items():
        task_rows = [r for r in prefix_rows if r["task"] == task and r["state"] in ("empty_closed", "holding")]
        positive = [r for r in task_rows if r["label"]]
        negative = [r for r in task_rows if not r["label"]]
        report.setdefault("prefix_metrics", {})[info["name"]] = {
            "n": len(task_rows),
            "positive": len(positive),
            "negative": len(negative),
            "recall_at_0_5": (sum(r["score"] >= 0.5 for r in positive) / len(positive)) if positive else None,
            "false_positive_rate_at_0_5": (sum(r["score"] >= 0.5 for r in negative) / len(negative)) if negative else None,
            "auc": auc(task_rows),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
