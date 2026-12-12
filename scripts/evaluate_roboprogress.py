"""Compare RoboProgress with the existing CNN on held-out T1 development layouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from grasp_features import FRAME_INTERVAL, TASKS, grasp_features
from train_grasp import fit, load_episodes, make_dataset, partition


def select_frames(grasp, gripper):
    # The first sustained example of each state per rollout, on the Agent's sampling cadence.
    for wanted in (False, True):
        for i in range(2 * FRAME_INTERVAL, len(grasp) + 1, FRAME_INTERVAL):
            window = slice(i - FRAME_INTERVAL - 1, i)
            if np.all(grasp[window] == wanted) and np.all(gripper[window] < 0):
                yield i, wanted
                break


def summarize(rows, score, threshold):
    values = np.asarray([r[score] for r in rows])
    labels = np.asarray([r["grasp"] for r in rows])
    pos, neg = values[labels], values[~labels]
    return dict(threshold=threshold, true_positive=int((pos >= threshold).sum()),
                positive=len(pos), false_positive=int((neg >= threshold).sum()), negative=len(neg),
                auc=float(((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--cnn-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "results"
    paths = [source / part / "summary.json" for part in (
        "vision-agent-collect-base/direct", "vision-agent-collect-v3/direct",
        "vision-agent-collect-v3/fixed")]
    cfg = json.loads((root / "config/dev_layouts.json").read_text())
    allowed = {(task, row["obj_episode_id"], row["env_seed"]) for task, rows in cfg["tasks"].items()
               for row in rows}
    episodes, videos = [], []
    for path in paths:
        current = load_episodes([path], allowed)
        episodes.extend(current)
        videos.extend(path.parent / Path(row["video"]).name for _, row, *_ in current)
    picks = [(episode, i, label) for episode, (key, _, _, gripper, grasp) in enumerate(episodes)
             if key[0] == TASKS[0] for i, label in select_frames(grasp, gripper)]
    print(f"T1 clips: {len(picks)}, grasped: {sum(p[-1] for p in picks)}, "
          f"layouts: {len({episodes[p[0]][0] for p in picks})}", flush=True)
    if args.inspect:
        return

    seed = 20261209
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    data, layout_keys, _ = make_dataset(episodes)
    folds = partition(episodes, seed)
    cnn_probs = {}
    for number, held_out in enumerate(folds, 1):
        train = np.array([i for i, key in enumerate(layout_keys) if key not in held_out])
        cnn, _, _ = fit(data, train, device, 12, seed + number)
        for episode, i, _ in picks:
            key, _, frames, gripper, _ = episodes[episode]
            if key in held_out:
                rgb, cmd = grasp_features(frames, gripper, i, key[0])
                with torch.inference_mode():
                    cnn_probs[episode, i] = cnn(torch.from_numpy(rgb)[None].to(device),
                                               torch.from_numpy(cmd)[None].to(device)).sigmoid().item()
    del cnn, data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.cnn_only:
        rows = [dict(layout=episodes[episode][0][1], step=i, grasp=label, cnn=cnn_probs[episode, i])
                for episode, i, label in picks]
        report = dict(cnn=summarize(rows, "cnn", 0.7), rows=rows)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return

    import av
    from PIL import Image
    from roboprogress import RoboProgress

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = RoboProgress.from_pretrained(str(args.model), base_model_id=str(args.processor),
                                         attn_implementation="sdpa", device=device)
    rows = []
    previous = None
    for episode, i, label in picks:
        key, row, frames, _, _ = episodes[episode]
        if episode != previous:
            video = videos[episode]
            with av.open(str(video)) as container:
                # The official model was evaluated on frames about 240 pixels high.
                full_rgb = [frame.to_image().resize((round(frame.width * 240 / frame.height), 240),
                                                    Image.Resampling.LANCZOS)
                            for frame in container.decode(video=0)]
            if len(full_rgb) != len(frames):
                raise ValueError(f"Frame count does not match labels: {video}")
            previous = episode
        clip = full_rgb[:i + 1]
        if not rows:
            model.predict("pick up the spoon", clip)  # warm up before timings
            torch.cuda.synchronize()
        before = perf_counter()
        output = model.predict("pick up the spoon", clip)
        torch.cuda.synchronize()
        rows.append(dict(model=row["model"], policy=row["policy"], layout=key[1],
                         image_size=list(full_rgb[0].size[::-1]), step=i, grasp=label,
                         cnn=cnn_probs[episode, i], roboprogress=float(output.success[-1]),
                         progress=float(output.progress[-1]), subtask=output.subtask[-1],
                         milliseconds=(perf_counter() - before) * 1000))
        print(json.dumps(rows[-1]), flush=True)

    milliseconds = [r["milliseconds"] for r in rows]
    report = dict(cnn=summarize(rows, "cnn", 0.7), roboprogress=summarize(rows, "roboprogress", 0.5),
                  median_ms=float(np.median(milliseconds)), p95_ms=float(np.percentile(milliseconds, 95)),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                  episodes=len({p[0] for p in picks}), rows=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
