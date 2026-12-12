"""Four-fold layout validation and a final fit using only development rollouts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from grasp_features import FRAME_INTERVAL, TASKS, grasp_features
from grasp_model import GraspModel


def load_episodes(paths, allowed):
    episodes = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["episodes"]:
            key = (row["task"], row["layout"], row["env_seed"])
            if key not in allowed or row["exception"]:
                raise ValueError(f"Not an eligible development rollout: {path}, {key}")
            with np.load(path.parent / Path(row["video"]).with_suffix(".npz").name) as arrays:
                frames, gripper, grasp = (arrays[k] for k in ("frames", "gripper", "grasp"))
            if len(frames) != len(grasp) + 1 or len(gripper) != len(grasp):
                raise ValueError(f"Misaligned camera and labels: {row['video']}")
            episodes.append((key[:2], row, frames, gripper, grasp))
    return episodes


def describe(episodes):
    counts = {}
    positive_layouts = {task: set() for task in TASKS}
    for (task, layout), row, _, gripper, grasp in episodes:
        key = "/".join((row["model"], row["policy"], task))
        count = counts.setdefault(key, Counter())
        count.update(episodes=1, successes=int(row["success"]), frames=len(grasp),
                     positive_frames=int(grasp.sum()), empty_closed_frames=int(((gripper < 0) & ~grasp).sum()))
        if grasp.any():
            positive_layouts[task].add(layout)
    return {
        "sources": counts,
        "positive_layouts": {task: sorted(layouts) for task, layouts in positive_layouts.items()},
    }


def make_dataset(episodes):
    rgb, commands, labels, layouts, indices = [], [], [], [], []
    for key, _, frames, gripper, grasp in episodes:
        for i, label in enumerate(grasp, start=1):
            image, command = grasp_features(frames, gripper, i, key[0])
            rgb.append(image)
            commands.append(command)
            labels.append(label)
            layouts.append(key)
            indices.append(i)
    data = TensorDataset(torch.from_numpy(np.stack(rgb)), torch.from_numpy(np.stack(commands)),
                         torch.tensor(np.array(labels), dtype=torch.float32))
    return data, layouts, np.array(indices)


def partition(episodes, seed):
    # Balance positive layouts for each task and keep every policy's matching layout together.
    rng = np.random.default_rng(seed)
    positive = Counter()
    for key, _, _, _, grasp in episodes:
        positive[key] += int(grasp.sum())
    folds = [set() for _ in range(4)]
    for task in TASKS:
        keys = [key for key in positive if key[0] == task]
        rng.shuffle(keys)
        for number, key in enumerate(sorted(keys, key=positive.get, reverse=True)):
            folds[number % len(folds)].add(key)
    return folds


def fit(data, indices, device, epochs, seed):
    torch.manual_seed(seed)
    model = GraspModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    positives = data.tensors[2][indices].sum().item()
    weight = max(1, min(8, ((len(indices) - positives) / max(1, positives)) ** 0.5))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    batches = DataLoader(torch.utils.data.Subset(data, indices.tolist()), batch_size=64, shuffle=True)
    history = []
    for _ in range(epochs):
        total = 0.0
        for rgb, commands, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(rgb.to(device), commands.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        history.append(round(total / len(indices), 6))
    return model.eval(), history, weight


def validation_metrics(model, data, indices, device):
    batches = DataLoader(torch.utils.data.Subset(data, indices.tolist()), batch_size=128)
    probs = []
    with torch.inference_mode():
        for rgb, commands, _ in batches:
            probs.extend(model(rgb.to(device), commands.to(device)).sigmoid().cpu().tolist())
    target = data.tensors[2][indices].numpy().astype(bool)
    closed = data.tensors[1][indices, 3].numpy() < 0
    probs = np.array(probs)
    return {
        "frames": len(target), "positive": int(target.sum()),
        "positive_high": int((target & (probs >= 0.7)).sum()),
        "negative": int((~target).sum()), "negative_low": int((~target & (probs <= 0.3)).sum()),
        "negative_high": int((~target & (probs >= 0.7)).sum()),
        "empty_closed": int((~target & closed).sum()),
        "empty_closed_high": int((~target & closed & (probs >= 0.7)).sum()),
        "uncertain": int(((probs > 0.3) & (probs < 0.7)).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/dev_layouts.json").read_text())
    allowed = {(task, row["obj_episode_id"], row["env_seed"])
               for task, rows in config["tasks"].items() for row in rows}
    episodes = load_episodes(args.summaries, allowed)
    report = describe(episodes)
    print(json.dumps(report, indent=2), flush=True)
    if args.inspect:
        return

    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    data, layouts, frame_indices = make_dataset(episodes)
    records = []
    for number, held_out in enumerate(partition(episodes, args.seed), start=1):
        train = np.array([i for i, key in enumerate(layouts) if key not in held_out], dtype=int)
        model, losses, weight = fit(data, train, device, args.epochs, args.seed + number)
        by_task = {}
        for task in TASKS:
            indices = np.array([i for i, key in enumerate(layouts) if key[0] == task and key in held_out
                                and frame_indices[i] % FRAME_INTERVAL == 0], dtype=int)
            by_task[task] = validation_metrics(model, data, indices, device)
        records.append(dict(fold=number, held_out=sorted(held_out), train_frames=len(train),
                            train_loss=losses, positive_weight=weight, validation=by_task))
        print(json.dumps(records[-1]), flush=True)

    model, losses, weight = fit(data, np.arange(len(data)), device, args.epochs, args.seed)
    torch.save(model.cpu().state_dict(), args.output_dir / "grasp_model.pt")
    report.update(epochs=args.epochs, seed=args.seed, train_frames=len(data),
                  train_loss=losses, positive_weight=weight, folds=records,
                  parameters=sum(param.numel() for param in model.parameters()))
    (args.output_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
