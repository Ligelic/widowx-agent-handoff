"""Materialize a reproducible Bridge pilot subset from staged official TFRecord shards."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from bridge_skill_data import grasp_window, instruction_group


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "downloads"
OUTPUT = ROOT / "data/bridge_pilot"
CHOICES = {
    "train": [704, 859, 514, 409, 285, 606],
    "val": [2, 87, 108],
}


def main() -> None:
    tf.config.set_visible_devices([], "GPU")
    info = json.loads((SOURCE / "bridge_dataset_info.json").read_text())
    manifest = json.loads((ROOT / "artifacts/data_report/subset_manifest.json").read_text())
    dest = OUTPUT / "bridge_dataset/1.0.0"
    dest.mkdir(parents=True, exist_ok=True)
    planned = {}
    for split in info["splits"]:
        name = split["name"]
        if name not in CHOICES:
            continue
        by_index = {row["remote_index"]: row for row in manifest["splits"][name]}
        rows = [by_index[index] for index in sorted(CHOICES[name])]
        lengths = split["shardLengths"]
        for position, row in enumerate(rows):
            source = SOURCE / "bridge" / row["remote_name"]
            if source.stat().st_size != row["bytes"]:
                raise ValueError(f"Incomplete Bridge shard: {source}")
            local_name = f"bridge_dataset-{name}.tfrecord-{position:05d}-of-{len(rows):05d}"
            target = dest / local_name
            if target.exists() and not target.samefile(source):
                raise FileExistsError(target)
            if not target.exists():
                os.link(source, target)
            row["pilot_name"] = local_name
        split["shardLengths"] = [lengths[row["remote_index"]] for row in rows]
        split["numBytes"] = str(sum(row["bytes"] for row in rows))
        planned[name] = rows
    if set(planned) != set(CHOICES):
        raise ValueError("Missing split in Bridge metadata")
    info["splits"] = [item for item in info["splits"] if item["name"] in planned]
    (dest / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (dest / "features.json").write_bytes((SOURCE / "bridge_features.json").read_bytes())
    (OUTPUT / "manifest.json").write_text(
        json.dumps({"source": manifest["source"], "splits": planned}, indent=2), encoding="utf-8"
    )
    builder = tfds.builder_from_directory(str(dest))
    keywords = ("spoon", "towel", "eggplant", "basket")
    for split in CHOICES:
        fields = ("episode_index", "instruction", "group", "steps", "grasp_proxy_step", "release_step")
        total = 0
        with (OUTPUT / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            dataset = builder.as_dataset(split=split, shuffle_files=False)
            for index, episode in enumerate(tfds.as_numpy(dataset)):
                steps = list(episode["steps"])
                if not steps:
                    continue
                instruction = bytes(np.asarray(steps[0]["language_instruction"]).item()).decode("utf-8").lower()
                if not any(keyword in instruction for keyword in keywords):
                    continue
                window = grasp_window([step["action"] for step in steps])
                writer.writerow(dict(
                    episode_index=index, instruction=instruction, group=instruction_group(instruction),
                    steps=len(steps), grasp_proxy_step=window[0] if window else "",
                    release_step=window[1] if window else "",
                ))
                total += 1
        if not total:
            raise RuntimeError(f"No qualifying trajectories in {split}")
        print(f"{split}: wrote {total} qualifying trajectories in {len(planned[split])} shards", flush=True)


if __name__ == "__main__":
    main()
