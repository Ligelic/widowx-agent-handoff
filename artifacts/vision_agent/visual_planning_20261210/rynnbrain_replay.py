"""Replay the RynnBrain planning prompt on clips from successful direct rollouts."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_rynnbrain_formal import load_frames, sample_indices
from serve_video_feedback import load_predictor

estimate = load_predictor("rynnbrain")
records = []
task = "widowx_put_eggplant_in_basket"
base = ROOT / "results/openvla-agent-repair-20261210"
for model, layout, steps in (("base", 6, (10, 40, 55)), ("v3", 1, (10, 30, 38))):
    data = json.loads((Path(f"{base}-{model}-direct/direct") / "summary.json").read_text())
    ep = next(e for e in data["episodes"] if e["task"] == task and e["layout"] == layout)
    frames = load_frames(ep["video"])
    for step in steps:
        clip = frames[:step+1][-16:]
        indices = sample_indices(len(clip))
        video = np.stack([clip[i] for i in indices])
        trace = ep["stage_trace"][step-1]
        judge = estimate(task, video, indices, len(clip))
        plan = estimate(task, video, indices, len(clip), visual_plan={"current_skill": "full"})
        records.append(dict(backend=model, layout=layout, frames_seen=step+1,
                            control_steps=step, grasp=trace["grasp_now_label"], success=trace["success"],
                            holding_answer=judge["response"], plan_answer=plan["response"]))
out = Path("results/visual-planning-20261210/rynnbrain_replay.json")
out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print(out.read_text())
