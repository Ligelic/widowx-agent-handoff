"""Compare planner outputs on saved observations from Qwen's closed-loop runs."""
import argparse
import json
from pathlib import Path
import re
import sys

root = Path.cwd()
sys.path.insert(0, str(root / "scripts"))
from evaluate_openvla_widowx import query_video
import mediapy as media
from evaluate_openvla_widowx import video_frame


def load_frames(path):
    return [video_frame(frame) for frame in media.read_video(path)]
from interpret_widowx.planner import LLMPlanner
from widowx_skill_agent import TASKS

args = argparse.ArgumentParser()
args.add_argument("planner", choices=("roboprogress", "rynnbrain"))
args.add_argument("port", type=int)
args = args.parse_args()
out = root / "results/inner-monologue-visual-20261210"
server = f"http://127.0.0.1:{args.port}/"
records = []
for weights in ("base", "v3"):
    run = root / f"results/inner-monologue-20261210-{weights}/inner-monologue/summary.json"
    for episode in json.loads(run.read_text())["episodes"]:
        events = [event for event in episode["agent_events"] if event["reason"] == "closed_loop_replan"]
        if not any(len(event["candidates"]) > 1 for event in events):
            continue
        task = episode["task"]
        actor, goal = TASKS[task]
        planner = LLMPlanner(None, actor, goal)
        frames = load_frames(episode["video"])
        past = []
        for index, event in enumerate(events):
            scene = event["scene"]
            current_skill = re.search(r"Previous skill: (\w+)", scene)[1]
            if index:
                action = {"full": "full()", "grasp": "pick()", "place": "place()"}[current_skill]
                status = re.search(r"Current grasp: (\w+)", scene)[1]
                status = "held" if status == "holding" else status
                past.append(f"{action}: current grasp={status}")
            if len(event["candidates"]) < 2:
                continue
            step = event["step"]
            prompt = planner._prepare_planning_prompt(dict(entities=[actor, goal], scene=scene),
                                                      episode["instruction"], False,
                                                      completed_actions=past[-5:])
            context = dict(current_skill=current_skill, candidates=event["candidates"], prompt=prompt,
                           close_run=int(re.search(r"Closed commands in a row: (\d+)", scene)[1]),
                           stall_run=int(re.search(r"Small commands in a row: (\d+)", scene)[1]))
            result = query_video(server, frames[step - 7:step + 1], task, visual_plan=context)
            executed = result["skill"] if result["skill"] in event["candidates"] else "full"
            records.append(dict(weights=weights, task=task, layout=episode["layout"], step=step,
                                candidates=event["candidates"], qwen=event["skill"], choice=executed,
                                holding=episode["stage_trace"][step - 1]["grasp_now_label"], response=result))
            print(json.dumps(records[-1]), flush=True)
assert len(records) == 29
(out / f"replay-{args.planner}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
