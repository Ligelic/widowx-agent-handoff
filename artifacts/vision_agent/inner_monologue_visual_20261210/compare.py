"""Summarize paired Inner Monologue planner runs from the server project root."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import sys

batch = Path("results/inner-monologue-visual-20261210")
mode = sys.argv[1]
rows, details = [], []
tasks = {"widowx_spoon_on_towel": "T1", "widowx_put_eggplant_in_basket": "T2"}


def load(directory, policy):
    path = Path(f"results/{directory}/{policy}/summary.json")
    data = json.loads(path.read_text())
    flags = data["summary"]
    assert flags["reconfigure_each_episode"] and flags["model_seed"] == "greedy", path
    assert flags["control_freq"] == 5 and flags["max_episode_steps"] == 60, path
    episodes = data["episodes"]
    by_layout = {(ep["task"], ep["layout"], ep["env_seed"]): ep for ep in episodes}
    assert len(by_layout) == len(episodes) == 20, path
    assert all(not ep["exception"] for ep in episodes), path
    return by_layout


def analyze_plans(episode):
    return [event for event in episode["agent_events"] if event["reason"] == "closed_loop_replan"]


for weights in ("base", "v3"):
    old_batch = f"inner-monologue-20261210-{weights}"
    run = f"{batch.name}-{mode}-{weights}"
    direct = load(old_batch + "-direct", "direct")
    qwen = load(old_batch, "inner-monologue") if mode == "gpu" else load(run + "-qwen", "inner-monologue")
    compare = {
        "direct": direct, "qwen": qwen,
        "roboprogress": load(run + "-rp", "inner-monologue-roboprogress"),
        "rynnbrain": load(run + "-rb", "inner-monologue-rynnbrain"),
    }
    if mode != "gpu":
        compare["direct"] = direct = load(run + "-direct", "direct")
    for label, episodes in compare.items():
        assert episodes.keys() == direct.keys(), (weights, label)
        for key, ep in episodes.items():
            for field in ("initial_state_sha256", "initial_rgb_sha256"):
                assert ep[field] == direct[key][field], (weights, label, key, field)
        for task, abbreviation in tasks.items():
            cases = {key: ep for key, ep in episodes.items() if key[0] == task}
            assert len(cases) == 10
            plans = [p for ep in cases.values() for p in analyze_plans(ep)]
            choices = [p for p in plans if len(p["candidates"]) > 1]
            selected = Counter(p["skill"] for p in choices)
            raw = Counter(str((p.get("visual_decision") or {}).get("skill")) for p in choices)
            row = {
                "weights": weights, "strategy": label, "task": abbreviation,
                "successes": sum(ep["success"] for ep in cases.values()), "episodes": len(cases),
                "layouts": " ".join(str(ep["layout"]) for ep in cases.values() if ep["success"]),
                "vs_qwen_successes_added": sum(ep["success"] and not qwen[key]["success"] for key, ep in cases.items()),
                "vs_qwen_successes_lost": sum(not ep["success"] and qwen[key]["success"] for key, ep in cases.items()),
                "avg_steps": round(mean(ep["control_steps"] for ep in cases.values()), 2),
                "avg_rollout_seconds": round(mean(ep["rollout_seconds"] for ep in cases.values()), 2),
                "avg_vision_seconds": round(mean(ep["vision_seconds"] for ep in cases.values()), 2),
                "avg_planner_seconds": round(mean(ep["planner_seconds"] for ep in cases.values()), 2),
                "plans": len(plans), "choices": len(choices),
                "selected_full": selected["full"], "selected_grasp": selected["grasp"],
                "selected_place": selected["place"], "raw_grasp": raw["grasp"], "raw_place": raw["place"],
                "invalid_output_at_choices": sum((p.get("visual_decision") or {}).get("valid") is False for p in choices),
                "unavailable_proposal": sum(
                    d.get("skill") not in p["candidates"]
                    for p in plans if (d := p.get("visual_decision"))
                ),
            }
            rows.append(row)
            for key, ep in cases.items():
                if label == "direct":
                    continue
                details.append({
                    "weights": weights, "strategy": label, "task": abbreviation, "layout": key[1],
                    "success": ep["success"], "control_steps": ep["control_steps"],
                    "direct_success": direct[key]["success"], "qwen_success": qwen[key]["success"],
                    "first_grasp": next((s["step"] + 1 for s in ep["stage_trace"] if s["grasp_now_label"]), None),
                    "first_continuous_grasp": next((s["step"] + 1 for s in ep["stage_trace"] if s["continuous_grasp_label"]), None),
                    "plans": [dict(plan, holding_before=ep["stage_trace"][plan["step"] - 1]["grasp_now_label"]) for plan in analyze_plans(ep)],
                    "video": ep["video"],
                })

with (batch / f"{mode}-metrics.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(batch / f"{mode}-cases.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
