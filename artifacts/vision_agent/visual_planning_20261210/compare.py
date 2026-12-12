"""Compare the model planning runs against the matched direct and rule baselines."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path.cwd()
BATCH = "visual-planning-20261210"
OUT = ROOT / "results" / BATCH
REPAIR = "openvla-agent-repair-20261210"
OCTO = "octo-agent-repair-20261210"
MODES = {"rp": "vision-roboprogress", "rb": "vision-rynnbrain"}
TASKS = {"widowx_spoon_on_towel": "T1", "widowx_put_eggplant_in_basket": "T2"}


def summary(run, mode):
    return ROOT / "results" / run / mode / "summary.json"


def load(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {(ep["task"], ep["layout"], ep["env_seed"]): ep for ep in payload["episodes"]}
    assert len(payload["episodes"]) == len(rows) == 20, path
    assert Counter(key[0] for key in rows) == {task: 10 for task in TASKS}, path
    assert all(not row["exception"] for row in rows.values()), path
    return rows


def decisions(row):
    records = []
    for entry in row["agent_events"]:
        if entry["reason"] != "visual_plan":
            continue
        step = entry["step"]
        trace = row["stage_trace"]
        result = trace[step]["video_feedback"]
        assert result["skill"] == entry["skill"] == trace[step]["skill"]
        records.append({
            "step": step, "previous_skill": entry["current_skill"], "skill": entry["skill"],
            "changed": entry["changed"], "holding_before": trace[step - 1]["grasp_now_label"],
            "continuous_before": trace[step - 1]["continuous_grasp_label"],
            "close_run": entry["close_run"], "stall_run": entry["stall_run"], "model": result,
        })
    return records


def episode_record(row):
    trace = row["stage_trace"]
    return {
        "success": row["success"], "steps": row["control_steps"],
        "first_grasp": next((s["step"] + 1 for s in trace if s["grasp_now_label"]), None),
        "first_continuous_grasp": next((s["step"] + 1 for s in trace if s["continuous_grasp_label"]), None),
        "events": row["agent_events"],
        "decisions": decisions(row), "video": row["video"],
    }


all_metrics = []
all_rows = []
for backend in ("base", "v3", "octo"):
    runs = {"direct": summary(f"{REPAIR if backend != 'octo' else OCTO}-{backend + '-direct' if backend != 'octo' else 'direct'}", "direct")}
    for model, mode in MODES.items():
        rule_name = f"{REPAIR}-{backend}-{model}" if backend != "octo" else f"{OCTO}-{model}-history"
        runs[f"{model}-rule"] = summary(rule_name, mode)
        runs[f"{model}-plan"] = summary(f"{BATCH}-{backend}-{model}", mode)
    dest = OUT / "comparison" / backend
    subprocess.run([sys.executable, "scripts/compare_rollouts.py", *map(str, runs.values()),
                    "--output-dir", str(dest)], check=True)
    trajectories = {name: load(path) for name, path in runs.items()}
    for name, rows in trajectories.items():
        source = "roboprogress" if name.startswith("rp") else "rynnbrain"
        for task in TASKS:
            cohort = [row for key, row in rows.items() if key[0] == task]
            choices = [decision for row in cohort for decision in decisions(row)]
            if name.endswith("-plan"):
                assert choices and all(c["model"]["source"] == source for c in choices)
                assert sum(row["agent_plans"] for row in cohort) == len(choices)
            changes = [d for d in choices if d["changed"]]
            all_metrics.append({
                "backend": backend, "strategy": name, "task": TASKS[task],
                "successes": sum(r["success"] for r in cohort), "episodes": len(cohort),
                "success_layouts": " ".join(str(r["layout"]) for r in cohort if r["success"]),
                "avg_steps": round(mean(r["control_steps"] for r in cohort), 2),
                "avg_rollout_seconds": round(mean(r["rollout_seconds"] for r in cohort), 3),
                "avg_feedback_seconds": round(mean(r["vision_seconds"] + r["planner_seconds"] for r in cohort), 3),
                "switching_episodes": sum(any(d["changed"] for d in decisions(r)) if name.endswith("-plan")
                                          else bool(r["agent_switches"]) for r in cohort),
                "planning_calls": len(choices), "selected_full": sum(d["skill"] == "full" for d in choices),
                "selected_grasp": sum(d["skill"] == "grasp" for d in choices),
                "selected_place": sum(d["skill"] == "place" for d in choices),
                "invalid": sum(not d["model"].get("valid", True) for d in choices),
                "grasp_switches": sum(d["skill"] == "grasp" for d in changes),
                "grasp_switches_while_holding": sum(d["skill"] == "grasp" and d["holding_before"] for d in changes),
                "place_switches": sum(d["skill"] == "place" for d in changes),
                "place_switches_with_grasp": sum(d["skill"] == "place" and d["holding_before"] for d in changes),
            })
    for key in sorted(trajectories["direct"]):
        record = dict(backend=backend, task=TASKS[key[0]], layout=key[1], env_seed=key[2])
        record["strategies"] = {name: episode_record(rows[key]) for name, rows in trajectories.items()}
        for name in ("rp-plan", "rb-plan"):
            baseline = trajectories["direct"][key]["stage_trace"]
            current = trajectories[name][key]["stage_trace"]
            record["strategies"][name]["first_action_difference"] = next(
                (a["step"] for a, b in zip(current, baseline) if a["executed_action"] != b["executed_action"]), None)
        all_rows.append(record)

with (OUT / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(all_metrics[0]))
    writer.writeheader()
    writer.writerows(all_metrics)
(OUT / "cases.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
