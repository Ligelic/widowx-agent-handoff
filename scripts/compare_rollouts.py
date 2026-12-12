"""Compare successful rollouts and execution cost on matched tasks and layouts."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import itertools
import json
from pathlib import Path
from statistics import mean


def load_condition(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data["summary"]
    config = Path(__file__).resolve().parents[1] / summary["eval_config"]
    settings = (config.resolve(), *(summary[key] for key in ("image_size", "control_freq", "max_episode_steps", "model_seed")),
                summary.get("reconfigure_each_episode", False))
    records = {}
    for row in data["episodes"]:
        if row["exception"]:
            raise ValueError(f"{path} has invalid episodes; rerun before comparison")
        key = (row["task"], row["layout"], row["env_seed"])
        if key in records:
            raise ValueError(f"Duplicate episode: {key}")
        records[key] = row
    return {"name": f"{summary['model']}/{summary['policy']}", "settings": settings, "rows": records}


def average(rows, field):
    return round(mean(r[field] for r in rows), 4) if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    conditions = [load_condition(path) for path in args.summary]
    shared = conditions[0]["rows"].keys()
    settings = conditions[0]["settings"]
    for other in conditions[1:]:
        if other["rows"].keys() != shared or other["settings"] != settings:
            raise ValueError(f"Different layouts or execution settings: {other['name']}")
        if settings[-1]:
            fields = ("initial_state_sha256", "initial_rgb_sha256")
            for key in shared:
                if any(conditions[0]["rows"][key][field] != other["rows"][key][field] for field in fields):
                    raise ValueError(f"Different initial state or camera frame: {other['name']}, {key}")
    tasks = sorted({key[0] for key in shared})
    metrics = []
    comparisons = []
    decisions = []
    for task in tasks:
        keys = sorted(key for key in shared if key[0] == task)
        for condition in conditions:
            rows = [condition["rows"][key] for key in keys]
            successful = [r for r in rows if r["success"]]
            sustained = [r for r in rows if any(s["continuous_grasp_label"] for s in r["stage_trace"])]
            action_count = sum(r["control_steps"] for r in rows)
            choices = [e for r in rows for e in r["agent_events"] if len(e.get("candidates", [])) > 1]
            place_switches = [
                r["stage_trace"][event["step"] - 1]["grasp_now_label"]
                for r in rows for event in r["agent_events"]
                if event["skill"] == "place" and event.get("changed", True) and event["step"] > 0
            ]
            feedback = [
                (current["grasp_probability"], previous["grasp_now_label"], previous["executed_action"][-1] < 0)
                for r in rows for previous, current in zip(r["stage_trace"], r["stage_trace"][1:])
                if current.get("grasp_probability") is not None
            ]
            if choices:
                decisions.append(dict(
                    condition=condition["name"], task=task, choices=len(choices),
                    skills=dict(Counter(e["skill"] for e in choices)),
                    triggers=dict(Counter(e["reason"] for e in choices)),
                ))
            metrics.append(dict(
                condition=condition["name"], task=task, episodes=len(rows),
                successes=len(successful), success_rate=len(successful) / len(rows),
                grasp_episodes=sum(any(s["grasp_now_label"] for s in r["stage_trace"]) for r in rows),
                sustained_grasp_episodes=len(sustained),
                successes_after_sustained_grasp=sum(r["success"] for r in sustained),
                place_switches=len(place_switches),
                place_switches_with_grasp=sum(place_switches),
                avg_steps=average(rows, "control_steps"), avg_success_steps=average(successful, "control_steps"),
                avg_rollout_seconds=average(rows, "rollout_seconds"),
                avg_action_request_ms=round(sum(r["inference_seconds"] for r in rows) * 1000 / action_count, 2),
                avg_agent_seconds=average(rows, "agent_seconds"), avg_retries=average(rows, "agent_retries"),
                avg_vision_seconds=round(mean(r.get("vision_seconds", 0) for r in rows), 4),
                avg_planner_seconds=round(mean(r.get("planner_seconds", 0) for r in rows), 4),
                avg_qwen_call_ms=round(1000 * sum(r["planner_seconds"] for r in rows) / len(choices), 2)
                if choices and rows[0]["policy"] == "vision-llm" else None,
                avg_plans=round(mean(r.get("agent_plans", 0) for r in rows), 2),
                feedback_samples=len(feedback),
                empty_closed_feedback=sum(not label and closed for _, label, closed in feedback),
                false_high_empty_closed=sum(p >= 0.7 and not label and closed for p, label, closed in feedback),
            ))
        for reference, candidate in itertools.combinations(conditions, 2):
            flipped = []
            for key in keys:
                ref, alt = reference["rows"][key], candidate["rows"][key]
                if ref["success"] != alt["success"]:
                    flipped.append(dict(layout=key[1], env_seed=key[2], improved=alt["success"],
                                        before=ref["video"], after=alt["video"]))
            comparisons.append(dict(
                task=task, reference=reference["name"], candidate=candidate["name"],
                improved=sum(r["improved"] for r in flipped), regressed=sum(not r["improved"] for r in flipped),
                changed_layouts=flipped,
            ))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    (args.output_dir / "paired_cases.json").write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    scores = {c["name"]: 100 * mean(m["success_rate"] for m in metrics if m["condition"] == c["name"])
              for c in conditions}
    (args.output_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
