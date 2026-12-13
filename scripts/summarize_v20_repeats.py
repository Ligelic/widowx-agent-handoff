"""Aggregate v20 fixed-layout repeated comparisons (standard library only)."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
import csv
import json

SEEDS = (0, 17, 42)
MODES = ("direct", "vision-roboprogress", "inner-monologue")
TASKS = {"widowx_spoon_on_towel": "T1", "widowx_put_eggplant_in_basket": "T2"}
LABELS = dict(zip(MODES, ("v20 直跑", "v20 + 自建 Agent", "v20 + 源码版 Agent")))
LAYOUTS = (0, 6, 8, 10, 12, 14, 16, 18, 20, 22)
KEYS = sorted((task, layout) for task in TASKS for layout in LAYOUTS)


def read_run(path, seed, mode):
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    s = data["summary"]
    assert s["policy"] == mode and s["model_seed"] == "greedy", path
    assert (s["image_size"], s["control_freq"], s["max_episode_steps"], s["reconfigure_each_episode"]) == (256, 5, 60, True), path
    rows = {}
    for r in data["episodes"]:
        k = (r["task"], r["layout"])
        assert k in KEYS and k not in rows and r["env_seed"] == seed, (path, k)
        rows[k] = r
    if sorted(rows) != KEYS:
        raise ValueError(f"{path}: expected all 20 layouts")
    return rows


def ok(row):
    return row is not None and not row["exception"]


def sequence(row):
    return [x["executed_action"] for x in row["stage_trace"]]


def comparison(left, right, keys):
    stats = Counter()
    flips = []
    for k in keys:
        a, b = left.get(k), right.get(k)
        if not (ok(a) and ok(b)):
            continue
        stats["available"] += 1
        state = a["initial_state_sha256"] == b["initial_state_sha256"]
        rgb = a["initial_rgb_sha256"] == b["initial_rgb_sha256"]
        matched = state and rgb
        stats["state_equal"] += state
        stats["rgb_equal"] += rgb
        stats["matched"] += matched
        stats["actions_equal"] += sequence(a) == sequence(b)
        stats["outcome_equal"] += a["success"] == b["success"]
        if a["success"] != b["success"]:
            code = "improved" if b["success"] else "regressed"
            stats[code] += matched
            flips.append(dict(task=TASKS[k[0]], layout=k[1], before_seed=a["env_seed"], after_seed=b["env_seed"],
                              direction=code, initial_match=matched, before=a["video"], after=b["video"]))
    return dict(counts={field: stats[field] for field in
                        ("available", "state_equal", "rgb_equal", "matched", "actions_equal", "outcome_equal",
                         "improved", "regressed")}, flips=flips)


def counts(rows):
    valid = [r for r in rows if ok(r)]
    return dict(rows=len(rows), valid=len(valid), successes=sum(r["success"] for r in valid),
                sustained_grasps=sum(any(s["continuous_grasp_label"] for s in r["stage_trace"]) for r in valid),
                plans=sum(r["agent_plans"] for r in valid),
                plans_with_alternative=sum(sum(len(e.get("candidates", [])) > 1 for e in r["agent_events"]) for r in valid),
                plan_parse_errors=sum(sum(bool(e.get("parse_error")) for e in r["agent_events"]) for r in valid),
                switches=sum(r["agent_switches"] for r in valid),
                switched_episodes=sum(r["agent_switches"] > 0 for r in valid),
                average_rollout_seconds=round(mean(r["rollout_seconds"] for r in valid), 3) if valid else None,
                average_steps=round(mean(r["control_steps"] for r in valid), 3) if valid else None,
                average_agent_seconds=round(mean(r["agent_seconds"] for r in valid), 3) if valid else None)


def ratio(row):
    return f'{row["successes"]}/{row["valid"]}' if row["valid"] else "—"


def summarize(root: Path, historical: Path | None):
    full = {(seed, mode): read_run(root / f"seed-{seed}" / mode / "summary.json", seed, mode)
            for seed in SEEDS for mode in MODES}
    data = dict(seeds=SEEDS, modes=MODES, conditions=[], within_round=[], across_seeds=[], historical_seed0={})
    fields = ("seed", "mode", "task", "layout", "success", "exception", "control_steps", "rollout_seconds",
              "agent_seconds", "agent_plans", "agent_switches", "initial_state_sha256", "initial_rgb_sha256", "video")
    csv_path = root / "repeats_episodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (seed, mode), rows in full.items():
            for _, r in sorted(rows.items()):
                writer.writerow({**{key: r[key] for key in fields[4:]}, "seed": seed, "mode": mode, "task": TASKS[r["task"]], "layout": r["layout"]})
    md = ["# v20：T1 / T2 三轮配对复测", "",
          "使用同一个 v20 合并权重。三轮保留 T1、T2 各 10 个显式布局，seed 分别为 0、17、42。",
          "每局重建场景；OpenVLA 使用贪心解码，最多执行 60 步。自建版用 RoboProgress 和 guarded 调度；源码适配版用 RynnBrain 1.1 2B 反馈和 Qwen2.5-1.5B-Instruct 规划。",
          "两种 Agent 的反馈与规划配置不同，比较结果反映整套方案的表现。", "",
          "| seed | 方案 | T1 | T2 | 合计 | 平均每局秒数 | 规划次数 | 切换技能的局数 |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for seed in (*SEEDS, "all"):
        for mode in MODES:
            rows = list(full[(seed, mode)].values()) if seed != "all" else [r for s in SEEDS for r in full[(s, mode)].values()]
            per_task = {t: counts([r for r in rows if r["task"] == k]) for k, t in TASKS.items()}
            c = counts(rows)
            data["conditions"].append(dict(seed=seed, mode=mode, per_task=per_task, **c))
            secs = c["average_rollout_seconds"] if c["valid"] else "—"
            md.append(f"| {seed} | {LABELS[mode]} | {ratio(per_task['T1'])} | {ratio(per_task['T2'])} | {ratio(c)} | {secs} | {c['plans']} | {c['switched_episodes']} |")
    md.extend(("", "### 同轮配对核对", "",
               "成败翻转仅统计初始状态和首帧哈希同时一致的配对局。JSON 记录对应布局与视频。", "",
               "| seed | 任务 | Agent | 初态和首帧一致 | 执行动作序列一致 | 失败转成功 | 成功转失败 |",
               "| --- | --- | --- | ---: | ---: | ---: | ---: |"))
    for seed in SEEDS:
        for mode in MODES[1:]:
            for task, label in TASKS.items():
                c = comparison(full[(seed, "direct")], full[(seed, mode)], [k for k in KEYS if k[0] == task])
                data["within_round"].append(dict(seed=seed, task=label, mode=mode, **c))
                d = c["counts"]
                md.append(f"| {seed} | {label} | {LABELS[mode]} | {d['matched']}/{d['available']} | {d['actions_equal']}/{d['available']} | {d['improved']} | {d['regressed']} |")
    md.extend(("", "### 更换 seed 是否改变同一布局的表现", "",
               "| 方案 | seed 对 | 初态一致 | 首帧一致 | 执行动作序列一致 | 成败一致 |",
               "| --- | --- | ---: | ---: | ---: | ---: |"))
    for mode in MODES:
        for a, b in combinations(SEEDS, 2):
            c = comparison(full[(a, mode)], full[(b, mode)], KEYS)
            data["across_seeds"].append(dict(mode=mode, seeds=(a, b), **c))
            d = c["counts"]
            md.append(f"| {LABELS[mode]} | {a} / {b} | " + " | ".join(f"{d[k]}/{d['available']}" for k in ("state_equal", "rgb_equal", "actions_equal", "outcome_equal")) + " |")
    if historical:
        for mode in MODES[:2]:
            prior = read_run(historical / mode / "summary.json", 0, mode)
            data["historical_seed0"][mode] = comparison(prior, full[(0, mode)], KEYS)
    total = sum(c["valid"] for c in data["conditions"] if c["seed"] != "all")
    if total < 180:
        md.extend(("", f"当前完成 {total}/180 局。"))
    else:
        md.extend(("", "三轮重复使用同一组布局，累计成功次数用于描述复测稳定性。"))
    (root / "repeats_summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (root / "repeats_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--historical", type=Path, help="Optional directory with prior seed 0 direct and RoboProgress summaries")
    args = parser.parse_args()
    summarize(args.batch, args.historical)
