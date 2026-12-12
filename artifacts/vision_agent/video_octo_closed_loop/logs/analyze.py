from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import subprocess

run = "octo-agent-20261210"
modes = ("direct", "vision-roboprogress", "vision-rynnbrain")
out = Path(f"results/{run}")
comparison = out / "comparison"

def load(label, mode):
    base = Path(f"results/{label}-{mode}/{mode}")
    data = json.loads((base / "summary.json").read_text())
    assert data["summary"]["valid_episodes"] == data["summary"]["episodes"] == 20
    rows = {(r["task"], r["layout"], r["env_seed"]): r for r in data["episodes"]}
    assert sorted(Counter(k[0] for k in rows).values()) == [10, 10]
    assert all(r["control_steps"] > 0 and not r["exception"] for r in rows.values())
    return rows

rows = {m: load(run, m) for m in modes}
base = load("video-agent-base-20261210", "direct")
key_image = ("initial_state_sha256", "initial_rgb_sha256")
assert base.keys() == rows["direct"].keys()
cross_model_initial_match = all(all(base[k][f] == row[f] for f in key_image)
                                for k, row in rows["direct"].items())
assert all(r["model_seed"] == r["env_seed"] for g in rows.values() for r in g.values())

def triage(r):
    trace = r["stage_trace"]
    first = lambda field: next((s["step"] for s in trace if s[field]), None)
    return dict(success=r["success"], control_steps=r["control_steps"],
                first_grasp=first("grasp_now_label"),
                first_sustained_grasp=first("continuous_grasp_label"),
                stage_changes=[dict(step=e["step"], skill=e["skill"], reason=e["reason"],
                                    grasp_before=trace[e["step"]-1]["grasp_now_label"])
                               for e in r["agent_events"] if e["step"] and e.get("changed", True)],
                rollout_seconds=r["rollout_seconds"], video=r["video"])

metrics = []
cases = []
for task in sorted({k[0] for k in base}):
    keys = sorted(k for k in base if k[0] == task)
    for m in modes:
        group = [rows[m][k] for k in keys]
        rt = lambda g: median(s["action_request_seconds"] for r in g for s in r["stage_trace"])
        feedback = [(s["video_feedback"]["score"], r["stage_trace"][i-1]["grasp_now_label"])
                    for r in group for i,s in enumerate(r["stage_trace"])
                    if i and s.get("video_feedback") and s["video_feedback"].get("source") != "open_command"]
        holds = [any(s["continuous_grasp_label"] for s in r["stage_trace"]) for r in group]
        stats = dict(task=task, mode=m,
                     completes=sum(r["success"] for r in group),
                     grasp=sum(any(s["grasp_now_label"] for s in r["stage_trace"]) for r in group),
                     sustained=sum(holds),
                     held_failed=sum(h and not r["success"] for h,r in zip(holds,group)),
                     feedback_calls=len(feedback),
                     false_high=sum(score >= .7 and not grasp for score,grasp in feedback),
                     true_high=sum(score >= .7 and grasp for score,grasp in feedback),
                     median_action_ms=round(1000*rt(group),2),
                     mean_vision_s=round(mean(r["vision_seconds"] for r in group),3),
                     task_first_episode_s=group[min(range(len(group)),key=lambda i: group[i]["episode"])]["rollout_seconds"])
        metrics.append(stats)
        print(json.dumps(stats),flush=True)
    for key in keys:
        trio = [rows[m][key] for m in modes]
        trial = [triage(r) for r in trio]
        before_switch = []
        for agent in trio[1:]:
            for ref, yours in zip(trio[0]["stage_trace"], agent["stage_trace"]):
                if ref["instruction"] != yours["instruction"]:
                    break
                before_switch.append(max(abs(x-y) for x,y in zip(ref["raw_action"],yours["raw_action"])))
        case = dict(task=task, layout=key[1], env_seed=key[2],
                    max_raw_action_delta_before_switch=max(before_switch,default=0),
                    outcomes={m:a for m,a in zip(modes,trial)})
        cases.append(case)
        if len({r["success"] for r in trio})>1:
            print(json.dumps({k:v for k,v in case.items() if k!="outcomes"}),[r["success"] for r in trio],flush=True)
max_action_delta = max(c["max_raw_action_delta_before_switch"] for c in cases)
print("OpenVLA initial parity:", cross_model_initial_match, "pre-switch max action delta:", max_action_delta)
(comparison / "task_diagnostics.json").write_text(json.dumps(dict(
    cross_model_initial_match=cross_model_initial_match, max_pre_switch_delta=max_action_delta,
    metrics=metrics, cases=cases),indent=2)+"\n")

# Prefer layouts with different task outcomes, then layouts with different grasp outcomes.
clips = out / "cases"
clips.mkdir(exist_ok=True)
titles = ("Octo direct", "Octo + RoboProgress Agent", "Octo + RynnBrain Agent")
for code, task in (("T1","widowx_spoon_on_towel"), ("T2","widowx_put_eggplant_in_basket")):
    def changed(case):
        ref, a, b = (case["outcomes"][m] for m in modes)
        return (
            sum(s["success"] != ref["success"] for s in (a,b)),
            sum((s["first_sustained_grasp"] is None) != (ref["first_sustained_grasp"] is None) for s in (a,b)),
            sum((s["first_grasp"] is None) != (ref["first_grasp"] is None) for s in (a,b)),
        )
    case = max((r for r in cases if r["task"]==task),key=changed)
    layout = case["layout"]
    path = clips / f"octo_{code}_layout{layout}_three_way.mp4"
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-filter_complex_threads","1","-y"]
    filters = []
    for i, (m,title) in enumerate(zip(modes,titles)):
        row = case["outcomes"][m]
        cmd.extend(("-i",row["video"]))
        label = title + (" (success)" if row["success"] else " (failed)")
        filters.append(
            f"[{i}:v]scale=384:-2,setsar=1,pad=iw:ih+32:0:32:black,"
            f"drawtext=text='{label}':fontcolor=white:fontsize=17:x=(w-tw)/2:y=6,"
            f"tpad=stop_duration={(60-row['control_steps'])/5}:stop_mode=clone[v{i}]"
        )
    cmd.extend(("-filter_complex",";".join(filters)+";[v0][v1][v2]hstack=inputs=3[out]",
                "-map","[out]","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(path)))
    subprocess.run(cmd,check=True)
    print(code, "layout", layout, str(path), flush=True)
