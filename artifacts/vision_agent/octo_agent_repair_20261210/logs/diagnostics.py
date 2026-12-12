from collections import Counter
import json
from pathlib import Path
from statistics import mean

run = "octo-agent-repair-20261210"
out = Path("results") / run
old = "octo-agent-20261210"
tasks = {"T1":"widowx_spoon_on_towel","T2":"widowx_put_eggplant_in_basket"}
protected = (2, 6, 13, 18)

def load(label, policy, expected, schedule=None, history=None):
    path = Path("results") / label / policy / "summary.json"
    data = json.loads(path.read_text())
    summary = data["summary"]
    assert summary["episodes"] == summary["valid_episodes"] == expected and summary["invalid_episodes"] == 0, path
    if schedule is not None: assert summary["vision_schedule"] == schedule, path
    if history is not None: assert summary["octo_keep_history"] is history, path
    rows = {(r["task"],r["layout"],r["env_seed"]):r for r in data["episodes"]}
    assert len(rows) == expected and all(r["model_seed"] == r["env_seed"] for r in rows.values()), path
    return rows

groups = {
    "direct": load(f"{run}-direct", "direct", 20, history=False),
    "old-direct": load(f"{old}-direct", "direct", 20),
    "legacy-rp": load(f"{old}-vision-roboprogress", "vision-roboprogress", 20),
    "legacy-rb": load(f"{old}-vision-rynnbrain", "vision-rynnbrain", 20),
    "rp-no-timer": load(f"{run}-rp-no-timer", "vision-roboprogress",20,"no-timer",False),
    "rp-guarded": load(f"{run}-rp-guarded", "vision-roboprogress",20,"guarded",False),
    "rp-history": load(f"{run}-rp-history", "vision-roboprogress",20,"guarded",True),
    "rb-history": load(f"{run}-rb-history", "vision-rynnbrain",20,"guarded",True),
}
supplement = {
    "direct": load(f"{run}-supplement-direct", "direct",12,history=False),
    "rp-history": load(f"{run}-supplement-rp", "vision-roboprogress",12,"guarded",True),
}

def describe(r, baseline):
    paired = zip(r["stage_trace"], baseline["stage_trace"])
    first_change = None
    for a,b in paired:
        if a["instruction"] != b["instruction"]:
            first_change = a["step"] + 1
            break
        assert a["raw_action"] == b["raw_action"], (r["model"], r["task"], r["layout"],a["step"])
    trace = r["stage_trace"]
    changes = [e for e in r["agent_events"] if e["step"]>0 and e.get("changed",True)]
    def first(field): return next((s["step"]+1 for s in trace if s[field]),None)
    return dict(success=r["success"], steps=r["control_steps"], first_change=first_change,
                first_grasp=first("grasp_now_label"), sustained=first("continuous_grasp_label"),
                rollout_seconds=r["rollout_seconds"], vision_seconds=r["vision_seconds"],
                changes=[{**e,"step":e["step"]+1} for e in changes],
                video=r["video"])

def compare(group, num):
    direct = group["direct"]
    metrics = {}
    cases = {}
    for mode, rows in group.items():
        assert rows.keys() == direct.keys()
        metrics[mode]={}
        for task, taskname in tasks.items():
            keys = [k for k in direct if k[0] == taskname]
            assert len(keys)==num
            outputs = {key: describe(rows[key],direct[key]) for key in keys}
            def where(fn): return sorted(k[1] for k,r in outputs.items() if fn(r,direct[k]))
            metrics[mode][task]=dict(
                total=len(keys), success=where(lambda r,d:r["success"]),
                gains=where(lambda r,d:r["success"] and not d["success"]),
                losses=where(lambda r,d:d["success"] and not r["success"]),
                grasp=len(where(lambda r,d:r["first_grasp"] is not None)),
                sustained=len(where(lambda r,d:r["sustained"] is not None)),
                changed_layouts=where(lambda r,d:r["first_change"] is not None),
                avg_steps=round(mean(r["steps"] for r in outputs.values()),2),
                avg_time_s=round(mean(r["rollout_seconds"] for r in outputs.values()),3),
                avg_vision_s=round(mean(r["vision_seconds"] for r in outputs.values()),3),
                triggers=Counter(e["reason"] for r in outputs.values() for e in r["changes"] if e["skill"]!="full"),
            )
            cases.setdefault(task,{}).update({mode:{k[1]:r for k,r in outputs.items()}})
    return metrics,cases

formal,fcases=compare(groups,10)
sup,scases=compare(supplement,6)
assert all(fcases[t]["direct"][n]["steps"]==fcases[t]["old-direct"][n]["steps"]
           and fcases[t]["direct"][n]["success"]==fcases[t]["old-direct"][n]["success"] for t in tasks for n in fcases[t]["direct"])
assert set(formal["direct"]["T2"]["success"]) == set(protected)
repairs={m:{n:[fcases["T2"][m][n][k] for k in ("success","steps","first_change")] for n in protected}
         for m in ("rp-no-timer","rp-guarded","rp-history","rb-history")}
diagnostics=dict(formal=formal,supplement=sup,repairs=repairs,formal_cases=fcases,supplement_cases=scases)
(out/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
for name,suite in (("formal",formal),("supplement",sup)):
    print(name)
    for mode, rows in suite.items():
        print(mode, json.dumps(rows))
print("repair outcomes",json.dumps(repairs))
