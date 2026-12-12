"""Register visual planning backends for the InterPreT WidowX adapter."""
from pathlib import Path
import sys

root = Path("scripts")
original = {name: (root / name).read_text(encoding="utf-8") for name in (
    "widowx_inner_monologue.py", "evaluate_openvla_widowx.py", "serve_video_feedback.py",
    "evaluate_rynnbrain_formal.py", "run_eval.sh",
)}
edits = original.copy()


def replace(name, old, new):
    assert edits[name].count(old) == 1, (name, old)
    edits[name] = edits[name].replace(old, new)


name = "widowx_inner_monologue.py"
replace(name, "import time", "import json\nimport time")
replace(name, "def __init__(self, task, total_steps, request_video, request_plan):",
        "def __init__(self, task, total_steps, request_video, request_plan, request_visual_plan=None):")
replace(name, "        self.request_plan = request_plan",
        "        self.request_plan = request_plan\n        self.request_visual_plan = request_visual_plan")
replace(name, "        self.raw_plan = self.request_plan(prompt, self.allowed_plans)",
        '''        if self.request_visual_plan is None:
            self.raw_plan = self.request_plan(prompt, self.allowed_plans)
        else:
            self.visual_decision = self.request_visual_plan(
                self.plan_frames, self.task, {**self.plan_context, "prompt": prompt}
            )
            skill = self.visual_decision["skill"]
            action = {"grasp": "pick()", "place": "place()"}.get(skill, "full()")
            allowed = [plan for plan in self.allowed_plans if plan[0] == action]
            self.raw_plan = json.dumps({"Plan": allowed[0] if allowed else ["full()"]})''')
replace(name, "        observation = dict(entities=[self.actor, self.goal], scene=scene)",
        '''        self.visual_decision = None
        if self.request_visual_plan is not None:
            self.plan_frames = frames[-8:]
            self.plan_context = dict(
                current_skill=old, close_run=self.close_run, stall_run=self.stall_run,
                candidates=["full"] + (["grasp"] if may_pick else []) + (["place"] if may_place else []),
            )
        observation = dict(entities=[self.actor, self.goal], scene=scene)''')
replace(name, "                                grasp_score=self.probability, feedback=feedback))",
        '''                                grasp_score=self.probability, feedback=feedback,
                                **({"visual_decision": self.visual_decision}
                                   if self.request_visual_plan is not None else {})))''')

name = "evaluate_openvla_widowx.py"
replace(name, 'INNER_MONOLOGUE = "inner-monologue"',
        '''INNER_MONOLOGUE = "inner-monologue"
INNER_VISUAL_POLICIES = ("inner-monologue-roboprogress", "inner-monologue-rynnbrain")
INNER_POLICIES = (INNER_MONOLOGUE, *INNER_VISUAL_POLICIES)''')
replace(name, '    parser.add_argument("--video-server")',
        '    parser.add_argument("--video-server")\n    parser.add_argument("--visual-planner-server")')
replace(name, '"recover", INNER_MONOLOGUE, *VISION_POLICIES',
        '"recover", *INNER_POLICIES, *VISION_POLICIES')
replace(name, '    vision_schedule: str = "legacy",',
        '    vision_schedule: str = "legacy",\n    visual_planner_server: str | None = None,')
replace(name, "    use_inner = policy == INNER_MONOLOGUE", "    use_inner = policy in INNER_POLICIES")
replace(name, '''        agent = InnerMonologueAgent(
            task, max_steps,''',
        '''        def visual_plan(frames, task, context):
            return query_video(visual_planner_server, frames, task, visual_plan=context)

        agent = InnerMonologueAgent(
            task, max_steps,''')
replace(name, '''            lambda prompt, plans: query_service(video_server, "plan", {"prompt": prompt, "plans": plans})["answer"],
        )''',
        '''            lambda prompt, plans: query_service(video_server, "plan", {"prompt": prompt, "plans": plans})["answer"],
            request_visual_plan=visual_plan if policy in INNER_VISUAL_POLICIES else None,
        )''')
replace(name, "args.policy == INNER_MONOLOGUE", "args.policy in INNER_POLICIES")
replace(name, '''    if args.vision_schedule != "legacy"''',
        '''    if args.policy in INNER_VISUAL_POLICIES and not args.visual_planner_server:
        raise SystemExit("--visual-planner-server is required for Inner Monologue visual planning")
    if args.vision_schedule != "legacy"''')
replace(name, "                args.vision_schedule,", "                args.vision_schedule,\n                args.visual_planner_server,")

name = "serve_video_feedback.py"
replace(name, "def load_predictor(name):", 'def load_predictor(name, device="cuda:0"):')
replace(name, 'attn_implementation="sdpa", device="cuda:0",', 'attn_implementation="sdpa", device=device,')
replace(name, '''        ).eval().to("cuda")''', '''        ).eval().to(device)''')
replace(name, '''                return rynnbrain_plan(predict, processor, model, task, video, indices, length, visual_plan)''',
        '''                if "prompt" in visual_plan:
                    from inner_visual_planning import rynnbrain_inner_plan

                    return rynnbrain_inner_plan(predict, processor, model, video, indices, length, visual_plan)
                return rynnbrain_plan(predict, processor, model, task, video, indices, length, visual_plan)''')
replace(name, '''    parser.add_argument("--inner-planner", type=Path)''',
        '''    parser.add_argument("--inner-planner", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)''')
replace(name, "    torch.set_num_threads(4)\n    estimate = load_predictor(args.model)",
        "    torch.set_num_threads(args.threads)\n    estimate = load_predictor(args.model, args.device)")
replace(name, '''        ).to("cuda").eval()''', '''        ).to(args.device).eval()''')
replace(name, '''            ).to("cuda")''', '''            ).to(args.device)''')

name = "evaluate_rynnbrain_formal.py"
replace(name, '''    ).to("cuda")
    with torch.inference_mode():''', '''    ).to(model.device)
    with torch.inference_mode():''')

name = "run_eval.sh"
replace(name, '''--model models/openvla-7b --port "$port"''',
        '''--model models/openvla-7b --port "$port" --device "${OPENVLA_DEVICE:-cuda:0}"''')
replace(name, '''video_pid=""
cleanup()''', '''video_pid=""
visual_planner_pid=""
cleanup()''')
replace(name, '''  if [[ -n "$video_pid" ]]; then kill "$video_pid" 2>/dev/null''',
        '''  if [[ -n "$visual_planner_pid" ]]; then kill "$visual_planner_pid" 2>/dev/null || true; wait "$visual_planner_pid" 2>/dev/null || true; fi
  if [[ -n "$video_pid" ]]; then kill "$video_pid" 2>/dev/null''')
replace(name, '''    vision-rynnbrain|inner-monologue)''',
        '''    vision-rynnbrain|inner-monologue|inner-monologue-roboprogress|inner-monologue-rynnbrain)''')
replace(name, '''--model "$video_model" --port "$video_port" "${video_options[@]}"''',
        '''--model "$video_model" --port "$video_port" \\
      --device "${VIDEO_DEVICE:-cuda:0}" --threads "${VIDEO_THREADS:-4}" "${video_options[@]}"''')
replace(name, '''    video_args=(--video-server "http://127.0.0.1:$video_port/")''',
        '''    video_args=(--video-server "http://127.0.0.1:$video_port/")
    if [[ "$policy" == inner-monologue-rynnbrain ]]; then
      video_args+=(--visual-planner-server "http://127.0.0.1:$video_port/")
    elif [[ "$policy" == inner-monologue-roboprogress ]]; then
      planner_port=$((port + 200))
      env -u PYTHONNOUSERSITE HF_HUB_DISABLE_PROGRESS_BARS=1 \\
        PYTHONPATH="$root/external/roboprogress-94a5d9415b05efc96b52bc4a20b05fab98e57f7f" \\
        "$root/.roboprogress/bin/python" scripts/serve_video_feedback.py --model roboprogress --port "$planner_port" \\
        --device "${VIDEO_DEVICE:-cuda:0}" --threads "${VIDEO_THREADS:-4}" > "$run_dir/$policy-planner.log" 2>&1 &
      visual_planner_pid=$!
      ready=0
      for i in $(seq 1 120); do
        if ! kill -0 "$visual_planner_pid" 2>/dev/null; then cat "$run_dir/$policy-planner.log" >&2; exit 1; fi
        if curl -fsS "http://127.0.0.1:$planner_port/" >/dev/null 2>&1; then ready=1; break; fi
        sleep 2
      done
      if [[ "$ready" != 1 ]]; then echo "Visual planner readiness timed out" >&2; exit 1; fi
      video_args+=(--visual-planner-server "http://127.0.0.1:$planner_port/")
    fi''')
replace(name, '''  if [[ -n "$video_pid" ]]; then kill "$video_pid";''',
        '''  if [[ -n "$visual_planner_pid" ]]; then kill "$visual_planner_pid"; wait "$visual_planner_pid" || true; visual_planner_pid=""; fi
  if [[ -n "$video_pid" ]]; then kill "$video_pid";''')

for name, content in edits.items():
    if name.endswith(".py"):
        compile(content, name, "exec")
if len(sys.argv) == 2:
    backup = Path(sys.argv[1])
    backup.mkdir(parents=True, exist_ok=False)
    for name, content in original.items():
        (backup / name).write_text(content, encoding="utf-8")
for name, content in edits.items():
    (root / name).write_text(content, encoding="utf-8", newline="\n")
