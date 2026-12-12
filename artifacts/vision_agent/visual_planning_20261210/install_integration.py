"""Apply the visual planning additions to the project's current scripts."""
from pathlib import Path


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


scripts = Path("scripts")
agent = scripts / "widowx_vision_agent.py"
evaluator = scripts / "evaluate_openvla_widowx.py"
service = scripts / "serve_video_feedback.py"

a = agent.read_text(encoding="utf-8")
a = replace(a, 'VISION_SCHEDULES = ("legacy", "no-timer", "guarded")',
            'VISION_SCHEDULES = ("legacy", "no-timer", "guarded", "model-plan")')
a = replace(a, '''        reason = self.update_feedback(step, frames, gripper)
''', '''        if self.schedule == "model-plan":
            self.plan_from_video(step, frames)
            return self.skill_instruction(full_instruction)
        reason = self.update_feedback(step, frames, gripper)
''')
a = replace(a, '''        actor, goal = TASKS[self.task]
''', '''        return self.skill_instruction(full_instruction)

    def skill_instruction(self, full_instruction):
        actor, goal = TASKS[self.task]
''')
a = replace(a, '''    def guarded_reason''', '''    def plan_from_video(self, step, frames):
        self.feedback = None
        if step == 0:
            self.events.append(dict(step=0, skill="full", reason="initial_full_task"))
        if step == 0 or step % SKILL_WINDOW:
            return
        started = time.perf_counter()
        context = dict(current_skill=self.stage, close_run=self.close_run, stall_run=self.stall_run)
        self.feedback = self.request_video(frames[-16:], self.task, visual_plan=context)
        self.planner_seconds += time.perf_counter() - started
        skill = self.feedback["skill"]
        self.probability = self.feedback.get("score")
        self.events.append(dict(step=step, skill=skill, reason="visual_plan", previous_skill=self.stage,
                                changed=skill != self.stage, **context))
        self.retries += int(skill == "grasp" and self.stage != "grasp")
        self.stage = skill
        self.plans += 1

    def guarded_reason''')

e = evaluator.read_text(encoding="utf-8")
if "def query_video(server, frames, task, question=None):" in e:
    e = replace(e, "def query_video(server, frames, task, question=None):",
                "def query_video(server, frames, task, question=None, visual_plan=None):")
else:
    e = replace(e, "def query_video(server, frames, task):",
                "def query_video(server, frames, task, visual_plan=None):")
e = replace(e, '''        "task": task, "frame_indices": indices, "frames": length,
''', '''        "task": task, "frame_indices": indices, "frames": length,
        **({"visual_plan": visual_plan} if visual_plan is not None else {}),
''')
e = replace(e, '''request_video=(lambda frames, task: query_video(video_server, frames, task))''',
            '''request_video=(lambda frames, task, **kwargs: query_video(video_server, frames, task, **kwargs))''')

s = service.read_text(encoding="utf-8")
s = replace(s, "from widowx_skill_agent import TASKS", """from visual_skill_planning import roboprogress_plan, rynnbrain_plan
from widowx_skill_agent import TASKS""")
s = replace(s, '''        def estimate(task, video, indices, length):
            actor, _ = TASKS[task]
''', '''        def estimate(task, video, indices, length, visual_plan=None):
            if visual_plan is not None:
                return roboprogress_plan(model, task, video, visual_plan)
            actor, _ = TASKS[task]
''')
if "def estimate(task, video, indices, length, question=None):" in s:
    s = replace(s, '''        def estimate(task, video, indices, length, question=None):
            answer =''', '''        def estimate(task, video, indices, length, question=None, visual_plan=None):
            if visual_plan is not None:
                return rynnbrain_plan(predict, processor, model, task, video, indices, length, visual_plan)
            answer =''')
    s = replace(s, '''                    result = estimate(request["task"], video, request["frame_indices"], request["frames"], **question)''',
                '''                    if "visual_plan" in request:
                        question["visual_plan"] = request["visual_plan"]
                    result = estimate(request["task"], video, request["frame_indices"], request["frames"], **question)''')
else:
    s = replace(s, '''        def estimate(task, video, indices, length):
            answer =''', '''        def estimate(task, video, indices, length, visual_plan=None):
            if visual_plan is not None:
                return rynnbrain_plan(predict, processor, model, task, video, indices, length, visual_plan)
            answer =''')
    s = replace(s, '''                result = estimate(request["task"], video, request["frame_indices"], request["frames"])''',
                '''                result = estimate(request["task"], video, request["frame_indices"], request["frames"],
                                  visual_plan=request.get("visual_plan"))''')

for path, content in [(agent, a), (evaluator, e), (service, s)]:
    compile(content, str(path), "exec")
for path, content in [(agent, a), (evaluator, e), (service, s)]:
    path.write_text(content, encoding="utf-8", newline="\n")
