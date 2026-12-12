"""WidowX adapter for the vendored InterPreT LLMPlanAgent."""
import json
import time

from interpret_widowx.planner import LLMPlanAgent, LLMPlanner
from widowx_skill_agent import TASKS
from widowx_vision_agent import VisionAgent


class InnerMonologueAgent(VisionAgent):
    def __init__(self, task, total_steps, request_video, request_plan, request_visual_plan=None):
        super().__init__(task, total_steps, None, request_video=request_video, schedule="guarded")
        actor, goal = TASKS[task]
        self.raw_plan = ""
        self.agent = LLMPlanAgent(LLMPlanner(self.ask, actor, goal))
        self.actor, self.goal = actor, goal
        self.request_plan = request_plan
        self.request_visual_plan = request_visual_plan

    def ask(self, prompt, temperature, force_json):
        if self.request_visual_plan is None:
            self.raw_plan = self.request_plan(prompt, self.allowed_plans)
        else:
            self.visual_decision = self.request_visual_plan(
                self.plan_frames, self.task, {**self.plan_context, "prompt": prompt}
            )
            skill = self.visual_decision["skill"]
            action = {"grasp": "pick()", "place": "place()"}.get(skill, "full()")
            allowed = [plan for plan in self.allowed_plans if plan[0] == action]
            self.raw_plan = json.dumps({"Plan": allowed[0] if allowed else ["full()"]})
        return self.raw_plan

    def instruction(self, step, full_instruction, frames, gripper):
        feedback_reason = self.update_feedback(step, frames[-8:], gripper)
        feedback = self.feedback or {}
        if step == 0:
            self.events.append(dict(step=step, skill="full", reason="initial_full_task"))
        # At a skill boundary, supply the observed outcome before asking for a new plan.
        expired = step >= self.active_until
        if step > 0 and (expired or (self.stage == "place" and feedback_reason == "grasp_lost")) and step <= self.total_steps - 10:
            self.agent._goal_text = full_instruction
            holding = self.state == "holding" and self.high_run >= 2
            empty = self.state == "empty" and self.low_run >= 2
            may_pick = empty and (self.close_run >= 4 or self.stall_run >= 6) and self.retries < 2
            may_place = holding and self.close_run >= 4
            # Keep the first moves of the original policy. Thereafter replan at
            # fixed observation boundaries and on a perceived loss during place.
            self._replan(step, holding, empty, may_pick, may_place, frames, feedback)
        elif step > 0 and expired and self.stage != "full":
            self.events.append(dict(step=step, skill="full", reason="skill_window_end"))
            self.stage = "full"
        return {
            "full": full_instruction,
            "grasp": f"pick up {self.actor}",
            "place": f"place {self.actor} {self.goal}",
        }[self.stage]

    def _replan(self, step, holding, empty, may_pick, may_place, frames, feedback):
        old = self.stage
        if not self.plans and step < 12:
            return
        if self.plans:
            prior = {"full": "full()", "grasp": "pick()", "place": "place()"}[old]
            status = "held" if holding else "empty" if empty else "unclear"
            self.agent.record(f"{prior}: current grasp={status}")
        clock = time.perf_counter()
        # The target question is a scene cue. The simulator still determines
        # termination and score.
        target = self.request_video(frames[-8:], self.task, "target")["answer"]
        self.vision_seconds += time.perf_counter() - clock
        scene = (
            f"Current grasp: {('holding ' + self.actor) if holding else ('empty' if empty else 'unclear')}. "
            f"Recent target view (object already at destination): {target}. "
            f"Previous skill: {old}. Closed commands in a row: {self.close_run}. "
            f"Small commands in a row: {self.stall_run}. Remaining control steps: {self.total_steps - step}. "
            f"At this observation, pick() is {'available' if may_pick else 'unavailable'} and "
            f"place() is {'available' if may_place else 'unavailable'}. full() is always available. "
            "Return at least one available action. Execute the next action from the current evidence."
        )
        self.allowed_plans = [["full()"]]
        if may_pick:
            self.allowed_plans.extend([["pick()"], ["pick()", "place()"]])
        if may_place:
            self.allowed_plans.append(["place()"])
        self.visual_decision = None
        if self.request_visual_plan is not None:
            self.plan_frames = frames[-8:]
            self.plan_context = dict(
                current_skill=old, close_run=self.close_run, stall_run=self.stall_run,
                candidates=["full"] + (["grasp"] if may_pick else []) + (["place"] if may_place else []),
            )
        observation = dict(entities=[self.actor, self.goal], scene=scene)
        start = time.perf_counter()
        self.raw_plan = ""
        error = None
        try:
            # Reuse the original plan generator/parser. Only use its first
            # action before checking the new scene and requesting another plan.
            decision = self.agent.act(observation).action
        except (ValueError, TypeError, KeyError) as exc:
            decision = None
            error = f"{type(exc).__name__}: {exc}"
        remaining_plan = self.agent._plan.copy()
        self.agent._plan.clear()
        self.planner_seconds += time.perf_counter() - start
        stage = {"pick()": "grasp", "place()": "place"}.get(decision, "full")
        if (stage == "grasp" and not may_pick) or (stage == "place" and not may_place):
            stage = "full"
        candidates = ["full"] + (["grasp"] if may_pick else []) + (["place"] if may_place else [])
        self.events.append(dict(step=step, skill=stage, changed=stage != old, reason="closed_loop_replan",
                                candidates=candidates, scene=scene, answer=self.raw_plan, decision=decision,
                                remaining_plan=remaining_plan, parse_error=error, target=target,
                                grasp_score=self.probability, feedback=feedback,
                                **({"visual_decision": self.visual_decision}
                                   if self.request_visual_plan is not None else {})))
        self.stage = stage
        self.active_until = step + (8 if stage == "full" else 10)
        self.plans += 1
        self.retries += int(stage == "grasp")

