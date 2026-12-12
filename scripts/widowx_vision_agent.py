"""Shared feedback and skill scheduling for the two grasp-feedback agents."""
from dataclasses import dataclass, field
import math
import time

from grasp_features import FRAME_INTERVAL, grasp_features
from widowx_skill_agent import TASKS


VISION_POLICIES = ("vision-rule", "vision-llm", "vision-roboprogress", "vision-rynnbrain")
VIDEO_POLICIES = ("vision-roboprogress", "vision-rynnbrain")
VISION_SCHEDULES = ("legacy", "no-timer", "guarded", "model-plan")
SKILL_WINDOW, MAX_RETRIES, MAX_PLANS = 10, 2, 8
GRASP_GRACE_STEPS = 6
SKILL_IDS = {"full": "1", "grasp": "2", "place": "3"}


@dataclass
class VisionAgent:
    task: str
    total_steps: int
    request_grasp: object
    request_plan: object = None
    request_video: object = None
    schedule: str = "legacy"
    stage: str = "full"
    state: str = "unknown"
    probability: float | None = None
    feedback: dict | None = None
    high_run: int = 0
    low_run: int = 0
    close_run: int = 0
    stall_run: int = 0
    last_plan: int = 0
    active_until: int = 0
    retries: int = 0
    plans: int = 0
    vision_seconds: float = 0.0
    planner_seconds: float = 0.0
    events: list = field(default_factory=list)

    def observe_action(self, action):
        self.close_run = self.close_run + 1 if action[6] < 0 else 0
        small = math.hypot(*action[:3]) < 0.001 and math.hypot(*action[3:6]) < 0.01
        self.stall_run = self.stall_run + 1 if small else 0

    def update_feedback(self, step, frames, gripper):
        self.feedback = None
        if step == 0 or step % FRAME_INTERVAL:
            return None
        started = time.perf_counter()
        if self.request_video:
            # In guarded mode, verify a possible release on video rather than
            # treating the open command itself as evidence of a lost grasp.
            verify = gripper[-1] < 0 or (self.schedule == "guarded" and self.state == "holding")
            self.feedback = (self.request_video(frames, self.task) if verify
                             else {"score": 0.0, "source": "open_command"})
            self.probability = self.feedback["score"]
        else:
            rgb, commands = grasp_features(frames, gripper, step, self.task)
            self.probability = float(self.request_grasp(rgb, commands))
        self.vision_seconds += time.perf_counter() - started
        self.high_run = self.high_run + 1 if self.probability is not None and self.probability >= 0.7 else 0
        self.low_run = self.low_run + 1 if self.probability is not None and self.probability <= 0.3 else 0
        previous = self.state
        if self.high_run >= 2:
            self.state = "holding"
        elif self.low_run >= 2:
            self.state = "empty"
        if self.state == "holding" and previous != "holding":
            return "grasp_confirmed"
        if self.state == "empty" and previous == "holding":
            return "grasp_lost"
        return None

    def instruction(self, step, full_instruction, frames, gripper):
        if self.schedule == "model-plan":
            self.plan_from_video(step, frames)
            return self.skill_instruction(full_instruction)
        reason = self.update_feedback(step, frames, gripper)
        if step == 0:
            self.events.append(dict(step=0, skill="full", reason="initial_full_task"))
        expired = self.stage != "full" and step >= self.active_until
        if expired:
            self.stage = "full"
            self.events.append(dict(step=step, skill="full", reason="skill_window_end"))
        since_plan = step - self.last_plan
        if self.schedule == "guarded":
            reason = self.guarded_reason(reason, since_plan, step)
        elif reason is None and self.stage == "full":
            if self.state == "empty" and self.close_run >= 4 and since_plan >= 6:
                reason = "empty_after_close"
            elif self.stall_run >= 6 and since_plan >= 6:
                reason = "motion_stalled"
            elif since_plan >= 18 and self.schedule == "legacy":
                reason = "feedback_unchanged"
        if reason and self.plans < MAX_PLANS:
            self.choose(step, full_instruction, reason)
        return self.skill_instruction(full_instruction)

    def skill_instruction(self, full_instruction):
        actor, goal = TASKS[self.task]
        return {
            "full": full_instruction,
            "grasp": f"pick up {actor}",
            "place": f"place {actor} {goal}",
        }[self.stage]

    def plan_from_video(self, step, frames):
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

    def guarded_reason(self, feedback_reason, since_plan, step):
        if self.stage == "place":
            return feedback_reason if feedback_reason == "grasp_lost" else None
        if self.stage != "full" or since_plan < 6 or self.total_steps - step < SKILL_WINDOW:
            return None
        if self.state == "empty" and self.low_run >= 2 and self.retries < MAX_RETRIES:
            if self.close_run >= GRASP_GRACE_STEPS:
                return "empty_after_close"
            if self.close_run == 0 and self.stall_run >= 6:
                return "motion_stalled"
        if (self.state == "holding" and self.high_run >= 2 and self.close_run >= GRASP_GRACE_STEPS
                and self.stall_run >= 6):
            return "holding_stalled"
        return None

    def choose(self, step, full_instruction, reason):
        remaining = self.total_steps - step
        candidates = ["full"]
        if remaining >= 4:
            if self.state == "empty" and self.retries < MAX_RETRIES:
                candidates.append("grasp")
            elif self.state == "holding" and self.stage != "place":
                candidates.append("place")
        context = dict(
            task=full_instruction, reason=reason, state=self.state,
            grasp_probability=None if self.probability is None else round(self.probability, 4),
            current_skill=self.stage, steps_remaining=remaining,
            retries_remaining=MAX_RETRIES - self.retries, close_run=self.close_run,
        )
        if self.request_plan and len(candidates) > 1:
            started = time.perf_counter()
            scores = self.request_plan(context, candidates)
            self.planner_seconds += time.perf_counter() - started
        else:
            scores = {skill: int(skill != "full") for skill in candidates}
        skill = max(candidates, key=scores.__getitem__)
        self.events.append(dict(step=step, skill=skill, reason=reason, candidates=candidates,
                                scores=scores, state=self.state, probability=self.probability,
                                close_run=self.close_run, stall_run=self.stall_run,
                                changed=skill != self.stage))
        self.stage = skill
        self.last_plan = step
        self.active_until = step + SKILL_WINDOW
        self.plans += 1
        self.retries += int(skill == "grasp")
