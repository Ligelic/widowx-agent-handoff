
"""Skill selection for the two course tasks. The policy only sees executed commands."""
from dataclasses import dataclass, field
import math

TASKS = {
    "widowx_spoon_on_towel": ("the spoon", "on the towel"),
    "widowx_put_eggplant_in_basket": ("the eggplant", "into the yellow basket"),
}


@dataclass
class SkillAgent:
    task: str
    mode: str
    total_steps: int = 60
    stage: str = "grasp"
    switched_at: int = 0
    retries: int = 0
    close_run: int = 0
    open_run: int = 0
    stall_run: int = 0
    close_total: int = 0
    recovery_until: int = -1
    events: list = field(default_factory=list)

    def instruction(self, step, full_instruction=None):
        """Choose a high-level instruction from action feedback only.

        ``recover`` is deliberately conservative: it keeps the original full
        task instruction until the action stream looks stalled, then gives the
        model a short grasp-focused recovery window before returning to the
        original instruction.  It never reads simulator success or grasp
        labels.
        """
        actor, goal = TASKS[self.task]
        if self.mode == "recover":
            if step == 0 and self.recovery_until < 0:
                self.stage = "full"
                self.events.append({"step": 0, "skill": "full", "reason": "initial_full_task"})
            if self.recovery_until >= step:
                return f"pick up {actor}"
            if self.recovery_until >= 0 and self.recovery_until == step - 1:
                self._switch(step, "full", "recovery_end")
            # Do not disturb a trajectory that is still making meaningful
            # progress.  Trigger only after a long stall or a long period
            # without a close command, and allow one recovery per episode.
            stalled = self.stall_run >= 6
            no_close = self.close_total == 0 and step >= 28
            if (stalled or no_close) and self.retries < 1:
                self.retries += 1
                self.recovery_until = min(self.total_steps - 1, step + 9)
                self._switch(step, "grasp_recovery", "stall_or_no_close")
                return f"pick up {actor}"
            return full_instruction or f"put {actor} {goal}"
        if self.mode == "fixed":
            desired = "grasp" if step < self.total_steps // 3 else "place"
            if step == 0 or desired != self.stage:
                self._switch(step, desired, "fixed_step")
        elif self.mode == "affordance":
            # Hand-defined proxy scores for this pilot. A close command is not a grasp label.
            relevance = {"grasp": 1.0, "place": 1.0}
            near_budget_end = step >= self.total_steps - 10
            timed_out = step - self.switched_at >= 20
            lost_or_stalled = self.open_run >= 3 or self.stall_run >= 6
            if self.stage == "grasp":
                ready_to_place = self.close_run >= 3
                scores = {"grasp": 0.25 if ready_to_place or timed_out else 0.9,
                          "place": 0.8 if ready_to_place else 0.45 if timed_out else 0.1}
                reason = "repeated_close" if ready_to_place else "grasp_budget"
            else:
                allow_retry = lost_or_stalled and not near_budget_end and self.retries < 2
                scores = {"grasp": 0.8 if allow_retry else 0.1, "place": 0.25 if allow_retry else 0.9}
                reason = "open_command" if self.open_run >= 3 else "small_motion"
            desired = max(scores, key=lambda skill: relevance[skill] * scores[skill])
            if step == 0 or desired != self.stage:
                if self.stage == "place" and desired == "grasp":
                    self.retries += 1
                self._switch(step, desired, "start" if step == 0 else reason,
                             {k: relevance[k] * scores[k] for k in scores})
        else:
            raise ValueError(f"Unknown skill schedule {self.mode}")
        return f"pick up {actor}" if self.stage == "grasp" else f"put {actor} {goal}"

    def _switch(self, step, stage, reason, scores=None):
        self.events.append({"step": step, "skill": stage, "reason": reason, "scores": scores})
        self.stage = stage
        self.switched_at = step
        self.close_run = 0
        self.open_run = 0
        self.stall_run = 0

    def observe_action(self, env_action):
        closed = env_action[6] < 0
        self.close_run = self.close_run + 1 if closed else 0
        self.close_total += int(closed)
        self.open_run = self.open_run + 1 if not closed else 0
        small_motion = math.hypot(*env_action[:3]) < 0.001 and math.hypot(*env_action[3:6]) < 0.01
        self.stall_run = self.stall_run + 1 if small_motion else 0

