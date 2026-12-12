"""Select the next WidowX skill from the latest observed video."""
import re

from widowx_skill_agent import TASKS


def roboprogress_plan(model, task, video, context):
    actor, goal = TASKS[task]
    # These scores describe the observed clip. They do not score future rollouts.
    pickup = model.predict(f"pick up {actor}", video)
    whole = model.predict(f"place {actor} {goal}", video)
    grasp = float(pickup.success[-1])
    finish = float(whole.success[-1])
    progress = float(whole.progress[-1])
    change = progress - float(whole.progress[-4])
    skill = "full"
    if finish < 0.8:
        if grasp >= 0.7 and context["close_run"] >= 2:
            skill = "place"
        elif grasp <= 0.3 and change <= 0.08 and (
            context["close_run"] >= 4 or context["stall_run"] >= 6
        ):
            skill = "grasp"
    return dict(
        skill=skill, score=grasp, task_success=finish, task_progress=progress,
        progress_change=change, subtask=whole.subtask[-1],
    )


def rynnbrain_plan(predict, processor, model, task, video, indices, length, context):
    actor, goal = TASKS[task]
    prompt = (
        f"Robot goal: place {actor} {goal}. Watch the latest third-person robot video. "
        f"The last skill was {context['current_skill'].upper()}. "
        "Choose the next skill by the latest visible state and motion. "
        f"PLACE if the jaws are clearly holding {actor} and it still needs to go {goal}. "
        f"GRASP if a grasp of {actor} clearly failed or it was dropped and is out of place. "
        "FULL if the robot is making progress approaching the object, the object is already "
        "in the requested location, or the scene is too unclear. "
        "A closed gripper alone does not mean the object is held. "
        "Reply with exactly one word: FULL, GRASP, or PLACE."
    )
    answer = predict(processor, model, video, indices, length, prompt)
    match = re.fullmatch(r"(FULL|GRASP|PLACE)[.!]?", answer.strip(), flags=re.I)
    return dict(skill=match[1].lower() if match else "full",
                response=answer, valid=bool(match), score=None)
