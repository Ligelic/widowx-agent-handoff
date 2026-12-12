"""RynnBrain backend using the InterPreT JSON planning vocabulary."""
import json


def rynnbrain_inner_plan(predict, processor, model, video, indices, length, context):
    candidates = context["candidates"]
    if candidates == ["full"]:
        return dict(skill="full", response=None, valid=True, forced=True)

    actions = {"full": "full()", "grasp": "pick()", "place": "place()"}
    options = {json.dumps({"Plan": [actions[skill]]}): skill for skill in candidates}
    prompt = (
        context["prompt"]
        + "\nUse the video to check the current scene. Return only the first action in the JSON Plan. "
        + "The allowed JSON responses are " + " or ".join(options) + "."
    )
    answer = predict(processor, model, video, indices, length, prompt, allowed_responses=options)
    skill = options.get(answer.strip())
    return dict(skill=skill or "full", response=answer, valid=skill is not None, forced=False)
