"""Replay the exact formal RoboProgress clips with RynnBrain 1.1."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


OBJECTS = {
    "widowx_spoon_on_towel": ("T1", "spoon", "on the towel"),
    "widowx_put_eggplant_in_basket": ("T2", "eggplant", "in the basket"),
}


def load_frames(path):
    with av.open(str(path)) as container:
        return [np.asarray(frame.to_image().resize(
            (round(frame.width * 240 / frame.height), 240), Image.Resampling.LANCZOS
        )) for frame in container.decode(video=0)]


def make_prompt(task, kind):
    _, obj, target = OBJECTS[task]
    if kind == "whole_task":
        question = f"At the final frame, is the {obj} {target}?"
        criteria = ("Answer YES if the object is visibly in the requested location. "
                    "Answer NO if it is visibly elsewhere. ")
    else:
        question = f"At the final frame, is the robot gripper holding the {obj}?"
        criteria = ("Answer YES if the object is visibly held between the jaws. "
                    "Answer NO if the jaws are visibly empty or the object is separate. "
                    "A closed gripper alone does not mean it is holding the object. ")
    return (f"Watch this robot video. {question} {criteria}"
            "Answer UNCLEAR if the video does not let you decide. Reply with only YES, NO, or UNCLEAR.")


def sample_indices(length):
    if length > 8:
        return np.rint(np.linspace(0, length - 1, 8)).astype(int).tolist()
    return list(range(length)) + [length - 1] * (8 - length)


def response_label(response):
    match = re.fullmatch(r"(YES|NO|UNCLEAR)[.!]?", response.strip(), flags=re.I)
    return match[1].lower() if match else "invalid"


def predict(processor, model, video, indices, length, prompt, allowed_responses=None):
    chat = [{"role": "user", "content": [
        {"type": "video"}, {"type": "text", "text": prompt}
    ]}]
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[text], videos=[video],
        video_metadata=[dict(fps=5.0, total_num_frames=length, frames_indices=indices)],
        do_sample_frames=False, return_tensors="pt",
    ).to(model.device)
    generation = {"max_new_tokens": 10}
    if allowed_responses:
        tokenizer = processor.tokenizer
        eos = tokenizer.eos_token_id
        prompt_length = inputs["input_ids"].shape[1]
        sequences = [tokenizer.encode(answer, add_special_tokens=False) + [eos]
                     for answer in allowed_responses]

        def allowed_tokens(_batch, input_ids):
            prefix = input_ids[prompt_length:].tolist()
            return sorted({seq[len(prefix)] for seq in sequences if seq[:len(prefix)] == prefix})

        generation = dict(max_new_tokens=max(map(len, sequences)), prefix_allowed_tokens_fn=allowed_tokens,
                          eos_token_id=eos, pad_token_id=eos)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, **generation)
    return processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text(encoding="utf-8"))

    def key(row):
        return (row["mode"], row["task"], row["layout"], row["env_seed"])

    video_paths = {}
    for mode in ("direct", "recover", "vision-rule", "vision-llm"):
        summary = args.root / f"results/vision-agent-matched-{mode}/{mode}/summary.json"
        for episode in json.loads(summary.read_text(encoding="utf-8"))["episodes"]:
            video_paths[key(dict(episode, mode=mode))] = args.root / episode["video"]
    assert len(video_paths) == len(ref["full"]) == 80

    clips = {}
    for row in ref["full"]:
        clips[key(row)] = [(row, "whole_task", row["rollout_success"])]
    for row in ref["prefix"]:
        if row["state"] != "final":
            clips[key(row)].append((row, "holding", row["label"]))

    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")

    rows = []
    for clip_key, samples in clips.items():
        frames = load_frames(video_paths[clip_key])
        assert len(frames) == samples[0][0]["frames"]
        for row, kind, label in samples:
            indices = sample_indices(row["frames"])
            video = np.stack([frames[i] for i in indices])
            prompt = make_prompt(row["task"], kind)
            if not rows:
                predict(processor, model, video, indices, row["frames"], prompt)
                torch.cuda.synchronize()
            start = perf_counter()
            response = predict(processor, model, video, indices, row["frames"], prompt)
            torch.cuda.synchronize()
            ms = (perf_counter() - start) * 1000
            result = dict(mode=row["mode"], task=row["task"], layout=row["layout"],
                          env_seed=row["env_seed"], kind=kind, state=row.get("state"),
                          frames=row["frames"], frame_indices=indices, label=label,
                          response=response, prediction=response_label(response), milliseconds=ms)
            rows.append(result)
            if len(rows) == 1 or len(rows) % 10 == 0:
                print(json.dumps(result), flush=True)
            if args.limit is not None and len(rows) >= args.limit:
                break
        if args.limit is not None and len(rows) >= args.limit:
            break

    report = dict(model=str(args.model), reference=str(args.reference),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20), rows=rows)
    report["prompts"] = {name: {kind: make_prompt(task, kind) for kind in ("whole_task", "holding")}
                         for task, (name, *_rest) in OBJECTS.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
