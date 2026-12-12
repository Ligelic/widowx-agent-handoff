"""Serve a live grasp estimate from one video model on localhost."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

import numpy as np
import torch

from visual_skill_planning import roboprogress_plan, rynnbrain_plan
from widowx_skill_agent import TASKS


def load_predictor(name, device="cuda:0"):
    if name == "roboprogress":
        from roboprogress import RoboProgress

        model = RoboProgress.from_pretrained(
            "models/roboprogress-8163030", base_model_id="models/qwen3-vl-4b-processor",
            attn_implementation="sdpa", device=device,
        )

        def estimate(task, video, indices, length, visual_plan=None):
            if visual_plan is not None:
                if visual_plan.get("candidates") == ["full"]:
                    return dict(skill="full", forced=True)
                return roboprogress_plan(model, task, video, visual_plan)
            actor, _ = TASKS[task]
            out = model.predict(f"pick up {actor}", video)
            return dict(score=float(out.success[-1]), progress=float(out.progress[-1]),
                        subtask=out.subtask[-1])

    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from evaluate_rynnbrain_formal import make_prompt, predict, response_label

        model_path = Path("models/rynnbrain11-2b")
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().to(device)

        def estimate(task, video, indices, length, question=None, visual_plan=None):
            if visual_plan is not None:
                if "prompt" in visual_plan:
                    from inner_visual_planning import rynnbrain_inner_plan

                    return rynnbrain_inner_plan(predict, processor, model, video, indices, length, visual_plan)
                return rynnbrain_plan(predict, processor, model, task, video, indices, length, visual_plan)
            answer = predict(processor, model, video, indices, length, make_prompt(
                task, "whole_task" if question == "target" else "holding"))
            label = response_label(answer)
            if question == "target":
                return dict(answer=label if label in {"yes", "no"} else "unclear", response=answer)
            return dict(score={"yes": 1.0, "no": 0.0}.get(label), response=answer)

    return estimate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("roboprogress", "rynnbrain"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--inner-planner", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    estimate = load_predictor(args.model, args.device)
    if args.inner_planner:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.inner_planner, local_files_only=True)
        planner = AutoModelForCausalLM.from_pretrained(
            args.inner_planner, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(args.device).eval()
        def plan(prompt, allowed_plans):
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to(args.device)
            prompt_length = inputs["input_ids"].shape[-1]
            # Keep generation inside the skill vocabulary and JSON syntax.
            eos = tokenizer.eos_token_id
            sequences = [tokenizer.encode(json.dumps({"Plan": actions}), add_special_tokens=False) + [eos]
                         for actions in allowed_plans]

            def allowed_tokens(_batch, input_ids):
                prefix = input_ids[prompt_length:].tolist()
                return sorted({seq[len(prefix)] for seq in sequences if seq[:len(prefix)] == prefix})

            with torch.inference_mode():
                output = planner.generate(
                    **inputs, do_sample=False, max_new_tokens=max(map(len, sequences)),
                    prefix_allowed_tokens_fn=allowed_tokens, eos_token_id=eos, pad_token_id=eos,
                )
            return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(200, {"status": "ok"})

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/plan" and args.inner_planner:
                    result = {"answer": plan(request["prompt"], request["plans"])}
                else:
                    video = np.frombuffer(base64.b64decode(request["rgb"]), dtype=np.uint8)
                    video = video.reshape(request["shape"])
                    question = {"question": request["question"]} if request.get("question") else {}
                    if "visual_plan" in request:
                        question["visual_plan"] = request["visual_plan"]
                    result = estimate(request["task"], video, request["frame_indices"], request["frames"], **question)
                    result["source"] = args.model
            except Exception as exc:
                self.send(500, {"error": f"{type(exc).__name__}: {exc}"})
            else:
                self.send(200, result)

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
