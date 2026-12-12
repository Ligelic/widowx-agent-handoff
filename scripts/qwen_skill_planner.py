"""Score the allowed skill IDs with Qwen's next-token logits."""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from widowx_vision_agent import SKILL_IDS


class QwenPlanner:
    def __init__(self, path, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="sdpa",
            torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        ).to(device).eval()
        self.tokens = {}
        for skill, label in SKILL_IDS.items():
            tokens = self.tokenizer.encode(label, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"Expected a single token for skill {label}, got {tokens}")
            self.tokens[skill] = tokens[0]

    def score(self, context, candidates):
        descriptions = {
            "full": "Continue the original complete instruction. Useful when progress is ongoing or the budget is short.",
            "grasp": "Focus on picking up the target again after an empty grasp, slip, or stall.",
            "place": "Focus on moving and placing the target at the destination while it is held.",
        }
        choices = "\n".join(f"{SKILL_IDS[key]}. {descriptions[key]}" for key in candidates)
        messages = [
            {"role": "system", "content": "You plan the next skill for a WidowX robot. "
             "Use the current feedback and remaining steps. Output only the best allowed skill digit."},
            {"role": "user", "content": f"Feedback: {json.dumps(context)}\nAllowed skills:\n{choices}\nBest skill:"},
        ]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(ids.to(self.device), use_cache=False).logits[0, -1, :]
            scores = logits[[self.tokens[key] for key in candidates]].float().softmax(dim=0)
        return dict(zip(candidates, scores.cpu().tolist()))
