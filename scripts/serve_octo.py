"""Serve the midterm Octo-Small checkpoint and its WidowX action adapter."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path

import jax
import numpy as np
import tensorflow as tf

from octo.model.octo_model import OctoModel
from octo_bridge_policy import OctoBridgePolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--keep-history", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    # The checkpoint refers to the tokenizer by the local name t5-base.
    os.chdir(root / "models")
    model = OctoModel.load_pretrained(str(root / "models/octo-small-1.5"), step=300000)
    policy = OctoBridgePolicy(model=model, action_scale=0.8)

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200, {"status": "ok", "model": "octo-small-1.5", "checkpoint_step": 300000,
                            "keep_history": args.keep_history})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/reset":
                    policy._rng = jax.random.PRNGKey(req["seed"])
                    for _ in range(5):
                        policy._rng, _ = jax.random.split(policy._rng)
                    policy.reset(req["instruction"])
                    result = {"status": "ok"}
                elif self.path == "/":
                    image = np.frombuffer(base64.b64decode(req["image"]), dtype=np.uint8).reshape(req["shape"])
                    if args.keep_history and req["instruction"] != policy.task_description:
                        policy.task = model.create_tasks(texts=[req["instruction"]])
                        policy.task_description = req["instruction"]
                    raw, action = policy.step(image, req["instruction"])
                    result = {
                        "action": np.concatenate([raw["world_vector"], raw["rotation_delta"], raw["open_gripper"]]).tolist(),
                        "env_action": np.concatenate([action["world_vector"], action["rot_axangle"], action["gripper"]]).tolist(),
                    }
                else:
                    self.send(404, {"error": "unknown endpoint"})
                    return
            except Exception as exc:
                self.send(500, {"error": f"{type(exc).__name__}: {exc}"})
            else:
                self.send(200, result)

        def log_message(self, *args):
            pass

    print(f"Octo-Small 1.5 step 300000 on {jax.devices()}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
