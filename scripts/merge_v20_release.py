from pathlib import Path
import sys
import torch
from peft import PeftModel
from transformers import AutoProcessor
from serve_openvla_v20 import load_policy

base, adapter, out = (Path(p).resolve() for p in sys.argv[1:4])
torch.set_num_threads(16)
print("base",base,"torch",torch.__version__,"GPU",torch.cuda.get_device_name(0),flush=True)
_, model = load_policy(base,"cuda:0")
policy = PeftModel.from_pretrained(model,adapter,is_trainable=False)
print("adapter loaded",flush=True)
model = policy.merge_and_unload()
assert model.config.norm_stats.get("bridge_orig")
model.save_pretrained(out,safe_serialization=True,max_shard_size="5GB")
processor=AutoProcessor.from_pretrained(adapter,trust_remote_code=True)
processor.save_pretrained(out)
print("saved merged policy",out,flush=True)
