"""Milestone 1: environment check. Prints versions, GPU, Qwen3 support in kvpress, 0.6B load + greedy gen."""
import importlib.metadata as md, json, subprocess, sys, time
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
out = {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
       "transformers": transformers.__version__, "kvpress": md.version("kvpress"),
       "accelerate": md.version("accelerate")}
out["cuda_available"] = torch.cuda.is_available()
if out["cuda_available"]:
    out["gpu"] = torch.cuda.get_device_name(0)
    out["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    out["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.strip()

import kvpress
from kvpress.presses.base_press import SUPPORTED_MODELS
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
out["kvpress_supports_qwen3"] = Qwen3ForCausalLM in SUPPORTED_MODELS
print(json.dumps(out, indent=2))

dev = "cuda" if out["cuda_available"] else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev).eval()
print("model class:", type(model).__name__, "| attn impl:", model.config._attn_implementation)

msgs = [{"role": "user", "content": "List the files in the current directory."}]
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a bash command.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False,
                              return_tensors="pt", return_dict=True)["input_ids"].to(dev)
t = time.time()
with torch.no_grad():
    g = model.generate(ids, max_new_tokens=64, do_sample=False)
print(f"greedy gen ({time.time()-t:.1f}s):", repr(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=False)))

# Press smoke test: each press must shrink the prefill cache by ~ratio on Qwen3.
long_ids = ids.repeat(1, 8)
for press in [kvpress.StreamingLLMPress(compression_ratio=0.5), kvpress.SnapKVPress(compression_ratio=0.5)]:
    cache = DynamicCache()
    with torch.no_grad(), press(model):
        model(long_ids, past_key_values=cache)
    print(f"{type(press).__name__}: prefill {long_ids.shape[1]} -> cache {cache.get_seq_length()} tokens")
