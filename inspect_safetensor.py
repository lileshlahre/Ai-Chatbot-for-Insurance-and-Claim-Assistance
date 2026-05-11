# inspect_safetensors_auto.py
from safetensors import safe_open
from pathlib import Path
import sys

cache = Path.home() / ".cache" / "huggingface" / "hub"
matches = list(cache.rglob("model.safetensors"))

if not matches:
    print("No model.safetensors files found under:", cache)
    sys.exit(1)

# sort by size (largest first)
matches_sorted = sorted(matches, key=lambda p: p.stat().st_size, reverse=True)
for i, p in enumerate(matches_sorted[:10], 1):
    print(f"{i}. {p}  size_MB={(p.stat().st_size/1_048_576):.2f}")

# pick the largest (most likely the M4T)
p = matches_sorted[0]
print("\nInspecting:", p, "size_MB", f"{(p.stat().st_size/1_048_576):.2f}")

with safe_open(str(p), framework="pt", device="cpu") as f:
    keys = list(f.keys())
print("Number of keys:", len(keys))
print("---- First 200 keys (truncated) ----")
for k in keys[:200]:
    print(k)
print("---- End keys ----\n")

for name in ("t2u_model.model.decoder.embed_tokens.weight", "t2u_model.lm_head.weight"):
    print(name, "present?", name in keys)
