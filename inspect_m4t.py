# inspect_m4t_more.py
from huggingface_hub import hf_hub_download
import json

repos = [
    "facebook/seamless-m4t-medium",
    "facebook/hf-seamless-m4t-medium",
    "facebook/seamless-m4t-large",
    "facebook/hf-seamless-m4t-large"
]

for repo in repos:
    print("=== REPO:", repo)
    for fn in ("config.json","preprocessor_config.json"):
        try:
            path = hf_hub_download(repo_id=repo, filename=fn)
            print(" OK ", fn, "->", path)
            with open(path, "r", encoding="utf-8") as f:
                print("    keys:", list(json.load(f).keys())[:10])
        except Exception as e:
            print(" ERR ", fn, ":", e)
    print()
