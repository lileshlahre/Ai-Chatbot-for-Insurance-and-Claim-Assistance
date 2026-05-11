# test_hf_m4t_ignore.py
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import traceback

repo = "facebook/hf-seamless-m4t-medium"
print("Trying load with ignore_mismatched_sizes=True ...")

try:
    proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo, trust_remote_code=True, ignore_mismatched_sizes=True
    )
    print("Loaded with ignore_mismatched_sizes=True -> OK")
except Exception:
    traceback.print_exc()
