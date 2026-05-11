# test_hf_m4t.py
from transformers import (
    AutoProcessor,
    AutoFeatureExtractor,
    AutoModelForSpeechSeq2Seq,
)
import traceback

repo = "facebook/hf-seamless-m4t-medium"
print(f"🔎 Testing Seamless M4T loading for repo: {repo}")

print("\n--- Step 1: Loading Processor ---")
try:
    processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    print("✅ Processor loaded:", processor.__class__.__name__)
except Exception as e:
    print("❌ Failed to load processor")
    traceback.print_exc()
    exit()

print("\n--- Step 2: Loading Feature Extractor ---")
try:
    fe = AutoFeatureExtractor.from_pretrained(repo, trust_remote_code=True)
    print("✅ FeatureExtractor loaded:", fe.__class__.__name__)
except Exception as e:
    print("❌ Failed to load feature extractor")
    traceback.print_exc()
    exit()

print("\n--- Step 3: Loading Audio Model (this is the big one) ---")
try:
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo,
        trust_remote_code=True,
        # force_download=True,     # uncomment if you want to force re-download
    )
    print("🎉 SUCCESS! Audio model loaded:", type(model).__name__)
except Exception as e:
    print("❌ Failed to load Audio Model")
    traceback.print_exc()

print("\nDone.")
