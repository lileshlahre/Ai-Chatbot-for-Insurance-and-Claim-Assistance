# test_m4t.py
from transformers import AutoConfig, AutoFeatureExtractor
name = "facebook/seamless-m4t-medium"
print("Trying AutoConfig...")
cfg = AutoConfig.from_pretrained(name)
print("config keys:", list(cfg.to_dict().keys())[:20])
print("model_type in config:", getattr(cfg, "model_type", None))

print("\nTrying AutoFeatureExtractor...")
fe = AutoFeatureExtractor.from_pretrained(name)
print("Feature extractor class:", fe.__class__.__name__)
