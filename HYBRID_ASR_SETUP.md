# Installation Instructions for Hybrid ASR

## Required Packages

```bash
pip install openai-whisper
# OR for faster CTranslate2 version:
# pip install faster-whisper
```

## Model Downloads

The hybrid ASR will automatically download:
1. **Whisper Medium** (~1.5 GB) - First use only
2. **SeamlessM4T Medium** (already installed)

## Memory Requirements

- **Whisper Medium**: ~4-5 GB VRAM
- **SeamlessM4T Medium**: ~4-5 GB VRAM
- **Total**: ~8-10 GB VRAM (both loaded)

## Optimizations (Optional)

### 1. Use Faster-Whisper (Recommended)
```bash
pip install faster-whisper
```
Then in `hybrid_asr.py` replace:
```python
from transformers import pipeline
# WITH
import faster_whisper
model = faster_whisper.WhisperModel("medium", device="cuda")
```

Benefits:
- 4x faster
- 2x less memory
- Same accuracy

### 2. Quantize to Int8
Reduces VRAM to ~2.5 GB per model:
```python
model = WhisperModel("medium", device="cuda", compute_type="int8")
```

### 3. CPU Fallback
If <12GB VRAM, use:
- Whisper on CPU
- M4T on GPU
Or vice versa

## Testing

```bash
python test_hybrid_asr.py
```
