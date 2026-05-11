import os
import time
import torch
import nltk
from pathlib import Path
from huggingface_hub import scan_cache_dir, HfFolder

# Configuration
MODELS = [
    {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "type": "llm",
        "library": "transformers"
    },
    {
        "name": "openai/whisper-medium",
        "type": "asr",
        "library": "transformers"
    },
    {
        "name": "facebook/hf-seamless-m4t-medium",
        "type": "audio",
        "library": "transformers"
    },
    {
        "name": "BAAI/bge-m3",
        "type": "embedding",
        "library": "sentence_transformers"
    },
    {
        "name": "BAAI/bge-reranker-v2-m3",
        "type": "reranker",
        "library": "sentence_transformers"
    }
]

NLTK_DATA = ['punkt', 'punkt_tab']


def get_cache_dir():
    """Get the HuggingFace cache directory."""
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface" / "hub"))


def is_model_cached(model_name: str) -> bool:
    """Check if a model is already downloaded in the cache."""
    try:
        cache_info = scan_cache_dir()
        cached_repos = [repo.repo_id for repo in cache_info.repos]
        return model_name in cached_repos
    except Exception:
        # If cache scan fails, assume not cached
        return False


def check_nltk():
    print(f"\n{'='*20} Checking NLTK Data {'='*20}")
    for data in NLTK_DATA:
        try:
            print(f"Checking {data}...", end=" ", flush=True)
            nltk.data.find(f'tokenizers/{data}')
            print("✅ Found (cached)")
        except LookupError:
            print("⬇️ Downloading...", end=" ", flush=True)
            try:
                nltk.download(data, quiet=True)
                print("✅ Downloaded")
            except Exception as e:
                print(f"❌ Failed: {e}")


def load_transformers_model(model_info):
    """Load transformers models with cache checking."""
    from transformers import (
        AutoTokenizer, 
        AutoModelForCausalLM, 
        AutoProcessor, 
        AutoModelForSpeechSeq2Seq
    )
    # Import SeamlessM4T specific classes
    from transformers import SeamlessM4TModel, SeamlessM4TProcessor
    
    name = model_info['name']
    is_cached = is_model_cached(name)
    cache_status = " (cached)" if is_cached else ""
    
    print(f"\n⬇️ Processing {name} ({model_info['type']}){cache_status}...")
    start_time = time.time()
    
    try:
        if model_info['type'] == 'llm':
            print("  - Loading Tokenizer...", end=" ", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            print("✅")
            
            print("  - Loading Model (this may take time)...", end=" ", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                name, 
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            print("✅")
            del model, tokenizer
            
        elif model_info['type'] == 'asr':
            print("  - Loading Processor...", end=" ", flush=True)
            processor = AutoProcessor.from_pretrained(name)
            print("✅")
            
            print("  - Loading Model...", end=" ", flush=True)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                name,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            print("✅")
            del model, processor
            
        elif model_info['type'] == 'audio':
            # SeamlessM4T requires specific processor class
            print("  - Loading Processor (SeamlessM4TProcessor)...", end=" ", flush=True)
            processor = SeamlessM4TProcessor.from_pretrained(name)
            print("✅")
            
            print("  - Loading Model (SeamlessM4TModel)...", end=" ", flush=True)
            model = SeamlessM4TModel.from_pretrained(
                name,
                low_cpu_mem_usage=True
            )
            print("✅")
            del model, processor
            
        elapsed = time.time() - start_time
        status = "Loaded from cache" if is_cached else "Downloaded"
        return True, f"{status} in {elapsed:.2f}s"
        
    except Exception as e:
        return False, str(e)


def load_sentence_transformers_model(model_info):
    """Load sentence-transformers models with cache checking."""
    from sentence_transformers import SentenceTransformer, CrossEncoder
    
    name = model_info['name']
    is_cached = is_model_cached(name)
    cache_status = " (cached)" if is_cached else ""
    
    print(f"\n⬇️ Processing {name} ({model_info['type']}){cache_status}...")
    start_time = time.time()
    
    try:
        if model_info['type'] == 'embedding':
            print("  - Loading SentenceTransformer...", end=" ", flush=True)
            model = SentenceTransformer(name)
            print("✅")
            del model
        elif model_info['type'] == 'reranker':
            print("  - Loading CrossEncoder...", end=" ", flush=True)
            model = CrossEncoder(name)
            print("✅")
            del model
            
        elapsed = time.time() - start_time
        status = "Loaded from cache" if is_cached else "Downloaded"
        return True, f"{status} in {elapsed:.2f}s"
    except Exception as e:
        return False, str(e)


def main():
    print(f"🚀 Starting Model Download & Verification Script")
    print(f"Checking {len(MODELS)} models and NLTK data...")
    print(f"Cache directory: {get_cache_dir()}")
    
    # 1. NLTK
    check_nltk()
    
    # 2. Models
    results = []
    
    for model in MODELS:
        if model['library'] == 'transformers':
            success, msg = load_transformers_model(model)
        elif model['library'] == 'sentence_transformers':
            success, msg = load_sentence_transformers_model(model)
        else:
            success, msg = False, "Unknown library"
            
        results.append({
            "name": model['name'],
            "status": "✅ OK" if success else "❌ FAILED",
            "message": msg
        })
        
        # Clear memory after each model
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    # 3. Summary
    print(f"\n{'='*70}")
    print(f"{'MODEL':<40} | {'STATUS':<10} | {'MESSAGE'}")
    print(f"{'-'*70}")
    for res in results:
        print(f"{res['name']:<40} | {res['status']:<10} | {res['message']}")
    print(f"{'='*70}")
    
    passed = sum(1 for r in results if r['status'] == "✅ OK")
    total = len(results)
    
    if passed == total:
        print(f"\n✨ All {total} models are successfully downloaded and verified!")
    else:
        print(f"\n⚠️ {passed}/{total} models loaded. Check the logs above for failures.")


if __name__ == "__main__":
    main()
