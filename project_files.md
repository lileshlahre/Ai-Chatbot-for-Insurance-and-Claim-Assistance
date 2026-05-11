# LIC RAG System - Project Files Documentation

This document lists all files in the project directory and categorizes them as **PROJECT-RELATED** (actively used by the running system) or **NON-RELEVANT** (safe to delete without affecting the system).

## ✅ PROJECT-RELATED FILES (DO NOT DELETE)

### Core Application Files
- `app.py` - Main Flask application entry point
- `rag_engine.py` - RAG (Retrieval-Augmented Generation) engine
- `conversation_router.py` - Routes conversations to appropriate handlers
 `menu_handler.py` - Handles menu system and policy categorization
- `database.py` - Database operations and dummy data management
- `voice_agent.py` - Voice-based interaction handler
- `hybrid_asr.py` - Hybrid Automatic Speech Recognition system
- `asr_correction.py` - ASR corrections for domain-specific terms
- `adaptive_router.py` - Adaptive soft-protocol routing
- `self_rag.py` - Self-RAG for validated generation
- `structured_extractor.py` - Extracts structured data from policy documents

### Knowledge & Data Files
- `index.json` - Main document index (3.4 MB, contains 10,485 chunks with metadata)
- `rag_knowledge_base.json` - Knowledge base (2.9 MB)
- `embeddings_cache.pt` - Cached embeddings for fast retrieval
- `faiss_index.bin` - FAISS vector index for similarity search
- `lic_chatbot.db` - SQLite database

### Directories
- `docs/` - **CRITICAL** - Contains all PDF policy documents (1,142 files)
- `kg/` - Knowledge graph triples and data
- `templates/` - HTML templates for web interface
- `claim_uploads/` - User-uploaded claim documents
- `venv/` - Python virtual environment
- `__pycache__/` - Python compiled bytecode (auto-generated)
- `data/` - Additional data files
- `results/` - Benchmark and test results

### Configuration & Documentation
- `README.md` - Project documentation
- `requirements.txt` - Python dependencies
- `HYBRID_ASR_SETUP.md` - ASR setup documentation
- `SYSTEM_COMPARISON.md` - System comparison documentation

### Build & Enhancement Scripts (Keep for maintenance)
- `rebuild_enhanced_index.py` - Rebuilds enhanced index with metadata
- `rebuild_metadata_index.py` - Rebuilds metadata index
- `enhanced_kg_builder.py` - Builds knowledge graph
- `knowledge_base_loader.py` - Loads knowledge base
- `policy_metadata.py` - Policy metadata extraction
- `enhanced_extraction_report.json` - Extraction report

---

## ⚠️ NON-RELEVANT FILES (SAFE TO DELETE)

### Backup Files
- `app.py.backup` - Old backup
- `app.py.bak_refactor` - Refactoring backup
- `app (copy).py` - Copy of app
- `app_fresh.py.template` - Template file
- `hybrid voice copy).py` - Duplicate voice file

### Test Files
- `test_asr_correction.py` - Test script
- `test_db.py` - Database test
- `test_h4_m4t.py` - M4T model test
- `test_hf_m4t_ignore.py` - M4T test (ignore variant
- `test_m4t.py` - Basic M4T test
- `verify_rag.py` - RAG verification script
- `extract_policy_names.py` - Policy name extraction test
- `inspect_m4t.py` - M4T inspection script
- `inspect_safetensor.py` - SafeTensor inspection

### Development/Debug Files  
- `advanced_retrieval.py` - Alternative retrieval implementation (not currently used)

### Benchmark Directory (Optional)
- `benchmark_testing/` - Contains 38 benchmark files. **Safe to delete** if you don't need to run benchmarks. The system works without it.

---

## 📋 SUMMARY

### Must Keep (Core System):
1. All `.py` files in the root EXCEPT those listed in "NON-RELEVANT"
2. `docs/` directory (1,142 PDF files)
3. `index.json`, `rag_knowledge_base.json`, `embeddings_cache.pt`, `faiss_index.bin`
4. `lic_chatbot.db`
5. `venv/` directory
6. `templates/`, `kg/`, `claim_uploads/`

### Can Delete:
1. All backup files (`*.backup`, `*.bak_refactor`, `* (copy).py`)
2. All test files (`test_*.py`, `verify_*.py`, `inspect_*.py`, `extract_policy_names.py`)
3. `advanced_retrieval.py`
4. `benchmark_testing/` directory (if benchmarks not needed)

### Total Space You Can Reclaim:
- Backup files: ~100 KB
- Test files: ~10 KB
- Benchmark directory: Size varies (check with `du  -sh benchmark_testing/`)

---

## 🔍 How to Verify What Files Are Actually Used

To see which Python modules are imported when running `app.py`:

```bash
python3 -c "import app; import sys; print('\\n'.join(sorted(set(m.__file__ for m in sys.modules.values() if hasattr(m, '__file__') and m.__file__ and 'LIC_RAG_System' in m.__file__))))"
```

This will show you exactly which project files are loaded at runtime.

---

**Last Updated:** 2025-12-22
