# Project Files Analysis & Cleanup Plan

## 🟢 Active & Relevant Files (Do Not Delete)
These files are critical for the application's functionality, configuration, or documentation.

### Core Application
- **`app.py`**: Main Flask application entry point.
- **`rag_engine.py`**: Core RAG logic (Retrieval-Augmented Generation).
- **`voice_agent.py`**: Logic for the voice interaction agent.
- **`hybrid_asr.py`**: Hybrid Automatic Speech Recognition system.
- **`asr_correction.py`**: Post-processing for ASR text correction.
- **`conversation_router.py`**: Routes user queries to appropriate handlers.
- **`menu_handler.py`**: Handles menu-based navigation.
- **`chat_claim_handler.py`**: Logic for processing insurance claims.
- **`database.py`**: Database connection and operations.
- **`langchain_agent.py`**: Integration with LangChain for agentic capabilities.
- **`micro_agents.py`**: Micro-agent architecture implementation.
- **`adaptive_router.py`**: Logic for adaptive routing of queries.
- **`advanced_retrieval.py`**: Advanced retrieval techniques.
- **`self_rag.py`**: Self-RAG implementation for validated generation.
- **`structured_extractor.py`**: Extracts structured data from documents.
- **`question_classifier.py`**: Classifies user questions.
- **`insurance_tools.py`**: Helper tools for insurance calculations/logic.
- **`policy_metadata.py`**: Manages policy metadata.
- **`knowledge_base_loader.py`**: Utilities for loading the knowledge base.
- **`enhanced_kg_builder.py`**: Builds the knowledge graph.

### Configuration & Data
- **`requirements.txt`**: Python dependencies.
- **`policy_spec.json`**: Specifications for insurance policies.
- **`index.json`**: Main search index.
- **`rag_knowledge_base.json`**: Knowledge base data.
- **`enhanced_extraction_report.json`**: Report from data extraction.
- **`lic_chatbot.db`**: SQLite database file.
- **`faiss_index.bin`**: Vector store index.
- **`embeddings_cache.pt`**: Cache for embeddings.
- **`docs/`**: Directory containing source PDF documents.
- **`templates/`**: HTML templates for the web interface.
- **`claim_uploads/`**: Directory for user-uploaded claim files.
- **`kg/`**: Directory for Knowledge Graph data.
- **`results/`**: Directory for output results.
- **`data/`**: General data directory.

### Scripts (Maintenance & Indexing)
- **`rebuild_enhanced_index.py`**: Script to rebuild the enhanced index.
- **`rebuild_metadata_index.py`**: Script to rebuild the metadata index.

### Documentation
- **`README.md`**: Main project documentation.
- **`project_files.md`**: Project file listing.
- **`HYBRID_ASR_SETUP.md`**: Setup guide for ASR.
- **`SYSTEM_COMPARISON.md`**: System comparison documentation.

### Testing (Keep if actively benchmarking)
- **`benchmark_testing/`**: Directory containing the benchmarking suite.

---

## 🔴 Non-Relevant / Unused Files (Safe to Delete)
These files appear to be backups, templates, temporary test scripts, or old versions.

### Backups & Copies
- **`app (copy).py`**: Backup of app.py.
- **`app.py.backup`**: Backup of app.py.
- **`app.py.bak_refactor`**: Backup of app.py.
- **`hybrid voice copy).py`**: Backup of voice logic.
- **`hybrid_asr v1.py`**: Old version of ASR logic.
- **`rag_engine.py.backup_restore`**: Backup of rag_engine.py.

### Templates & Temporary Scripts
- **`app_fresh.py.template`**: Template file.
- **`extract_policy_names.py`**: Utility script (likely one-off usage).
- **`verify_rag.py`**: Simple verification script (can be deleted if not needed).
- **`inspect_m4t.py`**: Inspection script.
- **`inspect_safetensor.py`**: Inspection script.

### Test Files (Delete if not running these specific unit tests)
- **`test_asr_correction.py`**
- **`test_db.py`**
- **`test_h4_m4t.py`**
- **`test_hf_m4t_ignore.py`**
- **`test_m4t.py`**

---

## ⚠️ Action Required
Please review the "Non-Relevant" list. If you agree, I can proceed to delete these files to clean up the project structure.
