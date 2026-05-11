# System Comparison: LIC RAG vs T²-RAGBench

## Quick Answer

**No, the benchmark system does NOT use your soft routing.** Here's why and what each system does:

## LIC RAG System (Your Main Project)

### Advanced Features ✨

1. **Adaptive Soft-Protocol Routing** (`adaptive_router.py`)
   - Extracts metadata from queries (age, policy type, sum assured)
   - Scores documents using confidence-weighted formul a
   - Formula: `S = (1-λ)·Vector + λ·Metadata` where λ=0.7
   - **Smart**: Uses metadata when confident, falls back to vector search when uncertain

2. **Conversation State Management** (`conversation_router.py`)
   - Tracks multi-turn dialogues
   - Manages purchase flows (collects age, term, sum assured step-by-step)
   - Handles claim submissions
   - Routes to appropriate handlers based on intent

3. **Channel-Aware Eligibility** (`structured_extractor.py`)
   - Separates standard rules from POSP exceptions
   - Prevents "last write wins" problem
   - Prioritizes correct eligibility based on user channel

4. **Voice AI with ASR Correction** (`hybrid_asr.py`, `asr_correction.py`)
   - Whisper Medium v3 + M4T fallback
   - Corrects policy name mistranslations
   - Example: "Life Free" → "Jeevan Azad"

5. **Knowledge Graph Enhancement** (`enhanced_kg_builder.py`)
   - Policy relationships (triple-based)
   - Semantic fact retrieval

### Purpose
Production LIC insurance assistance system with advanced conversational AI and intelligent routing.

---

## T²-RAGBench System (Benchmark Testing)

### Standard Features 📊

1. **Hybrid Retrieval** (`retrieval_engine.py`)
   - BM25 (40%) + Dense embeddings (60%)
   - **No metadata routing** - just raw similarity scores
   - No adaptive logic or confidence scoring

2. **Structured Generation** (`generation_engine.py`)
   - LLM with JSON output (reasoning + formula)
   - Uses official T²-RAGBench prompts
   - No conversation state

3. **Standardized Evaluation** (`evaluation_metrics.py`)
   - MRR@3: Retrieval quality
   - Number Match: Answer accuracy
   - Objective metrics

### Purpose
Standardized test to measure raw RAG performance on financial QA dataset (not LIC-specific).

---

## Key Differences

| Feature | LIC RAG System | T²-RAGBench |
|---------|----------------|-------------|
| **Routing** | ✅ Adaptive soft routing with metadata | ❌ Standard hybrid search only |
| **Conversation** | ✅ Multi-turn state management | ❌ Single-turn QA |
| **Voice** | ✅ ASR with policy name correction | ❌ No voice features |
| **Domain** | LIC insurance policies (Indian) | Financial reports (generic) |
| **Purpose** | Production assistance system | Benchmark testing |
| **Eligibility** | ✅ Channel-aware rules | ❌ Not applicable |
| **Knowledge Graph** | ✅ Policy relationships | ❌ Not used |
| **Metadata Extraction** | ✅ Confidence-scored extraction | ❌ Not used |

---

## Why Benchmark Doesn't Use Soft Routing

### 1. **Standardization**
- Benchmark should measure **core RAG capabilities**
- Must be comparable across different systems
- Advanced features like soft routing are system-specific

### 2. **Dataset Mismatch**
- T²-RAGBench is **financial QA**, not insurance policies
- No policy metadata (age, term, sum assured) in dataset
- Questions are about revenue, percentages, financial metrics

### 3. **Fair Comparison**
- Paper's baseline uses standard hybrid retrieval
- Adding soft routing would make results incomparable
- Goal is to measure retrieval + generation, not routing logic

---

## What Each System Tests

### LIC RAG System Tests
✅ Can it understand LIC policy queries?  
✅ Can it route intelligently based on metadata?  
✅ Can it handle conversations?  
✅ Can it correct voice input errors?  
✅ Can it assist with purchase/claim flows?  

### T²-RAGBench Tests
✅ Can it find the right document from 9,095 docs?  
✅ Can it extract numbers from tables + text?  
✅ Can it compute formulas correctly?  
✅ Can it reason through financial questions?  

---

## Both Systems Share

1. **Hybrid Retrieval** - BM25 + Dense embeddings
2. **Same LLM** - Qwen2.5-3B-Instruct
3. **Cross-Encoder Reranking** (LIC has it, benchmark doesn't)
4. **Embedding Model** - Can test both BGE-M3 and E5-Large

---

## Should Benchmark Use Soft Routing?

### ❌ No, and here's why:

1. **T²-RAGBench dataset has no metadata fields**
   - No "age", "policy type", "sum assured" to extract
   - Questions are generic financial QA

2. **Defeats benchmark purpose**
   - Benchmark measures **baseline capabilities**
   - Soft routing is an **enhancement** specific to your domain

3. **Can't extract confidence scores**
   - Financial questions don't have structured metadata
   - "What was the revenue change?" has no age/term/etc.

### ✅ What You CAN Do:

Test your embedding model choices:
```bash
# Paper's embedder
python run_benchmark.py --mode sample

# Your system's embedder
python run_benchmark.py --mode sample --use-bge-m3
```

This shows if BGE-M3 is as good as E5-Large for financial QA.

---

## Bottom Line

**LIC RAG System**: Advanced, domain-specific, production-ready insurance assistant  
**T²-RAGBench**: Standardized test measuring raw retrieval + generation on financial QA

Think of it like:
- **LIC System** = Your full car with autopilot, cruise control, lane assist
- **Benchmark** = Standardized track test measuring just engine power and handling

Both are useful, but for different purposes! 🚗

---

## When to Use Each

### Use LIC RAG System when:
- Answering customer questions about LIC policies
- Processing policy purchases
- Handling claims
- Providing voice assistance
- Production deployment

### Use T²-RAGBench when:
- Testing retrieval improvements
- Comparing embedding models
- Evaluating LLM changes
- Tracking RAG performance over time
- Comparing with other systems objectively

---

## Files to Check

### LIC System Features
- `README.md` - Full LIC system documentation
- `adaptive_router.py` - Soft routing implementation
- `conversation_router.py` - Dialog management

### Benchmark System
- `benchmark_testing/README.md` - Benchmark documentation
- `benchmark_testing/retrieval_engine.py` - Standard hybrid retrieval
- `benchmark_testing/SUMMARY.md` - Quick reference
