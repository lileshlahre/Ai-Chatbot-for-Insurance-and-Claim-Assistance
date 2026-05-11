# LIC RAG System - Intelligent Insurance Assistant

An advanced Retrieval-Augmented Generation (RAG) system for Life Insurance Corporation of India (LIC) policy information, featuring hybrid voice recognition, multi-agent architecture, and knowledge graph integration.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [System Flowchart](#system-flowchart)
- [Core Modules](#core-modules)
- [RAG Pipeline](#rag-pipeline)
- [Agent System](#agent-system)
- [Voice System](#voice-system)
- [API Endpoints](#api-endpoints)
- [Installation](#installation)
- [Usage](#usage)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           LIC RAG SYSTEM                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                 │
│  │   Frontend   │────▶│   Flask API  │────▶│  Agent Layer │                 │
│  │  (HTML/JS)   │     │   (app.py)   │     │              │                 │
│  └──────────────┘     └──────────────┘     └──────┬───────┘                 │
│                                                    │                         │
│                       ┌────────────────────────────┼────────────────┐       │
│                       │                            │                │       │
│                       ▼                            ▼                ▼       │
│              ┌──────────────┐          ┌──────────────┐    ┌──────────────┐│
│              │  RAG Engine  │          │ Micro-Agents │    │  Voice ASR   ││
│              │              │          │              │    │  (Hybrid)    ││
│              └──────┬───────┘          └──────────────┘    └──────────────┘│
│                     │                                                       │
│     ┌───────────────┼───────────────┬───────────────┐                      │
│     ▼               ▼               ▼               ▼                      │
│ ┌────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐                 │
│ │Embedder│    │ Reranker │    │Knowledge │    │ Self-RAG │                 │
│ │BGE-M3  │    │Cross-Enc │    │  Graph   │    │Validator │                 │
│ └────────┘    └──────────┘    └──────────┘    └──────────┘                 │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## System Flowchart

### Query Processing Flow

```
User Query
    │
    ▼
┌───────────────────┐
│  Query Classifier │ ──────────────────────────────────┐
│  (5 Categories)   │                                   │
└─────────┬─────────┘                                   │
          │                                             │
    ┌─────┴─────┬─────────┬──────────┬────────┐        │
    ▼           ▼         ▼          ▼        ▼        │
┌───────┐  ┌────────┐ ┌───────┐ ┌────────┐ ┌──────┐   │
│POLICY │  │COMPARE │ │ CLAIM │ │GREETING│ │ OOS  │   │
│ INFO  │  │        │ │       │ │        │ │      │   │
└───┬───┘  └───┬────┘ └───┬───┘ └───┬────┘ └──┬───┘   │
    │          │          │         │         │        │
    ▼          ▼          ▼         ▼         ▼        │
┌────────────────────────────────────────────────────┐ │
│              Micro-Agent Orchestrator              │◀┘
└────────────────────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────────────────┐
│                  RAG Pipeline                      │
│  ┌─────────┐  ┌──────────┐  ┌───────────────────┐ │
│  │ Embed   │─▶│ Retrieve │─▶│ Adaptive Routing  │ │
│  │ Query   │  │ Top-K    │  │ + Policy Specs    │ │
│  └─────────┘  └──────────┘  └─────────┬─────────┘ │
│                                       │           │
│  ┌─────────┐  ┌──────────┐  ┌─────────▼─────────┐ │
│  │ Rerank  │◀─│ KG Facts │◀─│ Merge Context     │ │
│  │ Results │  │ Inject   │  │                   │ │
│  └────┬────┘  └──────────┘  └───────────────────┘ │
│       │                                           │
│       ▼                                           │
│  ┌─────────────────────────────────────────────┐  │
│  │           Self-RAG Validation               │  │
│  │  • Relevance Check (0.0 - 1.0)              │  │
│  │  • Hallucination Detection                  │  │
│  │  • Retry on Low Confidence                  │  │
│  └──────────────────┬──────────────────────────┘  │
└─────────────────────┼─────────────────────────────┘
                      │
                      ▼
              ┌───────────────┐
              │  LLM Response │
              │  (Qwen 2.5)   │
              └───────────────┘
                      │
                      ▼
              ┌───────────────┐
              │ Token Counter │ ──▶ "[RESPONSE_TRUNCATED]" if exceeded
              └───────────────┘
                      │
                      ▼
                 User Response
```

---

## Core Modules

### 1. `app.py` - Main Application

Flask web server orchestrating all components.

| Function | Description |
|----------|-------------|
| `load_models()` | Initializes RAG Engine, Audio Models, HybridASR, InsuranceAgent |
| `/ask` | Text query endpoint using InsuranceAgent |
| `/voice_call_interact` | Voice interaction with ASR + TTS |
| `/upload_file` | Document ingestion for RAG indexing |

### 2. `rag_engine.py` - Retrieval Engine

Core RAG implementation with advanced features.

| Component | Method | Description |
|-----------|--------|-------------|
| **Embedder** | `SentenceTransformer('BAAI/bge-m3')` | Dense embeddings for semantic search |
| **Reranker** | `CrossEncoder('BAAI/bge-reranker-v2-m3')` | Re-scores initial results |
| **Chunking** | `smart_chunking_pipeline()` | Semantic + regex fallback chunking |
| **KG Extraction** | `extract_kg_triples()` | Extracts (subject, predicate, object) from text |
| **Self-RAG** | `SelfRAG.validate()` | Validates retrieval relevance (returns 0.0-1.0) |

#### Retrieval Formula

```
S_final(q, d) = (1 - λ) × S_vector(q, d) + λ × (Σ(C_i × 𝕀_i(d)) / k)

Where:
  S_vector = Cosine similarity from embeddings
  λ = Metadata weight (default 0.3)
  C_i = Confidence score for metadata field i
  𝕀_i(d) = 1 if document matches field, 0 otherwise
  k = Number of metadata fields
```

### 3. `langchain_agent.py` - Agent Orchestration

LangChain-based agent with conversation memory.

| Class | Purpose |
|-------|---------|
| `PersistentConversationMemory` | SQLite-backed conversation history |
| `InsuranceAgent` | Main agent with classification + routing |
| `QuestionClassifier` | Categorizes into INFO_FETCH/REASONING/CLAIM/OUT_OF_SCOPE |

### 4. `micro_agents.py` - Specialized Agents

Single-responsibility agents for modular handling.

```
                    ┌─────────────────┐
                    │   RouterAgent   │
                    │  (Classifier)   │
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│  Policy       │   │  Reasoning    │   │   Claim       │
│  Explainer    │   │  Agent        │   │  Assistant    │
│  (RAG+Specs)  │   │  (Compare)    │   │  (Workflow)   │
└───────────────┘   └───────────────┘   └───────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                    ┌────────▼────────┐
                    │  Guardrail     │
                    │  (Off-topic)   │
                    └─────────────────┘
```

| Agent | Responsibility |
|-------|----------------|
| `RouterAgent` | Pattern-based query classification |
| `PolicyExplainerAgent` | Policy info with merged metadata |
| `ReasoningAgent` | Comparisons, eligibility calculations |
| `ClaimAssistantAgent` | Multi-turn claim filing workflow |
| `VoiceInteractionAgent` | ASR correction, TTS formatting |
| `GuardrailAgent` | Rejects off-topic queries |

### 5. `adaptive_router.py` - Soft Routing

Probabilistic metadata matching instead of hard filtering.

| Class | Function |
|-------|----------|
| `MetadataExtractor` | Regex-based extraction (UIN, age, sum assured) |
| `AdaptiveSoftRouter` | Soft scoring with confidence weighting |
| `LLMIntentRouter` | Optional LLM-enhanced entity extraction |

### 6. `hybrid_asr.py` - Voice Recognition

Dual-model ASR with confidence-based selection.

```
Audio Input
     │
     ├──────────────────┬──────────────────┐
     ▼                  ▼                  │
┌──────────┐      ┌──────────┐            │
│ Whisper  │      │ M4T      │            │
│ Medium   │      │ Seamless │            │
└────┬─────┘      └────┬─────┘            │
     │                 │                   │
     ▼                 ▼                   │
┌──────────────────────────────────────┐  │
│       Confidence Scoring             │  │
│  • Word confidence                   │  │
│  • Language detection                │  │
│  • Domain term matching              │  │
└────────────────┬─────────────────────┘  │
                 │                        │
                 ▼                        │
┌────────────────────────────────────┐    │
│   Select Best Transcription        │    │
│   (Higher confidence wins)         │◀───┘
└────────────────┬───────────────────┘
                 │
                 ▼
┌────────────────────────────────────┐
│   LLM Cleanup (Optional)           │
│   Domain-specific corrections      │
└────────────────────────────────────┘
                 │
                 ▼
          Transcribed Text
```

### 7. `database.py` - Persistence Layer

SQLite database for users, policies, claims, and conversation memory.

| Table | Purpose |
|-------|---------|
| `users` | User accounts with authentication |
| `policies` | User's purchased policies |
| `claims` | Claim records and status |
| `conversation_memory` | Cross-session conversation history |

### 8. `self_rag.py` - Validation

Self-Reflective RAG for quality assurance.

```python
def validate(query, context, response):
    # 1. Check if context is relevant to query
    relevance_score = check_relevance(query, context)  # 0.0 - 1.0
    
    # 2. Check if response is grounded in context
    grounding_score = check_grounding(response, context)
    
    # 3. Return validation result
    if relevance_score < 0.5 or grounding_score < 0.5:
        return "low_confidence", retry_with_more_context()
    
    return "validated", response
```

---

## RAG Pipeline

### Document Processing

```
PDF Upload
     │
     ▼
┌─────────────────────┐
│   PDF Extraction    │
│   (PyMuPDF)         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Smart Chunking     │
│  ┌─────────────────┐│
│  │ Semantic Split  ││  ← Uses spaCy sentence boundaries
│  │ (512 tokens)    ││
│  └────────┬────────┘│
│           │         │
│  ┌────────▼────────┐│
│  │ Regex Fallback  ││  ← For poorly formatted docs
│  │ (400 chars)     ││
│  └─────────────────┘│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Metadata Extract   │
│  • Policy name      │
│  • UIN              │
│  • Age limits       │
│  • Sum assured      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  KG Triple Extract  │
│  (Bima Ratna, has,  │
│   min_sum_assured)  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Create Embeddings │
│   (BGE-M3)          │
└──────────┬──────────┘
           │
           ▼
       index.json
```

### Query Processing

1. **Intent Extraction** - Extract policy names, ages, amounts from query
2. **Vector Search** - Retrieve top-k similar chunks
3. **Metadata Boosting** - Apply soft routing formula
4. **Policy Spec Injection** - Add authoritative data from `policy_spec.json`
5. **KG Fact Injection** - Add relevant knowledge graph facts
6. **Reranking** - Cross-encoder reranks results
7. **Context Assembly** - Combine all sources into prompt
8. **LLM Generation** - Generate response with Qwen 2.5
9. **Self-RAG Validation** - Validate and retry if needed

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main UI |
| `/ask` | POST | Text query |
| `/voice_call_interact` | POST | Voice interaction |
| `/upload_file` | POST | Document upload |
| `/login` | POST | User authentication |
| `/policy_catalog` | GET | List all policies |
| `/reload_index` | POST | Rebuild RAG index |

---

## Installation

```bash
# Clone repository
git clone <repo-url>
cd LIC_RAG_System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Run application
python app.py
```

---

## Usage

### Text Query
```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum sum assured for Bima Ratna?"}'
```

### Voice Interaction
Upload audio file to `/voice_call_interact` endpoint.

### Document Upload
```bash
curl -X POST http://localhost:5000/upload_file \
  -F "file=@policy_document.pdf"
```

---

## Configuration

Key settings in `rag_engine.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBED_MODEL` | `BAAI/bge-m3` | Embedding model |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranking model |
| `LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Language model |
| `MAX_TOTAL_TOKENS` | 8192 | Context window |
| `GEN_MAX_NEW_TOKENS` | 2048 | Max response length |
| `metadata_weight` | 0.3 | λ in soft routing formula |

---

## File Structure

```
LIC_RAG_System/
├── app.py                  # Flask application
├── rag_engine.py           # RAG pipeline
├── langchain_agent.py      # Agent orchestration
├── micro_agents.py         # Specialized agents
├── adaptive_router.py      # Soft metadata routing
├── hybrid_asr.py           # Voice recognition
├── self_rag.py             # Validation layer
├── database.py             # SQLite persistence
├── question_classifier.py  # Query classification
├── insurance_tools.py      # Agent tools
├── chat_claim_handler.py   # Claim workflow
├── policy_spec.json        # Authoritative policy data
├── rag_knowledge_base.json # Indexed chunks + metadata
├── index.json              # Document embeddings
├── templates/
│   └── index.html          # Web UI
├── docs/                   # Policy PDFs
└── venv/                   # Virtual environment
```

---

## License

Proprietary - LIC RAG System

---

*Built with ❤️ for LIC Insurance Assistance*
