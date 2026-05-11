import os
import re
import json
import hashlib
import torch
import fitz  # PyMuPDF
import faiss
import numpy as np
import nltk
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread, Lock  # Added Lock for thread safety

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("⚠️ networkx not installed. Graph RAG disabled. Run: pip install networkx")

# Adaptive Soft-Protocol Routing
from adaptive_router import AdaptiveSoftRouter, LLMIntentRouter, SearchResult

# Self-RAG for validated generation
try:
    from self_rag import SelfRAG, create_self_rag
    SELF_RAG_AVAILABLE = True
except ImportError:
    SELF_RAG_AVAILABLE = False
    print("⚠️ Self-RAG module not available, using standard generation")

# Ensure NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download("punkt", quiet=True)

# === CONFIGURATION ===
DOCS_DIR = "docs"
INDEX_PATH = "index.json"
KG_PATH = "kg/lic_kg_triples.json"
EMBEDDINGS_CACHE_PATH = "embeddings_cache.pt"
FAISS_INDEX_PATH = "faiss_index.bin"
POLICY_SPEC_PATH = "policy_spec.json"
GGUF_MODEL_PATH = "models/qwen2.5-3b-instruct-q4_k_m.gguf"  # Added GGUF Path

# Devices (RTX 5050 Optimizations)
USE_CUDA = torch.cuda.is_available()
DEVICE_LLM = "cuda:0" if USE_CUDA else "cpu"
DEVICE_EMBED = "cuda:0" if USE_CUDA else "cpu" 

# Models
GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct" # Fallback reference
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3" 

# Chunking Config
SEMANTIC_THRESHOLD = 0.5
CHUNK_SIZE = 768
MAX_TOTAL_TOKENS = 8192
GEN_MAX_NEW_TOKENS = 512
# We reserve ~24000 chars (approx 6000 tokens) for context, leaving 2000 tokens for the LLM to think
MAX_CONTEXT_CHARS = 24000 


class RagEngine:
    def __init__(self, metadata_weight: float = 0.3, use_soft_routing: bool = True, use_self_rag: bool = True):
        print("🔄 Initializing Optimized RAG Engine (RTX 5050 Aware - GGUF)...")
        self.tokenizer = None
        self.model = None
        self.embedder = None
        self.reranker = None
        self.faiss_index = None
        self.bm25_index = None  # Added for Hybrid Search
        self.docs = []
        self.doc_embeddings = None
        
        # --- GRAPH RAG STATE ---
        self.kg_embeddings = None
        self.kg_facts = []
        self.kg_texts = []
        self.kg_graph = nx.DiGraph() if NETWORKX_AVAILABLE else None
        
        # Thread lock to prevent C++ crashes during concurrent requests
        self.llm_lock = Lock() 
        
        # --- NEW: Semantic Cache ---
        self.semantic_cache_embeddings = []
        self.semantic_cache_responses = []
        self.cache_threshold = 0.95 # 95% similarity triggers instant cache hit
        
        # Soft routing configuration
        self.use_soft_routing = use_soft_routing
        self.metadata_weight = metadata_weight
        self.router = None
        
        # Self-RAG configuration
        self.use_self_rag = use_self_rag and SELF_RAG_AVAILABLE
        self.self_rag = None
        
        # Policy specs for enhanced numerical data
        self.policy_specs = {}
        
        self.load_models()
        self.reload_index()
        self._load_policy_specs()
        
        # Initialize router with LLM if available
        if self.use_soft_routing:
            if self.model is not None and getattr(self, 'tokenizer', None) is not None:
                self.router = LLMIntentRouter(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    metadata_weight=self.metadata_weight
                )
                print("🧭 Adaptive Router initialized with LLM intent extraction")
            else:
                self.router = AdaptiveSoftRouter(metadata_weight=self.metadata_weight)
                print("🧭 Adaptive Router initialized with rule-based intent extraction")

    def _needs_hindi_translation(self, text: str) -> bool:
        """Detects if the query contains Devanagari script or common Hinglish words."""
        # 1. If it contains actual Hindi characters, definitely translate to Hindi
        if any('\u0900' <= c <= '\u097F' for c in text):
            return True
        
        # 2. Strict Hinglish words (Removed ambiguous words like 'me' and 'ho')
        hinglish_words = {'hai', 'kya', 'batao', 'kaise', 'mera', 'mujhe', 'jankari', 'liye', 'ke', 'bare', 'mein', 'hain'}
        words = set(re.findall(r'\b\w+\b', text.lower()))
        
        # If there is a clear Hinglish overlap, trigger Hindi
        if words.intersection(hinglish_words):
            return True
            
        return False

    def check_semantic_cache(self, query: str):
        """Checks if this question was already answered recently."""
        if not self.semantic_cache_embeddings:
            return None
            
        q_emb = self.embedder.encode(query, convert_to_tensor=True)
        cache_embs = torch.stack(self.semantic_cache_embeddings)
        
        # Calculate cosine similarity with all cached queries
        similarities = util.cos_sim(q_emb, cache_embs)[0]
        max_sim, max_idx = torch.max(similarities, dim=0)
        
        if max_sim.item() >= self.cache_threshold:
            print(f"⚡ CACHE HIT! (Similarity: {max_sim.item():.2f}) Bypassing LLM.")
            return self.semantic_cache_responses[max_idx.item()]
        return None

    def add_to_cache(self, query: str, response: str):
        """Stores the response in the semantic cache."""
        q_emb = self.embedder.encode(query, convert_to_tensor=True)
        self.semantic_cache_embeddings.append(q_emb)
        self.semantic_cache_responses.append(response)

    def _load_policy_specs(self):
        """Load policy specifications from policy_spec.json."""
        if os.path.exists(POLICY_SPEC_PATH):
            try:
                with open(POLICY_SPEC_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    policies = data.get('policies', [])
                    for policy in policies:
                        name = policy.get('policy_name', '').lower().strip()
                        if name:
                            self.policy_specs[name] = policy
                            normalized = re.sub(r"['\"\u2019]+", "", name)
                            normalized = re.sub(r"\s+", " ", normalized).strip()
                            self.policy_specs[normalized] = policy
                            short_name = re.sub(r"^lic'?s?\s+", "", normalized).strip()
                            if short_name and short_name != normalized:
                                self.policy_specs[short_name] = policy
                    print(f"📋 Loaded {len(policies)} policy specs from {POLICY_SPEC_PATH}")
            except Exception as e:
                print(f"⚠️ Could not load policy specs: {e}")

    def _match_policy_spec(self, query: str, filename: str = "") -> dict:
        """Match query to policy specs."""
        query_norm = re.sub(r"['\"\u2019]+", "", query.lower())
        query_norm = re.sub(r"\s+", " ", query_norm).strip()
        filename_norm = re.sub(r"['\"\u2019]+", "", filename.lower()) if filename else ""
        filename_norm = re.sub(r"\s+", " ", filename_norm).strip()
        
        for policy_name, spec in self.policy_specs.items():
            if policy_name in query_norm or policy_name in filename_norm:
                return spec
            if spec.get('uin', '').lower() in query_norm:
                return spec
        return None

    def _format_policy_spec(self, spec: dict) -> str:
        """Format policy_spec.json data with PROMINENT labels for LLM."""
        lines = []
        
        # Header with clear priority marker
        lines.append("=" * 60)
        lines.append("AUTHORITATIVE POLICY SPECIFICATION DATA")
        lines.append("(Use this data as the PRIMARY source for all values)")
        lines.append("=" * 60)
        
        # Core Identity - VERY PROMINENT
        policy_name = spec.get('policy_name', 'Unknown')
        policy_type = spec.get('policy_type', 'Not specified')
        uin = spec.get('uin', '')
        
        lines.append(f"\n** POLICY NAME: {policy_name} **")
        lines.append(f"** POLICY TYPE: {policy_type} **")
        if uin:
            lines.append(f"** UIN: {uin} **")
        if spec.get('plan_number'):
            lines.append(f"** Plan Number: {spec['plan_number']} **")
        
        specs = spec.get('specs', {})
        if specs:
            # === SUM ASSURED ===
            lines.append("\n--- SUM ASSURED LIMITS ---")
            
            # Safe parsing for Minimum Sum Assured
            min_sa = specs.get('min_sum_assured')
            if min_sa is not None:
                if isinstance(min_sa, (int, float)):
                    lines.append(f"MINIMUM SUM ASSURED: Rs. {int(min_sa):,}")
                    lines.append(f"(Basic Sum Assured must be at least Rs. {int(min_sa):,})")
                else:
                    lines.append(f"MINIMUM SUM ASSURED: {min_sa}")
            
            # Safe parsing for Maximum Sum Assured
            max_sa = specs.get('max_sum_assured')
            if max_sa is not None:
                if isinstance(max_sa, (int, float)):
                    lines.append(f"MAXIMUM SUM ASSURED: Rs. {int(max_sa):,}")
                else:
                    lines.append(f"MAXIMUM SUM ASSURED: {max_sa}")
            
            # Safe parsing for Sum Assured Multiples
            sam = specs.get('sum_assured_multiples')
            if sam is not None:
                if isinstance(sam, (int, float)):
                    lines.append(f"Sum Assured Multiples: Rs. {int(sam):,}")
                elif isinstance(sam, dict):
                    sam_str = ", ".join([f"{k}: {v}" for k, v in sam.items()])
                    lines.append(f"Sum Assured Multiples: {sam_str}")
                else:
                    lines.append(f"Sum Assured Multiples: {sam}")
            
            # === POLICY TERMS ===
            if specs.get('policy_terms'):
                lines.append("\n--- POLICY TERMS ---")
                terms = specs['policy_terms']
                if isinstance(terms, list):
                    lines.append(f"AVAILABLE POLICY TERMS: {', '.join(str(t) for t in terms)} years")
            
            # === PREMIUM PAYING TERMS ===
            if specs.get('premium_paying_terms'):
                lines.append("\n--- PREMIUM PAYING TERMS ---")
                ppts = specs['premium_paying_terms']
                if isinstance(ppts, dict):
                    for term, ppt in ppts.items():
                        lines.append(f"For {term}-year Policy Term: PREMIUM PAYING TERM = {ppt} years")
                elif isinstance(ppts, list):
                    lines.append(f"PREMIUM PAYING TERMS: {', '.join(str(t) for t in ppts)} years")
            
            # Eligibility nested (Bima Jyoti style)
            eligibility = specs.get('eligibility', {})
            if eligibility and eligibility.get('premium_paying_term_calculation'):
                lines.append("\n--- PREMIUM PAYING TERM ---")
                lines.append(f"Calculation: {eligibility['premium_paying_term_calculation']}")
            
            # === ENTRY AGE ===
            lines.append("\n--- ENTRY AGE LIMITS ---")
            if specs.get('min_entry_age'):
                entry_age = specs['min_entry_age']
                if isinstance(entry_age, dict):
                    for term, age in entry_age.items():
                        term_label = term.replace('_', ' ').replace('year', '-year')
                        lines.append(f"Min Entry Age ({term_label}): {age}")
                else:
                    lines.append(f"MINIMUM ENTRY AGE: {entry_age}")
            
            if specs.get('max_entry_age'):
                max_age = specs['max_entry_age']
                if isinstance(max_age, dict):
                    for term, age in max_age.items():
                        term_label = term.replace('_', ' ').replace('year', '-year')
                        lines.append(f"Max Entry Age ({term_label}): {age} years")
                else:
                    lines.append(f"MAXIMUM ENTRY AGE: {max_age} years")
            
            if eligibility:
                if eligibility.get('min_entry_age'):
                    lines.append(f"MINIMUM ENTRY AGE: {eligibility['min_entry_age']}")
                if eligibility.get('max_entry_age'):
                    lines.append(f"MAXIMUM ENTRY AGE: {eligibility['max_entry_age']} years")
                if eligibility.get('min_maturity_age'):
                    lines.append(f"MINIMUM MATURITY AGE: {eligibility['min_maturity_age']} years")
                if eligibility.get('max_maturity_age'):
                    max_mat = eligibility['max_maturity_age']
                    if isinstance(max_mat, dict):
                        lines.append(f"MAXIMUM MATURITY AGE (Standard): {max_mat.get('standard', 'N/A')} years")
                        if max_mat.get('posp_channel'):
                            lines.append(f"MAXIMUM MATURITY AGE (POSP): {max_mat['posp_channel']} years")
                    else:
                        lines.append(f"MAXIMUM MATURITY AGE: {max_mat} years")
                if eligibility.get('policy_terms'):
                    terms = eligibility['policy_terms']
                    lines.append(f"AVAILABLE POLICY TERMS: {', '.join(str(t) for t in terms)} years")
            
            # === GUARANTEED ADDITIONS ===
            ga = specs.get('guaranteed_additions', {})
            if ga:
                lines.append("\n--- GUARANTEED ADDITIONS ---")
                if isinstance(ga, dict):
                    if ga.get('rate'):
                        lines.append(f"RATE: Rs. {ga['rate']} per Rs. 1000 Basic Sum Assured")
                    if ga.get('unit'):
                        lines.append(f"Unit: {ga['unit']}")
                    if ga.get('frequency'):
                        lines.append(f"Frequency: {ga['frequency']}")
                    if ga.get('condition'):
                        lines.append(f"Condition: {ga['condition']}")
                    if ga.get('years_1_to_5'):
                        lines.append(f"Years 1-5: Rs. {ga['years_1_to_5']} per Rs. 1000 SA")
                    if ga.get('years_6_to_10'):
                        lines.append(f"Years 6-10: Rs. {ga['years_6_to_10']} per Rs. 1000 SA")
                    if ga.get('years_11_to_25'):
                        lines.append(f"Years 11-25: Rs. {ga['years_11_to_25']} per Rs. 1000 SA")
            
            # === SURVIVAL BENEFITS ===
            survival = specs.get('survival_benefit_schedule', [])
            if survival:
                lines.append("\n--- SURVIVAL BENEFITS ---")
                for sb in survival:
                    term = sb.get('term', '')
                    years = sb.get('years', [])
                    pct = sb.get('percentage', '')
                    years_str = ', '.join(str(y) for y in years)
                    lines.append(f"{term}-year term: {pct}% of Basic Sum Assured payable at end of years {years_str}")
            
            # === BENEFITS ===
            payout = specs.get('payout_structure', {})
            if payout:
                lines.append("\n--- BENEFITS ---")
                if payout.get('maturity_benefit'):
                    lines.append(f"MATURITY BENEFIT: {payout['maturity_benefit']}")
                if payout.get('death_benefit'):
                    lines.append(f"DEATH BENEFIT: {payout['death_benefit']}")
                if payout.get('survival_benefit'):
                    lines.append(f"SURVIVAL BENEFIT: {payout['survival_benefit']}")
            
            if specs.get('maturity_benefit') and not payout:
                lines.append("\n--- BENEFITS ---")
                lines.append(f"MATURITY BENEFIT: {specs['maturity_benefit']}")
            if specs.get('death_benefit') and not payout:
                lines.append(f"DEATH BENEFIT: {specs['death_benefit']}")
            
            # === LOAN ===
            ff = specs.get('financial_flexibility', {})
            if ff:
                lines.append("\n--- LOAN FACILITY ---")
                if ff.get('loan_availability'):
                    lines.append(f"Loan Available: {ff['loan_availability']}")
                if ff.get('loan_interest_rate_2024_25'):
                    lines.append(f"Loan Interest Rate (2024-25): {ff['loan_interest_rate_2024_25']}")
            
            loan = specs.get('loan_facility', {})
            if loan:
                lines.append("\n--- LOAN FACILITY ---")
                if loan.get('min_period'):
                    lines.append(f"Loan Available: {loan['min_period']}")
                if loan.get('max_percentage'):
                    pct = loan['max_percentage']
                    if isinstance(pct, dict):
                        lines.append(f"Max Loan (In-force): {pct.get('in_force', 'N/A')}")
                        lines.append(f"Max Loan (Paid-up): {pct.get('paid_up', 'N/A')}")
            
            # === RIDERS ===
            riders = specs.get('riders_available', [])
            if riders:
                lines.append("\n--- RIDERS AVAILABLE ---")
                for rider in riders:
                    lines.append(f"• {rider}")
        
        # === TABLES ===
        tables = spec.get('extracted_tables', {})
        if tables:
            rebates = tables.get('premium_rebates', {})
            if rebates:
                lines.append("\n--- PREMIUM REBATES ---")
                mode_rebate = rebates.get('mode_rebate', {})
                if mode_rebate:
                    lines.append("Payment Mode Rebates:")
                    for mode, rebate in mode_rebate.items():
                        lines.append(f"  {mode.replace('_', ' ').title()}: {rebate}")
                
                hsa_rebate = rebates.get('high_sum_assured_rebate', [])
                if hsa_rebate:
                    lines.append("High Sum Assured Rebates:")
                    for item in hsa_rebate:
                        lines.append(f"  Rs. {item.get('range', 'N/A')}: {item.get('rebate', 'N/A')}")
            
            settlement = tables.get('settlement_option_min_installment', {})
            if settlement:
                lines.append("\n--- SETTLEMENT OPTION MINIMUM INSTALLMENTS ---")
                for mode, amount in settlement.items():
                    lines.append(f"{mode.replace('_', ' ').title()}: Rs. {amount:,}")
            
            surrender = tables.get('surrender_value_factors_sample', {})
            if surrender:
                lines.append("\n--- SURRENDER VALUE FACTORS ---")
                if surrender.get('description'):
                    lines.append(surrender['description'])
                factors = surrender.get('factors', [])
                for f in factors:
                    lines.append(f"  Year {f.get('policy_year', 'N/A')}: {f.get('percent', 0)}% of premiums")
        
        # === POSP ===
        posp = spec.get('posp_restrictions', {})
        if posp:
            lines.append("\n--- POSP CHANNEL RESTRICTIONS ---")
            lines.append("(Apply ONLY to Point of Sales Persons, NOT general public)")
            if posp.get('max_sum_assured'):
                lines.append(f"POSP Max Sum Assured: Rs. {posp['max_sum_assured']:,}")
            if posp.get('max_maturity_age'):
                lines.append(f"POSP Max Maturity Age: {posp['max_maturity_age']} years")
            if 'riders_allowed' in posp:
                lines.append(f"POSP Riders Allowed: {'Yes' if posp['riders_allowed'] else 'No'}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)

    def load_models(self):
        print("🧠 Loading Models (GGUF Optimized for RTX 5050)...")
        self.embedder = SentenceTransformer(EMBED_MODEL, device=DEVICE_EMBED)
        
        try:
            self.reranker = CrossEncoder(RERANK_MODEL, max_length=512, device=DEVICE_EMBED)
        except:
            print("⚠️ Reranker load failed")
            self.reranker = None

        # --- GGUF LLM Initialization via Llama C++ ---
        try:
            from llama_cpp import Llama
            
            if not os.path.exists(GGUF_MODEL_PATH):
                print(f"⚠️ GGUF model not found at {GGUF_MODEL_PATH}. Please ensure the file is downloaded.")
            
            self.model = Llama(
                model_path=GGUF_MODEL_PATH,
                n_ctx=MAX_TOTAL_TOKENS,
                n_gpu_layers=-1, # Offloads ALL layers to RTX 5050 VRAM
                verbose=False
            )
            self.tokenizer = None  # GGUF models handle their own tokenization via llama-cpp
            
            # ✅ RE-ENABLE SELF-RAG
            if self.use_self_rag and SELF_RAG_AVAILABLE:
                try:
                    self.self_rag = create_self_rag(self.model, self.tokenizer, DEVICE_LLM)
                    # Pass the lock to SelfRAG to prevent C++ threading crashes
                    self.self_rag.llm_lock = self.llm_lock 
                    print("🔍 GGUF Self-RAG initialized successfully")
                except Exception as e:
                    print(f"⚠️ Self-RAG failed: {e}")
                    self.self_rag = None
                    
        except ImportError:
            print("❌ llama-cpp-python is not installed. Please run: pip install llama-cpp-python")
        except Exception as e:
            print(f"❌ LLM Load Error: {e}")
            
        # Free up VRAM after loading heavy weights
        if USE_CUDA:
            torch.cuda.empty_cache()

    def chunk_semantic(self, text, filename):
        print(f"🧠 Semantic Chunking {filename}...")
        sentences = nltk.sent_tokenize(text)
        if not sentences:
            return []

        embeddings = self.embedder.encode(sentences, convert_to_tensor=True)
        
        chunks = []
        current_chunk = [sentences[0]]
        current_emb = embeddings[0]
        
        for i in range(1, len(sentences)):
            sim = util.cos_sim(current_emb, embeddings[i]).item()
            current_text_len = len(" ".join(current_chunk))
            
            if sim >= SEMANTIC_THRESHOLD and current_text_len < CHUNK_SIZE:
                current_chunk.append(sentences[i])
                current_emb = (current_emb + embeddings[i]) / 2
            else:
                chunks.append({"text": " ".join(current_chunk), "source": filename, "method": "semantic"})
                current_chunk = [sentences[i]]
                current_emb = embeddings[i]

        if current_chunk:
            chunks.append({"text": " ".join(current_chunk), "source": filename, "method": "semantic"})
        return chunks

    def chunk_regex_fallback(self, text, filename):
        print(f"⚙️ Regex Fallback {filename}...")
        lines = text.splitlines()
        chunks = []
        buffer = []
        current_section = "General"
        page_num = 1
        section_pattern = re.compile(
            r"^(?:Clause\s+)?(\d+\.\s*[A-Za-z]\.?\d*|\d+\.\d+\.\d+|\d+\.\d+|Table\s+\d+|SECTION\s+\d+)\s+[^a-z]",
            re.IGNORECASE | re.MULTILINE
        )

        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            match = section_pattern.match(line)
            if match:
                section = re.sub(r"\s+", " ", match.group(1)).strip()
                if buffer:
                    chunks.append({"text": " ".join(buffer), "source": filename, "section": current_section, "page": page_num, "method": "regex"})
                    buffer = []
                current_section = section
            
            buffer.append(line)
            if len(buffer) > 50:
                chunks.append({"text": " ".join(buffer), "source": filename, "section": current_section, "page": page_num, "method": "regex"})
                buffer = []
                
        if buffer:
            chunks.append({"text": " ".join(buffer), "source": filename, "section": current_section, "page": page_num, "method": "regex"})
        return chunks

    def smart_chunking_pipeline(self, text, filename):
        try:
            chunks = self.chunk_semantic(text, filename)
            if not chunks or len(chunks) < 1:
                raise ValueError("Semantic chunking failed")
            return chunks
        except Exception as e:
            print(f"⚠️ Semantic failed: {e}")
            return self.chunk_regex_fallback(text, filename)

    def extract_kg_triples(self, text, source):
        facts = []
        if "death benefit" in text.lower() and "higher of" in text.lower():
            facts.append({"subject": source, "relation": "hasDeathBenefit", "object": "Higher of 7x AP or 125% SA", "source": source})
        return facts

    def process_file(self, filepath, filename):
        doc = fitz.open(filepath)
        full_text = "\n".join([page.get_text() for page in doc])
        
        facts = self.extract_kg_triples(full_text, filename)
        chunks = self.smart_chunking_pipeline(full_text, filename)
        
        new_index_entries = []
        for i, ch in enumerate(chunks):
            c_name = f"{filename}_c{i}.txt"
            with open(os.path.join(DOCS_DIR, c_name), "w", encoding="utf-8") as f:
                f.write(ch["text"])
            new_index_entries.append({"original_file": filename, "chunk_file": c_name, "text": ch["text"], "method": ch.get("method", "unknown")})
        return new_index_entries, facts

    def _compute_index_hash(self) -> str:
        """Compute a hash of the current index to detect changes."""
        if not self.docs:
            return ""
        hash_input = f"{len(self.docs)}:"
        if self.docs:
            hash_input += self.docs[0].get("text", "")[:100]
            hash_input += self.docs[-1].get("text", "")[:100]
        return hashlib.md5(hash_input.encode()).hexdigest()
    
    def reload_index(self, force_reembed: bool = False):
        if os.path.exists(INDEX_PATH):
            with open(INDEX_PATH, 'r') as f:
                self.docs = json.load(f)
                for d in self.docs:
                    if "text" not in d or not d["text"]:
                        if "chunk_file" in d:
                            p = os.path.join(DOCS_DIR, d["chunk_file"])
                            if os.path.exists(p):
                                with open(p, 'r', encoding='utf-8') as chunk_f:
                                    d["text"] = chunk_f.read()
        
        if self.docs:
            current_hash = self._compute_index_hash()
            cache_valid = False
            
            print("📊 Building BM25 Index for Hybrid Keyword Search...")
            texts = [d.get("text", "") for d in self.docs]
            tokenized_corpus = [t.lower().split() for t in texts]
            self.bm25_index = BM25Okapi(tokenized_corpus)
            
            if not force_reembed and os.path.exists(EMBEDDINGS_CACHE_PATH) and os.path.exists(FAISS_INDEX_PATH):
                try:
                    cache_data = torch.load(EMBEDDINGS_CACHE_PATH, map_location='cpu', weights_only=True)
                    cached_hash = cache_data.get("index_hash", "")
                    cached_embeddings = cache_data.get("embeddings", None)
                    
                    if cached_hash == current_hash and cached_embeddings is not None:
                        self.doc_embeddings = cached_embeddings.numpy() if torch.is_tensor(cached_embeddings) else cached_embeddings
                        self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)
                        cache_valid = True
                        print(f"✅ Loaded cached embeddings for {len(self.docs)} chunks (hash: {current_hash[:8]})")
                except Exception as e:
                    print(f"⚠️ Cache load failed: {e}, will re-embed")
            
            if not cache_valid:
                print(f"📊 Embedding {len(texts)} chunks (this may take a while)...")
                self.doc_embeddings = self.embedder.encode(texts, convert_to_tensor=True)
                self.doc_embeddings = self.doc_embeddings.cpu().numpy()
                
                dim = self.doc_embeddings.shape[1]
                self.faiss_index = faiss.IndexFlatIP(dim)
                faiss.normalize_L2(self.doc_embeddings)
                self.faiss_index.add(self.doc_embeddings)
                
                try:
                    cache_data = {
                        "index_hash": current_hash,
                        "embeddings": torch.tensor(self.doc_embeddings)
                    }
                    torch.save(cache_data, EMBEDDINGS_CACHE_PATH)
                    faiss.write_index(self.faiss_index, FAISS_INDEX_PATH)
                    print(f"💾 Saved embeddings cache (hash: {current_hash[:8]})")
                except Exception as e:
                    print(f"⚠️ Could not save cache: {e}")
            
        # --- GRAPH RAG INITIALIZATION (WITH DICTIONARY FIX) ---
        if os.path.exists(KG_PATH):
            with open(KG_PATH, 'r') as f:
                self.kg_facts = json.load(f).get("facts", [])
                
            if self.kg_graph is not None:
                self.kg_graph.clear()
                for fact in self.kg_facts:
                    subj = fact.get('subject', '')
                    obj = fact.get('object', '')
                    rel = fact.get('relation', '')
                    
                    # Prevent NetworkX crash by converting dicts to strings
                    if isinstance(subj, (dict, list)):
                        subj = json.dumps(subj)
                    else:
                        subj = str(subj)
                        
                    if isinstance(obj, (dict, list)):
                        obj = json.dumps(obj)
                    else:
                        obj = str(obj)
                        
                    if subj and obj and rel:
                        self.kg_graph.add_edge(subj, obj, relation=str(rel))
                print(f"🕸️ Graph RAG built with {len(self.kg_graph.nodes)} nodes and {len(self.kg_graph.edges)} edges.")
                
            if self.kg_facts:
                self.kg_texts = [f"{str(fact.get('subject', ''))} {str(fact.get('relation', ''))} {str(fact.get('object', ''))}" for fact in self.kg_facts]
                self.kg_embeddings = self.embedder.encode(self.kg_texts, convert_to_tensor=True)
        
        if USE_CUDA:
            torch.cuda.empty_cache()

    def expand_query(self, query: str, history: list = []) -> list:
        """
        Uses the local LLM to resolve pronouns from history and generate query variations.
        """
        print(f"🧠 Contextualizing Query: '{query}'")
        
        if not history:
            return [query]

        hist_text = ""
        try:
            hist_lines = []
            for msg in history[-4:]:
                if hasattr(msg, 'content'):
                    role = getattr(msg, 'type', 'user')
                    hist_lines.append(f"{role}: {msg.content}")
                elif isinstance(msg, dict):
                    hist_lines.append(f"{msg.get('role', 'user')}: {msg.get('content', '')}")
            hist_text = "\n".join(hist_lines)
        except Exception as e:
            print(f"History parsing error: {e}")

        # --- CRITICAL FIX: EXPLICIT ENGLISH TRANSLATION & ENTITY MAPPING ---
        system_prompt = """You are a strict search query generator for an LIC Insurance Assistant.
Your task is to rewrite the user's latest query to be a standalone search term.
CRITICAL INSTRUCTIONS:
1. TRANSLATE TO ENGLISH: The database is strictly in English. You MUST translate Hindi/Hinglish policy names to official English spellings.
   - Example Maps: 'बीमा रत्न' or 'भीमा रत्न' -> 'Bima Ratna'. 'जीवन आनंद' -> 'Jeevan Anand'. 'बीमा ज्योति' -> 'Bima Jyoti'.
2. PRONOUN RESOLUTION: If the latest user query uses a pronoun like 'it', 'this', 'this plan', 'that policy', you MUST look at the History and replace the pronoun with the ACTUAL specific policy name.
3. The "resolved_query" MUST explicitly contain the English policy name.
4. Generate 2 English keyword variations of the resolved query.
Output ONLY valid JSON in this format: {"resolved_query": "LIC Bima Ratna details", "variations": ["Bima Ratna purchase process", "Buy Bima Ratna online"]}"""

        user_prompt = f"History:\n{hist_text}\n\nLatest User Query: {query}"
        
        try:
            res = self.generate_json(system_prompt, user_prompt)
            if res and "resolved_query" in res:
                resolved = res["resolved_query"]
                variations = res.get("variations", [])
                final_queries = [resolved] + variations
                
                if query not in final_queries:
                    final_queries.append(query)
                    
                print(f"🔍 RRF Expanded Queries: {final_queries[:3]}")
                return final_queries[:4]
        except Exception as e:
            print(f"⚠️ Query expansion failed: {e}")
        
        return [query]

    def retrieve(self, query, top_k=3, initial_fetch=20, history=None):
        """Enhanced Hybrid Retrieval with Contextual Expansion and Reciprocal Rank Fusion (RRF)."""
        if history is None:
            history = []
            
        # =====================================================================
        # 1. CONTEXTUAL QUERY EXPANSION (RESOLVE PRONOUNS & TRANSLATE TO ENGLISH)
        # =====================================================================
        queries = self.expand_query(query, history)
        primary_query = queries[0]  # This is the AI-resolved English query
            
        # =====================================================================
        # 2. CHECK POLICY SPEC
        # =====================================================================
        policy_spec_context = ""
        matched_spec = self._match_policy_spec(primary_query)
        if matched_spec:
            policy_spec_context = self._format_policy_spec(matched_spec)
            print(f"📋 Policy spec match: {matched_spec.get('policy_name', 'Unknown')}")
        
        # =====================================================================
        # 3. MULTI-HOP GRAPH RAG RETRIEVAL
        # =====================================================================
        kg_res = "No structured facts."
        extracted_kg_facts = set()
        
        if self.kg_graph is not None and len(self.kg_graph.nodes) > 0:
            query_lower = primary_query.lower()
            mentioned_nodes = [n for n in self.kg_graph.nodes if isinstance(n, str) and len(n) > 3 and n.lower() in query_lower]
            
            for start_node in mentioned_nodes:
                ego = nx.ego_graph(self.kg_graph, start_node, radius=2, undirected=True)
                for u, v, data in ego.edges(data=True):
                    extracted_kg_facts.add(f"[{u}] -> {data.get('relation', 'related_to')} -> [{v}]")
        
        if self.kg_embeddings is not None:
            q_emb = self.embedder.encode(primary_query, convert_to_tensor=True)
            hits = util.semantic_search(q_emb, self.kg_embeddings, top_k=3)[0]
            for h in hits:
                if h['score'] > 0.5:
                    extracted_kg_facts.add(self.kg_texts[h['corpus_id']])
                    
        if extracted_kg_facts:
            kg_res = "\n".join(list(extracted_kg_facts)[:10])
                
        text_res = "No document context."
        
        # =====================================================================
        # 4. FAISS / BM25 HYBRID RETRIEVAL OVER ALL VARIATIONS
        # =====================================================================
        if self.faiss_index is not None:
            fetch_count = initial_fetch if self.use_soft_routing else top_k
            raw_hits_dict = {} 
            
            for q in queries:
                q_emb_np = self.embedder.encode(q, convert_to_tensor=True).cpu().numpy().reshape(1, -1)
                faiss.normalize_L2(q_emb_np)
                D, I = self.faiss_index.search(q_emb_np, k=fetch_count)
                
                tokenized_q = q.lower().split()
                bm25_scores = self.bm25_index.get_scores(tokenized_q) if self.bm25_index else []
                top_bm25_indices = np.argsort(bm25_scores)[::-1][:fetch_count] if self.bm25_index else []
                max_bm25 = max(bm25_scores) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0
                
                temp_scores = {}
                for sim_score, doc_idx in zip(D[0], I[0]):
                    if 0 <= doc_idx < len(self.docs):
                        temp_scores[doc_idx] = float(sim_score) * 0.7
                        
                for doc_idx in top_bm25_indices:
                    score = bm25_scores[doc_idx] / max_bm25
                    if doc_idx in temp_scores:
                        temp_scores[doc_idx] += score * 0.3
                    elif 0 <= doc_idx < len(self.docs) and score > 0:
                        temp_scores[doc_idx] = score
                
                ranked_docs = sorted(temp_scores.items(), key=lambda x: x[1], reverse=True)
                for rank, (doc_idx, local_score) in enumerate(ranked_docs):
                    if doc_idx not in raw_hits_dict:
                        raw_hits_dict[doc_idx] = {'doc': self.docs[doc_idx], 'vector_score': 0.0, 'bm25_score': 0.0}
                    raw_hits_dict[doc_idx]['vector_score'] += 1.0 / (rank + 60)

            raw_hits = list(raw_hits_dict.values())
            raw_hits = sorted(raw_hits, key=lambda x: x['vector_score'], reverse=True)[:fetch_count]
            
            seen_files = set()
            for hit in raw_hits:
                doc = hit['doc']
                seen_files.add(doc.get('original_file'))
                if not matched_spec:
                    matched_spec = self._match_policy_spec(primary_query, doc.get('original_file', ''))
                    if matched_spec:
                        policy_spec_context = self._format_policy_spec(matched_spec)
            
            structured_context = []
            files_with_structured_data = set()
            
            for doc in self.docs:
                orig_file = doc.get('original_file')
                if orig_file in seen_files and orig_file not in files_with_structured_data:
                    sd = doc.get('structured_data')
                    meta = doc.get('metadata', {})
                    
                    if sd or meta:
                        summary = self._format_structured_data(sd or {}, meta)
                        if summary.strip():
                            structured_context.append(f"=== POLICY DATA ({orig_file}) ===\n{summary}")
                            files_with_structured_data.add(orig_file)
            
            structured_text = "\n\n".join(structured_context)
            
            ordered_doc_texts = []
            if self.use_soft_routing and self.router is not None and raw_hits:
                router_output = self.router.extract_intent_with_confidence(primary_query)
                search_results = []
                for hit in raw_hits:
                    doc = hit['doc']
                    metadata = doc.get('metadata', {})
                    if not metadata:
                        metadata = {'policy_name': doc.get('original_file', '').replace('.pdf', '').replace('_', ' ')}
                    
                    search_results.append(SearchResult(
                        text=doc.get('text', ''),
                        metadata=metadata,
                        original_file=doc.get('original_file', ''),
                        vector_score=hit['vector_score']
                    ))
                
                scored_results = self.router.score_documents(search_results, router_output)
                
                if self.reranker and len(scored_results) > top_k:
                    top_candidates = scored_results[:top_k * 2]
                    pairs = [[primary_query, r.text] for r in top_candidates]
                    rerank_scores = self.reranker.predict(pairs)
                    
                    max_rerank = max(rerank_scores) if len(rerank_scores) > 0 else 1
                    for r, rs in zip(top_candidates, rerank_scores):
                        normalized_rerank = rs / max_rerank if max_rerank > 0 else 0
                        r.final_score = 0.7 * r.final_score + 0.3 * normalized_rerank
                    
                    scored_results = sorted(top_candidates, key=lambda x: x.final_score, reverse=True)
                
                final_results = scored_results[:top_k]
                ordered_doc_texts = [f"[Source: {r.original_file}] (Score: {r.final_score:.3f})\n{r.text}" for r in final_results]
            else:
                raw_docs = [h['doc'] for h in raw_hits]
                if self.reranker:
                    pairs = [[primary_query, d['text']] for d in raw_docs]
                    scores = self.reranker.predict(pairs)
                    reranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)
                    ordered_doc_texts = [f"[Source: {h[1]['original_file']}]\n{h[1]['text']}" for h in reranked[:top_k]]
                else:
                    sorted_hits = sorted(raw_hits, key=lambda x: x['vector_score'], reverse=True)
                    ordered_doc_texts = [f"[Source: {h['doc']['original_file']}]\n{h['doc']['text']}" for h in sorted_hits[:top_k]]

            char_budget = MAX_CONTEXT_CHARS
            context_parts = []
            
            if policy_spec_context:
                part = f"=== PRIORITY: AUTHORITATIVE POLICY DATA ===\n{policy_spec_context}"
                context_parts.append(part)
                char_budget -= len(part)
                
            if structured_text:
                part = f"=== ADDITIONAL STRUCTURED DATA ===\n{structured_text}"
                context_parts.append(part)
                char_budget -= len(part)
                
            culled_raw_docs = []
            for doc_text in ordered_doc_texts:
                if char_budget - len(doc_text) > 0:
                    culled_raw_docs.append(doc_text)
                    char_budget -= len(doc_text)
                else:
                    print(f"✂️ Semantic Culling: Dropped lowest-ranked chunks to preserve JSON/Sentence integrity. ({char_budget} chars remaining in budget)")
                    break 
            
            if culled_raw_docs:
                context_parts.append("=== RAW DOCUMENT EXCERPTS ===\n" + "\n\n".join(culled_raw_docs))
                
            text_res = "\n\n".join(context_parts)

        return f"KG FACTS (MULTI-HOP GRAPH):\n{kg_res}\n\nDOCS:\n{text_res}"
    
    def _format_structured_data(self, sd, meta):
        lines = []
        if meta.get('policy_name'): lines.append(f"Policy Name: {meta['policy_name']}")
        if meta.get('uin'): lines.append(f"UIN: {meta['uin']}")
        if meta.get('policy_type'): lines.append(f"Policy Type: {meta['policy_type']}")
            
        elig = sd.get('eligibility') or {}
        if elig:
            lines.append("\n--- ELIGIBILITY ---")
            if elig.get('min_entry_age') is not None: lines.append(f"• Min Entry Age: {elig['min_entry_age']} years")
            if elig.get('max_entry_age') is not None: lines.append(f"• Max Entry Age: {elig['max_entry_age']} years")
            if elig.get('min_sum_assured') is not None: lines.append(f"• Min Sum Assured: Rs. {elig['min_sum_assured']:,}")
            max_sa = elig.get('max_sum_assured')
            if max_sa == "No Limit" or max_sa is None: lines.append(f"• Max Sum Assured: No Limit")
            elif isinstance(max_sa, (int, float)): lines.append(f"• Max Sum Assured: Rs. {int(max_sa):,}")
            if elig.get('policy_terms'): lines.append(f"• Policy Terms: {', '.join(str(t) for t in elig['policy_terms'])} years")
            has_posp = elig.get('posp_max_sum_assured') or elig.get('posp_max_entry_age')
            if has_posp:
                lines.append("\n--- POSP RESTRICTIONS ---")
                if elig.get('posp_max_sum_assured'): lines.append(f"• POSP Max Sum Assured: Rs. {elig['posp_max_sum_assured']:,}")
                if elig.get('posp_max_entry_age'): lines.append(f"• POSP Max Entry Age: {elig['posp_max_entry_age']} years")
        
        dbf = sd.get('death_benefit_formula')
        if dbf and dbf.get('formula'):
            lines.append(f"\n--- DEATH BENEFIT ---")
            lines.append(f"Formula: {dbf['formula']}")
        
        if sd.get('maturity_benefit'):
            lines.append(f"\n--- MATURITY BENEFIT ---")
            lines.append(sd['maturity_benefit'])
        
        gas = sd.get('guaranteed_additions')
        if gas:
            lines.append(f"\n--- GUARANTEED ADDITIONS ---")
            for ga in gas: lines.append(f"• {ga.get('years', '')}: {ga.get('rate_per_1000', '')} per 1000 SA")
        
        return "\n".join(lines)

    def generate_json(self, system_prompt: str, user_prompt: str):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        try:
            with self.llm_lock:
                response = self.model.create_chat_completion(
                    messages=messages,
                    max_tokens=GEN_MAX_NEW_TOKENS,
                    temperature=0.1,
                    response_format={"type": "json_object"}
                )
                return json.loads(response['choices'][0]['message']['content'])
        except Exception as e:
            print(f"JSON Generation error: {e}")
            return {}

    def chat_stream_validated(self, query, context="", history=[]):
        cached_ans = self.check_semantic_cache(query)
        if cached_ans:
            for chunk in cached_ans.split(" "): yield chunk + " "
            return

        if not context:
            context = self.retrieve(query, history=history)

        while history and sum(len(str(m.get('content', ''))) if isinstance(m, dict) else len(str(getattr(m, 'content', ''))) for m in history) > 4000:
            print("✂️ Dynamic Scaling: Evicting oldest history turn to preserve reasoning space.")
            history.pop(0)

        # --- 2-STEP TRANSLATION PIPELINE ---
        needs_hindi = self._needs_hindi_translation(query)

        if self.use_self_rag and self.self_rag is not None and not needs_hindi:
            full_response = ""
            for token in self.self_rag.chat_stream_validated(query, context, history):
                full_response += token
                yield token
            self.add_to_cache(query, full_response)
            return
        
        # Step 1: Base English Prompt (Ensures perfect reasoning without looping)
        eng_system_prompt = (
            "You are an expert LIC Assistant. Use the Context below to answer accurately.\n"
            "IMPORTANT RULES:\n"
            "1. STRICT BULLET POINTS: You MUST format your entire answer using short bullet points.\n"
            "2. LANGUAGE: You MUST reply entirely in pure ENGLISH, regardless of the user's language.\n"
            "3. CONCISENESS: Do not repeat yourself. Keep it brief and structured.\n\n"
            f"Context:\n{context}"
        )
        
        messages = [{"role": "system", "content": eng_system_prompt}]
        for msg in history: messages.append(msg)
        messages.append({"role": "user", "content": query})
        
        try:
            with self.llm_lock:
                if needs_hindi:
                    print("🌐 Hindi Detected: Triggering 2-Step Translation Pipeline")
                    # Step 1: Generate English Answer (Fast, Non-Streaming)
                    eng_response = self.model.create_chat_completion(
                        messages=messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.1,
                        top_p=0.85
                    )
                    english_answer = eng_response['choices'][0]['message']['content']
                    
                    # Step 2: Translate to Hindi (Streaming)
                    trans_system_prompt = (
                        "You are an expert English to Hindi translator. Translate the provided English text into natural, fluent Hindi (Devanagari script).\n"
                        "CRITICAL VOCABULARY RULE: Use these EXACT spellings and do not translate them literally: "
                        "'Policy' = 'पॉलिसी' (NEVER 'पोलिस'), 'Money Back' = 'मनी बैक', "
                        "'Premium' = 'प्रीमियम', 'Sum Assured' = 'सम एश्योर्ड', 'Maturity' = 'मैच्योरिटी', "
                        "'Death Benefit' = 'डेथ बेनिफिट', 'Term' = 'टर्म'.\n"
                        "CRITICAL NUMBER RULE: Format large numbers using Indian Lakhs/Crores.\n"
                        "CRITICAL RULE: Maintain the bullet point format exactly. DO NOT repeat sentences."
                    )
                    trans_messages = [
                        {"role": "system", "content": trans_system_prompt},
                        {"role": "user", "content": f"Translate the following text to Hindi:\n\n{english_answer}"}
                    ]
                    
                    streamer = self.model.create_chat_completion(
                        messages=trans_messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.1,
                        top_p=0.85,
                        frequency_penalty=0.2, 
                        presence_penalty=0.2,  
                        stream=True
                    )
                else:
                    # STANDARD FLOW for English (Streaming)
                    streamer = self.model.create_chat_completion(
                        messages=messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.2,
                        top_p=0.85,
                        frequency_penalty=0.1, 
                        presence_penalty=0.1,  
                        stream=True
                    )

                output_tokens = 0
                full_response = ""
                for chunk in streamer:
                    delta = chunk['choices'][0]['delta']
                    if 'content' in delta:
                        output_tokens += 1
                        full_response += delta['content']
                        yield delta['content']
                        
                if output_tokens >= GEN_MAX_NEW_TOKENS - 10:
                    full_response += "\n\n[RESPONSE_TRUNCATED]"
                    yield "\n\n[RESPONSE_TRUNCATED]"
                
                self.add_to_cache(query, full_response)
        except Exception as e:
            print(f"Generation error: {e}")
            yield "I encountered an error generating the response."
    
    def chat_with_validation(self, query, history=[]):
        context = self.retrieve(query, history=history)
        
        while history and sum(len(str(m.get('content', ''))) if isinstance(m, dict) else len(str(getattr(m, 'content', ''))) for m in history) > 4000:
            history.pop(0)

        needs_hindi = self._needs_hindi_translation(query)

        if self.use_self_rag and self.self_rag is not None and not needs_hindi:
            res = self.self_rag.generate_with_validation(query, context, history)
            return {"answer": res.answer, "confidence": res.confidence, "validation_passed": res.validation_passed, "regeneration_count": 0}
        
        eng_system_prompt = (
            "You are an expert LIC Assistant. Use the Context below to answer accurately.\n"
            "IMPORTANT RULES:\n"
            "1. STRICT BULLET POINTS: You MUST format your entire answer using short bullet points.\n"
            "2. LANGUAGE: You MUST reply entirely in pure ENGLISH.\n"
            "3. CONCISENESS: Do not repeat yourself. Keep it brief and structured.\n\n"
            f"Context:\n{context}"
        )
        
        messages = [{"role": "system", "content": eng_system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": query})
        
        try:
            with self.llm_lock:
                if needs_hindi:
                    eng_response = self.model.create_chat_completion(
                        messages=messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.1,
                        top_p=0.85
                    )
                    english_answer = eng_response['choices'][0]['message']['content']
                    
                    trans_system_prompt = (
                        "You are an expert English to Hindi translator. Translate the provided English text into natural, fluent Hindi (Devanagari script).\n"
                        "CRITICAL VOCABULARY RULE: Use these EXACT spellings and do not translate them literally: "
                        "'Policy' = 'पॉलिसी' (NEVER 'पोलिस'), 'Money Back' = 'मनी बैक', "
                        "'Premium' = 'प्रीमियम', 'Sum Assured' = 'सम एश्योर्ड', 'Maturity' = 'मैच्योरिटी', "
                        "'Death Benefit' = 'डेथ बेनिफिट', 'Term' = 'टर्म'.\n"
                        "CRITICAL NUMBER RULE: Format large numbers using Indian Lakhs/Crores.\n"
                        "CRITICAL RULE: Maintain the bullet points exactly. DO NOT repeat sentences."
                    )
                    trans_messages = [
                        {"role": "system", "content": trans_system_prompt},
                        {"role": "user", "content": f"Translate the following text to Hindi:\n\n{english_answer}"}
                    ]
                    
                    response = self.model.create_chat_completion(
                        messages=trans_messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.1,
                        top_p=0.85,
                        frequency_penalty=0.2,
                        presence_penalty=0.2
                    )
                    answer = response['choices'][0]['message']['content']
                else:
                    response = self.model.create_chat_completion(
                        messages=messages, 
                        max_tokens=GEN_MAX_NEW_TOKENS, 
                        temperature=0.2,
                        top_p=0.85,
                        frequency_penalty=0.1,
                        presence_penalty=0.1
                    )
                    answer = response['choices'][0]['message']['content']
        except Exception as e:
            answer = "I encountered an error generating the response."
        
        return {"answer": answer, "confidence": 0.7, "validation_passed": None, "regeneration_count": 0}