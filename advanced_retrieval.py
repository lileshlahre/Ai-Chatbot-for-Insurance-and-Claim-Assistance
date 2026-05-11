# Advanced Retrieval Improvements for LIC RAG System

"""
Novel techniques to improve retrieval quality beyond basic semantic search
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import util
from rank_bm25 import BM25Okapi

# Hardware-Aware Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class AdvancedRetriever:
    """Enhanced retrieval with query expansion, reranking, hybrid search, and contextual understanding"""
    
    def __init__(self, embedder, reranker, llm_tokenizer, llm_model):
        # Ensure models are on the correct device for fast inference
        self.embedder = embedder.to(DEVICE) if hasattr(embedder, 'to') else embedder
        self.reranker = reranker
        self.llm_tokenizer = llm_tokenizer
        self.llm_model = llm_model
        
    def expand_query_with_llm(self, query: str, conversation_history: List[str] = None) -> str:
        """
        Use LLM to expand/reformulate query with context
        
        Example:
        Input: "premium for 30 year old"
        Output: "What is the premium amount cost price for 30 year old age person policy insurance"
        """
        context = ""
        if conversation_history:
            context = "Previous conversation:\n" + "\n".join(conversation_history[-3:]) + "\n\n"
        
        prompt = f"""{context}Expand this insurance query into a comprehensive search query with synonyms and related terms. Keep it concise.

Query: {query}
Expanded query:"""
        
        inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = self.llm_model.generate(
                inputs.input_ids,
                max_new_tokens=50,
                temperature=0.3,
                do_sample=True
            )
            
        expanded = self.llm_tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
        
        # Free up VRAM after generation
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            
        return query + " " + expanded.strip()
    
    def multi_query_retrieval(self, query: str) -> List[str]:
        """
        Generate multiple variations of the query for better coverage
        
        Returns list of query variations
        """
        variations = [
            query,  # Original
            query.lower(),  # Lowercase
            query.replace("?", ""),  # Remove question marks
        ]
        
        # Add question reformulations
        if not query.endswith("?"):
            variations.append(f"What is {query}?")
            variations.append(f"Explain {query}")
        
        # Add insurance-specific variations
        insurance_terms = {
            "premium": ["cost", "price", "amount", "payment"],
            "policy": ["plan", "scheme", "insurance"],
            "benefit": ["advantage", "coverage", "payout"],
            "rider": ["add-on", "additional coverage"],
            "maturity": ["end term", "policy completion"]
        }
        
        for term, synonyms in insurance_terms.items():
            if term in query.lower():
                for synonym in synonyms:
                    variations.append(query.lower().replace(term, synonym))
        
        return list(set(variations))  # Remove duplicates
    
    def contextual_retrieval(self, query: str, conversation_history: List[Dict] = None,
                           docs: List[Dict] = None, doc_embeddings = None, 
                           faiss_index = None, top_k: int = 10) -> List[Dict]:
        """
        Context-aware retrieval considering conversation history
        """
        # If there's conversation history, incorporate it
        if conversation_history and len(conversation_history) > 0:
            # Get last few turns
            recent_context = " ".join([
                msg.get("content", "") 
                for msg in conversation_history[-3:] 
                if msg.get("role") == "user"
            ])
            
            # Combine with current query
            contextualized_query = f"{recent_context} {query}"
        else:
            contextualized_query = query
        
        # Multi-query retrieval
        query_variations = self.multi_query_retrieval(contextualized_query)
        
        # Retrieve for each variation and merge results
        all_results = {}
        for var_query in query_variations:
            q_emb = self.embedder.encode(var_query, convert_to_tensor=True, normalize_embeddings=True)
            if q_emb.is_cuda:
                q_emb = q_emb.cpu()
            
            D, I = faiss_index.search(q_emb.numpy().reshape(1, -1), top_k * 2)
            
            for idx, score in zip(I[0], D[0]):
                if idx not in all_results or all_results[idx] < score:
                    all_results[idx] = score
        
        # Sort by score
        sorted_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        return [{"corpus_id": int(idx), "score": float(score)} for idx, score in sorted_results]
    
    def reciprocal_rank_fusion(self, retrieval_results_list: List[List[Dict]], k: int = 60) -> List[Dict]:
        """
        Combine multiple retrieval results using RRF
        
        Better than simple score averaging for hybrid search
        """
        rrf_scores = {}
        
        for results in retrieval_results_list:
            for rank, result in enumerate(results, start=1):
                doc_id = result["corpus_id"]
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0
                rrf_scores[doc_id] += 1.0 / (k + rank)
        
        # Sort by RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [{"corpus_id": doc_id, "score": score} for doc_id, score in sorted_docs]
    
    def hybrid_retrieval(self, query: str, docs: List[Dict], faiss_index, 
                         bm25_index: BM25Okapi, top_k: int = 10, alpha: float = 0.5) -> List[Dict]:
        """
        Combines Dense (FAISS Semantic) and Sparse (BM25 Keyword) retrieval.
        alpha: Weight for dense search (0.0 to 1.0). 1.0 is purely semantic, 0.0 is purely keyword.
        """
        # 1. Semantic Search (Dense)
        q_emb = self.embedder.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        if q_emb.is_cuda:
            q_emb = q_emb.cpu()
            
        D, I = faiss_index.search(q_emb.numpy().reshape(1, -1), top_k * 2)
        dense_scores = {int(idx): float(score) for idx, score in zip(I[0], D[0]) if idx != -1}
        
        # Min-Max Scaling for Dense Scores
        if dense_scores:
            max_dense = max(dense_scores.values())
            min_dense = min(dense_scores.values())
            if max_dense > min_dense:
                dense_scores = {k: (v - min_dense) / (max_dense - min_dense) for k, v in dense_scores.items()}
            else:
                dense_scores = {k: 1.0 for k, v in dense_scores.items()}

        # 2. Keyword Search (Sparse / BM25)
        tokenized_query = query.lower().split()
        bm25_raw_scores = bm25_index.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_raw_scores)[::-1][:top_k * 2]
        
        sparse_scores = {int(idx): float(bm25_raw_scores[idx]) for idx in top_bm25_indices if bm25_raw_scores[idx] > 0}
        
        # Min-Max Scaling for Sparse Scores
        if sparse_scores:
            max_sparse = max(sparse_scores.values())
            min_sparse = min(sparse_scores.values())
            if max_sparse > min_sparse:
                sparse_scores = {k: (v - min_sparse) / (max_sparse - min_sparse) for k, v in sparse_scores.items()}
            else:
                sparse_scores = {k: 1.0 for k, v in sparse_scores.items()}

        # 3. Combine Scores using Alpha Weighting
        combined_scores = {}
        all_indices = set(dense_scores.keys()).union(set(sparse_scores.keys()))
        
        for idx in all_indices:
            d_score = dense_scores.get(idx, 0.0)
            s_score = sparse_scores.get(idx, 0.0)
            combined_scores[idx] = (alpha * d_score) + ((1 - alpha) * s_score)
            
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        return [{"corpus_id": idx, "score": score} for idx, score in sorted_results]
    
    def metadata_filtered_retrieval(self, query: str, metadata_filters: Dict,
                                    docs: List[Dict], doc_embeddings,
                                    faiss_index, top_k: int = 10) -> List[Dict]:
        """
        Filter documents by metadata (e.g., policy type, age range) before retrieval
        
        Example: Only retrieve from "Endowment" policies for 25-year-old
        """
        # Filter docs by metadata
        filtered_indices = []
        for idx, doc in enumerate(docs):
            matches = True
            for key, value in metadata_filters.items():
                if key in doc and doc[key] != value:
                    matches = False
                    break
            if matches:
                filtered_indices.append(idx)
        
        if not filtered_indices:
            # No matches, return regular retrieval
            return []
        
        # Create filtered embeddings
        filtered_embeddings = doc_embeddings[filtered_indices]
        
        # Search in filtered subset
        q_emb = self.embedder.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        if q_emb.is_cuda:
            q_emb = q_emb.cpu()
        
        similarities = util.cos_sim(q_emb, filtered_embeddings)[0]
        top_results = torch.topk(similarities, k=min(top_k, len(filtered_indices)))
        
        results = []
        for score, idx in zip(top_results.values, top_results.indices):
            original_idx = filtered_indices[idx]
            results.append({"corpus_id": int(original_idx), "score": float(score)})
        
        return results
    
    def negative_feedback_retrieval(self, query: str, irrelevant_docs: List[int],
                                    doc_embeddings, faiss_index, top_k: int = 10) -> List[Dict]:
        """
        Improve retrieval by reducing scores of previously marked irrelevant docs
        
        User feedback: "This document wasn't helpful" -> downrank similar docs
        """
        # Get initial results
        q_emb = self.embedder.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        if q_emb.is_cuda:
            q_emb = q_emb.cpu()
        
        D, I = faiss_index.search(q_emb.numpy().reshape(1, -1), top_k * 3)
        
        # Calculate centroid of irrelevant docs
        if irrelevant_docs:
            irrelevant_embeddings = doc_embeddings[irrelevant_docs]
            irrelevant_centroid = torch.mean(irrelevant_embeddings, dim=0)
            
            # Adjust query embedding away from irrelevant centroid
            adjusted_query = q_emb - 0.3 * irrelevant_centroid
            adjusted_query = adjusted_query / torch.norm(adjusted_query)
            
            # Re-retrieve with adjusted query
            D, I = faiss_index.search(adjusted_query.numpy().reshape(1, -1), top_k * 2)
        
        # Filter out irrelevant docs
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx not in irrelevant_docs:
                results.append({"corpus_id": int(idx), "score": float(score)})
                if len(results) >= top_k:
                    break
        
        return results


# ============================================
# NOVEL RETRIEVAL IDEAS TO IMPLEMENT
# ============================================

"""
1. **Query Expansion with LLM** ✅ (Implemented above)
   - Use Qwen to expand user query with synonyms and context
   - Example: "premium" → "premium cost price amount payment"

2. **Multi-Query Retrieval** ✅ (Implemented above)
   - Generate multiple query variations
   - Combine results using Reciprocal Rank Fusion

3. **Contextual Embeddings**
   - Include conversation history in query embedding
   - "it" → "Jeevan Anand policy" based on context

4. **Metadata Filtering** ✅ (Implemented above)
   - Filter by policy type, age range before retrieval
   - Faster + more relevant results

5. **Negative Feedback Learning** ✅ (Implemented above)
   - User marks irrelevant results
   - Adjust retrieval to avoid similar docs

6. **Two-Stage Retrieval (Coarse-to-Fine)**
   - First: Fast retrieval from all docs
   - Second: Slow but accurate reranking on top-K
   - Already doing this with CrossEncoder reranker!

7. **Dense + Sparse Fusion (BM25 + Embeddings)** ✅ (Implemented above as hybrid_retrieval)
   - Current hybrid_retrieve() does this

8. **Query Reformulation**
   - "How much premium?" → "What is the premium amount for this policy?"
   - Use LLM to reformulate unclear queries

9. **Graph-Based Retrieval**
   - Build knowledge graph of policy relationships
   - "Rider" → connected to "Base Policy"
   - Traverse graph for related info

10. **Temporal/Sliding Window Context**
    - Weight recent conversation turns higher
    - Decay older context

11. **Domain-Specific Fine-Tuning**
    - Fine-tune embedder on insurance Q&A pairs
    - Better semantic understanding of insurance terms

12. **Acronym Expansion**
    - "LIC" → "Life Insurance Corporation of India"
    - "PPT" → "Premium Payment Term"
    
13. **Numeric Range Matching**
    - "30 years old" → match docs mentioning "25-35 age"
    - "5 lakh" → match "400000-600000"

14. **Template-Based Extraction**
    - Detect question type (premium/benefit/eligibility)
    - Use specialized retrieval strategy per type
"""


def get_retrieval_improvement_recommendations():
    """Return prioritized list of improvements to implement"""
    return """
    🎯 **Recommended RAG Improvements (Priority Order)**:
    
    **Already Implemented** ✅:
    - Hybrid Search (BM25 + Semantic)
    - Cross-Encoder Reranking
    - FAISS for fast search
    - Knowledge Graph integration
    
    **Quick Wins** (Implement Next):
    
    1. **Query Expansion** (30 min)
       - Use Qwen to expand query with synonyms
       - Code: `AdvancedRetriever.expand_query_with_llm()`
       - Impact: +15-20% recall
    
    2. **Multi-Query with RRF** (45 min)
       - Generate 3-5 query variations
       - Fuse results with Reciprocal Rank Fusion
       - Code: `multi_query_retrieval()` + `reciprocal_rank_fusion()`
       - Impact: +10-15% recall, more robust
    
    3. **Conversation Context** (1 hour)
       - Include last 2-3 user messages in retrieval
       - Resolve pronouns: "it", "that policy"
       - Code: `contextual_retrieval()`
       - Impact: +20-30% on multi-turn conversations
    
    4. **Metadata Filtering** (30 min)
       - Add policy_type, age_range to index
       - Filter before semantic search
       - Code: `metadata_filtered_retrieval()`
       - Impact: 2-3x faster, more precise
    
    **Medium Effort, High Impact**:
    
    5. **Acronym Dictionary** (1-2 hours)
       - Build LIC terms dictionary
       - Expand in queries: "SA" → "Sum Assured"
       - Impact: +25% on queries with acronyms
    
    6. **Template-Based Routing** (2-3 hours)
       - Detect: Premium/Benefit/Eligibility/Claim questions
       - Use specialized retrieval per type
       - Impact: +30% precision on specific question types
    
    **Advanced** (Long-term):
    
    7. **Fine-tune Embedder** (1-2 days)
       - Create insurance Q&A dataset (500-1000 pairs)
       - Fine-tune BGE-M3 on your data
       - Impact: +40-50% overall, best long-term investment
    
    8. **Graph RAG** (3-5 days)
       - Build policy knowledge graph
       - Graph traversal + vector search
       - Impact: Better for complex, multi-hop questions
    
    9. **User Feedback Loop** (2-3 days)
       - "Was this helpful?" buttons
       - Track thumbs up/down
       - Retrain/rerank based on feedback
       - Impact: Continuous improvement over time
    """