"""
Question Classifier for LIC Insurance Agent

Classifies user queries into categories:
- REASONING: Questions requiring calculation or comparison on fetched data
- INFO_FETCH: Direct policy information retrieval from RAG
- LLM_ONLY: Explanation, simplification, or translation (no new facts)
- CLAIM_PROCESS: Claim filing requests
- OUT_OF_SCOPE: Non-insurance topics (rejected)
"""

import re
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime


class QueryCategory(Enum):
    """Categories for query classification"""
    REASONING = "reasoning"           # Needs RAG + logical reasoning
    INFO_FETCH = "info_fetch"         # Direct RAG retrieval
    LLM_ONLY = "llm_only"             # Explanation/translation only
    CLAIM_PROCESS = "claim_process"   # Claim filing flow
    OUT_OF_SCOPE = "out_of_scope"     # Non-insurance (rejected)


@dataclass
class ClassificationResult:
    """Result of query classification"""
    category: QueryCategory
    confidence: float
    reasoning: str
    requires_rag: bool
    requires_reasoning: bool


class QuestionClassifier:
    """
    LLM-based question classifier for insurance queries.
    
    Uses the LLM to intelligently classify queries into appropriate 
    processing categories with transparent logging.
    """
    
    CLASSIFICATION_PROMPT = """You are an insurance query classifier for an LIC (Life Insurance Corporation) assistant.

Classify the following query into EXACTLY ONE category. Be strict and precise.

## Categories:

**REASONING** - Questions requiring calculation, comparison, or scenario analysis:
- "What coverage would I get if my accident happened like X?"
- "Compare Jeevan Anand vs Bima Ratna for me"
- "Coverage plans between 50 lakhs and 1 crore"
- "Which policy is best for a 35-year-old with 2 children?"
- "Calculate my premium for sum assured of 10 lakhs"
- "What if I die in 5th year, what will my family get?"

**INFO_FETCH** - Direct policy information requests (no calculation needed):
- "Tell me about Bima Ratna policy"
- "List eligibility for Jeevan Lakshya"
- "What are the key features of Amritbaal?"
- "What is the minimum sum assured for this policy?"
- "What documents are needed for this policy?"
- "What are the exclusions?"

**LLM_ONLY** - Explanation, simplification, or translation requests:
- "What does 'sum assured' mean?"
- "Explain this policy term in Hindi"
- "Simplify this clause for me"
- "What does maturity benefit mean?"
- "Translate this to Hindi"
- "Explain like I'm 5"

**CLAIM_PROCESS** - Claim filing or claim status requests:
- "I want to file a claim"
- "Help me submit claim documents"
- "What is the status of my claim?"
- "How do I claim my policy benefits?"
- "I need to submit death claim"

**OUT_OF_SCOPE** - Non-insurance topics (MUST be rejected):
- Political questions (elections, parties, leaders)
- Fiction, movies, entertainment
- General knowledge unrelated to insurance
- Cooking, sports, technology news
- Personal advice unrelated to insurance

## Rules:
1. If query mentions specific policy data (amounts, ages, terms), it needs INFO_FETCH or REASONING
2. If query asks "what if", "compare", "which is better", "calculate" → REASONING
3. If query asks "what is", "tell me about", "list", "explain" about a policy → INFO_FETCH
4. If query asks to "explain term", "simplify", "translate", "what does X mean" → LLM_ONLY
5. If query mentions "claim", "file", "submit documents" → CLAIM_PROCESS
6. ANYTHING not about insurance, policies, or claims → OUT_OF_SCOPE

Query: {query}

Respond in this exact format:
CATEGORY: [exactly one of: REASONING, INFO_FETCH, LLM_ONLY, CLAIM_PROCESS, OUT_OF_SCOPE]
CONFIDENCE: [0.0 to 1.0]
REASON: [one line explanation]"""

    # Pattern-based pre-classification for common cases (faster)
    PATTERN_RULES = [
        # CLAIM_PROCESS patterns
        (r'\b(file|submit|claim|dav[a]?)\b.*\b(claim|dav[a]?)\b', QueryCategory.CLAIM_PROCESS),
        (r'\b(claim|dav[a]?)\s*(status|track|check)\b', QueryCategory.CLAIM_PROCESS),
        (r'\bsubmit\s*(document|proof|paper)\b', QueryCategory.CLAIM_PROCESS),
        
        # REASONING patterns
        (r'\b(compare|vs|versus|better|best|recommend)\b', QueryCategory.REASONING),
        (r'\b(calculate|compute|how\s*much)\b', QueryCategory.REASONING),
        (r'\bwhat\s*if\b', QueryCategory.REASONING),
        (r'\b(between|more\s*than|less\s*than)\s*\d+\s*(lakh|crore|lac)', QueryCategory.REASONING),
        (r'\b(coverage|benefit)\s*(for|if|when)\b', QueryCategory.REASONING),
        
        # LLM_ONLY patterns
        (r'\b(explain|simplify|translate|meaning|hindi|english)\b', QueryCategory.LLM_ONLY),
        (r'\bwhat\s*(does|is)\s*[\'""]?[a-z\s]+[\'""]?\s*mean', QueryCategory.LLM_ONLY),
        (r'\bkya\s*matlab\b', QueryCategory.LLM_ONLY),  # Hindi: what does it mean
        
        # OUT_OF_SCOPE patterns
        (r'\b(politics|election|bjp|congress|modi|rahul|party)\b', QueryCategory.OUT_OF_SCOPE),
        (r'\b(movie|song|cricket|football|recipe|cook)\b', QueryCategory.OUT_OF_SCOPE),
        (r'\b(prime\s*minister|president|government)\b', QueryCategory.OUT_OF_SCOPE),
    ]
    
    # Insurance keywords for validation
    INSURANCE_KEYWORDS = [
        'policy', 'insurance', 'lic', 'premium', 'sum assured', 'maturity',
        'death benefit', 'claim', 'coverage', 'eligibility', 'bima', 'jeevan',
        'endowment', 'term', 'whole life', 'pension', 'annuity', 'rider',
        'nominee', 'beneficiary', 'surrender', 'loan', 'bonus', 'plan'
    ]

    def __init__(self, model=None, tokenizer=None, device: str = "cuda"):
        """
        Initialize the classifier.
        
        Args:
            model: The language model (optional, for LLM-based classification)
            tokenizer: The tokenizer (optional)
            device: Device to run on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
    def classify(self, query: str, use_llm: bool = True) -> ClassificationResult:
        """
        Classify a user query.
        
        Args:
            query: The user's query
            use_llm: Whether to use LLM for classification (falls back to patterns if False)
            
        Returns:
            ClassificationResult with category and confidence
        """
        query_lower = query.lower().strip()
        
        # Log classification attempt
        self._log(f"Classifying query: '{query[:50]}...'")
        
        # Step 1: Pattern-based pre-classification (fast path)
        pattern_result = self._pattern_classify(query_lower)
        if pattern_result and pattern_result.confidence >= 0.8:
            self._log(f"Pattern match: {pattern_result.category.value} (conf: {pattern_result.confidence})")
            return pattern_result
        
        # Step 2: Check if query is insurance-related at all
        if not self._is_insurance_related(query_lower):
            self._log("Query not insurance-related → OUT_OF_SCOPE")
            return ClassificationResult(
                category=QueryCategory.OUT_OF_SCOPE,
                confidence=0.9,
                reasoning="Query does not appear to be related to insurance or policies",
                requires_rag=False,
                requires_reasoning=False
            )
        
        # Step 3: Use LLM for nuanced classification
        if use_llm and self.model and self.tokenizer:
            llm_result = self._llm_classify(query)
            if llm_result:
                self._log(f"LLM classification: {llm_result.category.value} (conf: {llm_result.confidence})")
                return llm_result
        
        # Step 4: Fallback to pattern result or default
        if pattern_result:
            return pattern_result
        
        # Default: Assume INFO_FETCH for any insurance-related query
        self._log("Defaulting to INFO_FETCH")
        return ClassificationResult(
            category=QueryCategory.INFO_FETCH,
            confidence=0.6,
            reasoning="Default classification for insurance-related query",
            requires_rag=True,
            requires_reasoning=False
        )
    
    def _pattern_classify(self, query_lower: str) -> Optional[ClassificationResult]:
        """Pattern-based classification for common cases"""
        for pattern, category in self.PATTERN_RULES:
            if re.search(pattern, query_lower, re.IGNORECASE):
                requires_rag = category in [QueryCategory.REASONING, QueryCategory.INFO_FETCH]
                requires_reasoning = category == QueryCategory.REASONING
                
                return ClassificationResult(
                    category=category,
                    confidence=0.85,
                    reasoning=f"Pattern match: {pattern[:30]}",
                    requires_rag=requires_rag,
                    requires_reasoning=requires_reasoning
                )
        return None
    
    def _is_insurance_related(self, query_lower: str) -> bool:
        """Check if query is related to insurance"""
        # Check for insurance keywords
        for keyword in self.INSURANCE_KEYWORDS:
            if keyword in query_lower:
                return True
        
        # Check for common policy name patterns
        policy_patterns = [
            r'bima\s*\w+', r'jeevan\s*\w+', r'amrit\s*\w+',
            r'lic\b', r'policy\b', r'insurance\b'
        ]
        for pattern in policy_patterns:
            if re.search(pattern, query_lower):
                return True
        
        return False
    
    def _llm_classify(self, query: str) -> Optional[ClassificationResult]:
        """Use LLM for classification"""
        try:
            prompt = self.CLASSIFICATION_PROMPT.format(query=query)
            
            messages = [
                {"role": "system", "content": "You are a precise query classifier. Follow the format exactly."},
                {"role": "user", "content": prompt}
            ]
            
            text_input = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            inputs = self.tokenizer(text_input, return_tensors="pt").to(self.device)
            
            import torch
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            return self._parse_llm_response(response)
            
        except Exception as e:
            self._log(f"LLM classification error: {e}")
            return None
    
    def _parse_llm_response(self, response: str) -> Optional[ClassificationResult]:
        """Parse LLM response into ClassificationResult"""
        try:
            # Extract CATEGORY
            category_match = re.search(r'CATEGORY:\s*(\w+)', response, re.IGNORECASE)
            if not category_match:
                return None
            
            category_str = category_match.group(1).upper()
            
            # Map to enum
            category_map = {
                'REASONING': QueryCategory.REASONING,
                'INFO_FETCH': QueryCategory.INFO_FETCH,
                'LLM_ONLY': QueryCategory.LLM_ONLY,
                'CLAIM_PROCESS': QueryCategory.CLAIM_PROCESS,
                'OUT_OF_SCOPE': QueryCategory.OUT_OF_SCOPE,
            }
            
            category = category_map.get(category_str)
            if not category:
                return None
            
            # Extract CONFIDENCE
            confidence = 0.7  # Default
            conf_match = re.search(r'CONFIDENCE:\s*([\d.]+)', response, re.IGNORECASE)
            if conf_match:
                confidence = min(1.0, max(0.0, float(conf_match.group(1))))
            
            # Extract REASON
            reason = "LLM classification"
            reason_match = re.search(r'REASON:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
            if reason_match:
                reason = reason_match.group(1).strip()
            
            # Determine requirements
            requires_rag = category in [QueryCategory.REASONING, QueryCategory.INFO_FETCH]
            requires_reasoning = category == QueryCategory.REASONING
            
            return ClassificationResult(
                category=category,
                confidence=confidence,
                reasoning=reason,
                requires_rag=requires_rag,
                requires_reasoning=requires_reasoning
            )
            
        except Exception as e:
            self._log(f"Parse error: {e}")
            return None
    
    def _log(self, message: str):
        """Log with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] 🏷️  CLASSIFIER: {message}")


def create_classifier(model=None, tokenizer=None, device: str = "cuda") -> QuestionClassifier:
    """Factory function to create a classifier"""
    return QuestionClassifier(model, tokenizer, device)


if __name__ == "__main__":
    # Test the classifier without LLM
    classifier = QuestionClassifier()
    
    test_queries = [
        "Tell me about Bima Ratna policy",
        "Compare Jeevan Anand vs Bima Ratna",
        "What does sum assured mean?",
        "I want to file a claim",
        "Who is the prime minister of India?",
        "Coverage plans between 50 lakhs and 1 crore",
        "Explain this policy term in Hindi",
        "What if my accident happens tomorrow?"
    ]
    
    print("\n🧪 Testing Question Classifier (Pattern-based only):\n")
    for query in test_queries:
        result = classifier.classify(query, use_llm=False)
        print(f"Query: '{query}'")
        print(f"  → Category: {result.category.value}")
        print(f"  → Confidence: {result.confidence}")
        print(f"  → Requires RAG: {result.requires_rag}")
        print(f"  → Requires Reasoning: {result.requires_reasoning}")
        print()
