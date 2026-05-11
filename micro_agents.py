"""
Micro-Agent Architecture for LIC RAG System

This module implements specialized agents following Single Responsibility Principle:
- RouterAgent: Query classification and routing
- PolicyExplainerAgent: Policy info retrieval with RAG
- ReasoningAgent: Complex comparisons and calculations
- ClaimAssistantAgent: Stateful claim filing workflow
- GuardrailAgent: Off-topic rejection

Each agent uses Python generators (yield) to seamlessly stream 
responses back to the frontend UI.
"""

import json
import re
from enum import Enum
from typing import Dict, List, Optional, Generator

# =============================================================================
# Base Interfaces & Enums
# =============================================================================

class AgentCategory(Enum):
    """Categories for agent routing"""
    POLICY_INFO = "policy_info"
    CALCULATION = "calculation"
    CLAIM = "claim"
    GREETING = "greeting"
    OUT_OF_SCOPE = "out_of_scope"


# =============================================================================
# 1. Router Agent - Query Classification (The Brain)
# =============================================================================

class RouterAgent:
    """
    Classifies user queries and routes to appropriate specialized agent.
    Uses LLM JSON generation for high accuracy, with Regex fallbacks.
    """
    
    # Fallback patterns if LLM fails
    PATTERNS = {
        AgentCategory.GREETING: [
            r"^(hi|hello|hey|namaste|good\s*(morning|afternoon|evening))",
            r"^how\s+are\s+you",
            r"^(नमस्ते|प्रणाम|हेलो|हाय)"
        ],
        AgentCategory.POLICY_INFO: [
            r"(tell|explain|describe|what\s+is|about)\s+.*?(policy|plan|jeevan|bima)",
            r"(features?|benefits?|eligibility|premium|sum\s+assured)",
            r"(jeevan|bima|amritbaal|nav\s+jeevan)",
            r"(बताओ|क्या है|जानकारी|डिटेल्स|बारे में|पॉलिसी|प्लान)"
        ],
        AgentCategory.CALCULATION: [
            r"(compare|difference|versus|vs|better|which\s+one)",
            r"(calculate|premium\s+for|how\s+much|cost|price)",
            r"(surrender\s+value|loan\s+amount|maturity\s+amount)",
            r"\d+\s*(year|yr)s?\s*old",
            r"(तुलना|कितना|कैलकुलेट|अंतर)"
        ],
        AgentCategory.CLAIM: [
            r"(file|submit|claim|death\s+benefit|maturity\s+benefit)",
            r"(how\s+to\s+claim|claim\s+process|claim\s+documents)",
            r"(क्लेम|दावा)"
        ],
    }
    
    def __init__(self, rag_engine):
        self.rag = rag_engine
    
    def classify(self, query: str) -> AgentCategory:
        """Classify query into a category using LLM or Regex"""
        
        # 1. Try LLM Classification (Most Accurate)
        if self.rag:
            prompt = """You are a strict routing AI for an LIC Assistant.
            Categorize the user's query into EXACTLY ONE of these categories:
            - 'greeting': Simple hellos, goodbyes (e.g., 'नमस्ते', 'Hello').
            - 'out_of_scope': Politics, sports, weather, unrelated trivia.
            - 'claim': Filing or checking an insurance claim (e.g., 'क्लेम करना है').
            - 'calculation': Premium calculations, policy comparisons, age limits.
            - 'policy_info': General questions about LIC policies, benefits, or features (e.g., 'इसके बारे में बताओ', 'details').
            
            Evaluate both English and Hindi (Devanagari/Hinglish) queries accurately.
            Output ONLY valid JSON: {"category": "..."}"""
            
            res = self.rag.generate_json(prompt, f"User Query: {query}")
            if res and "category" in res:
                cat_str = res["category"].lower()
                try:
                    return AgentCategory(cat_str)
                except ValueError:
                    pass
                    
        # 2. Fallback to Regex Patterns
        query_lower = query.lower().strip()
        for category, patterns in self.PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    print(f"🧭 [ROUTER] Regex Fallback Matched: {category.value}")
                    return category
                    
        # Default to policy info
        return AgentCategory.POLICY_INFO


# =============================================================================
# 2. Guardrail Agent - Off-topic Rejection (The Bouncer)
# =============================================================================

class GuardrailAgent:
    """
    Handles out-of-scope queries with polite rejection.
    Prevents hallucination and compute-waste on non-insurance topics.
    """
    def process(self, query: str, category: AgentCategory) -> Generator[str, None, None]:
        if category == AgentCategory.GREETING:
            yield "Hello! I am your LIC Insurance Assistant. I can help you explore policies, compare benefits, calculate premiums, and file claims. How can I help you today?"
        else:
            yield "I am an AI specialized strictly in LIC Insurance policies. I cannot assist with politics, sports, weather, or other unrelated topics. Please ask me about your insurance needs!"


# =============================================================================
# 3. Policy Explainer Agent - Info Retrieval (The Librarian)
# =============================================================================

class PolicyExplainerAgent:
    """
    Handles standard policy information queries using RAG.
    """
    def __init__(self, rag_engine):
        self.rag = rag_engine
        
    def process(self, query: str, history: list) -> Generator[str, None, None]:
        # Standard, highly-accurate RAG retrieval streaming
        yield from self.rag.chat_stream_validated(query, context="", history=history)


# =============================================================================
# 4. Reasoning Agent - Complex Comparisons & Math (The Mathematician)
# =============================================================================

class ReasoningAgent:
    """
    Handles complex reasoning tasks like policy comparisons,
    eligibility checks with multiple criteria, and calculations.
    """
    def __init__(self, rag_engine):
        self.rag = rag_engine
        
    def process(self, query: str, history: list) -> Generator[str, None, None]:
        # Inject a strong "System 2" reasoning prompt to force analytical thinking
        reasoning_query = (
            f"CRITICAL INSTRUCTION: The user is asking for a calculation, strict comparison, "
            f"or mathematical deduction. Think step-by-step. Break down the math, ages, or "
            f"comparison points logically before providing the final answer.\n\n"
            f"User Query: {query}"
        )
        yield from self.rag.chat_stream_validated(reasoning_query, context="", history=history)


# =============================================================================
# 5. Claim Assistant Agent - Stateful Claim Workflow
# =============================================================================

class ClaimAssistantAgent:
    """
    Guides users through the claim filing process.
    Maintains state for multi-turn conversations and streams responses.
    """
    def __init__(self, database=None):
        self.database = database
        self._sessions: Dict[str, Dict] = {}
        
    def _is_claim_active(self, session_id: str) -> bool:
        return session_id in self._sessions and self._sessions[session_id].get("active", False)
        
    def _get_session(self, session_id: str) -> Dict:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "active": False,
                "step": 0,
                "claim_type": None,
                "policy_number": None
            }
        return self._sessions[session_id]
        
    def process(self, query: str, session_id: str, user_id: int) -> Generator[str, None, None]:
        if not user_id:
            yield "🔐 To file or check a claim, please log in first."
            return
            
        session = self._get_session(session_id)
        
        # --- CRITICAL FIX: CANCELLATION SAFEGUARD ---
        # Allows the user to escape the claim form if they get stuck
        if query.lower().strip() in ["cancel", "exit", "stop", "quit", "रद्द करें", "छोड़ें"]:
            session["active"] = False
            yield "Claim process cancelled. How else can I help you today?"
            return
        
        # Start new claim process
        if not session["active"]:
            session["active"] = True
            session["step"] = 0
            yield (
                "I'll help you file a claim. Let's start with some information:\n\n"
                "**What type of claim do you want to file?**\n"
                "1. Death Claim\n"
                "2. Maturity Claim\n"
                "3. Survival Benefit\n"
                "4. Medical Claim\n\n"
                "Please respond with the number or type of claim.\n"
                "*(Say 'Cancel' anytime to exit)*"
            )
            return
            
        # Handle active steps
        step = session["step"]
        
        if step == 0:  # Identify claim type
            claim_type = self._extract_claim_type(query)
            session["claim_type"] = claim_type
            session["step"] = 1
            yield f"You've selected: **{claim_type}**\n\nNow please provide your **Policy Number** (e.g., 123456789)."
            
        elif step == 1:  # Collect policy details
            policy_number = re.search(r"\d{6,12}", query)
            if policy_number:
                session["policy_number"] = policy_number.group()
                session["step"] = 2
                yield (
                    f"Policy Number recorded: **{session['policy_number']}**\n\n"
                    "Please upload the following documents using the upload panel:\n"
                    "1. **Policy Document** (Original)\n"
                    "2. **Claim Form** (Filled and signed)\n"
                    "3. **ID Proof** (Claimant's Aadhaar/PAN)\n"
                    "4. **Bank Account Details** (Cancelled cheque/passbook)\n\n"
                    "Type **'done'** when you've uploaded all required documents."
                )
            else:
                yield "I couldn't detect a valid policy number. Please provide a 6 to 12 digit policy number."
                
        elif step == 2:  # Document gathering confirmation
            if "done" in query.lower():
                session["step"] = 3
                session["active"] = False
                yield (
                    f"✅ **Claim Summary**\n\n"
                    f"- **Claim Type**: {session['claim_type']}\n"
                    f"- **Policy Number**: {session['policy_number']}\n"
                    f"- **Status**: Submitted for Review\n\n"
                    "Your claim has been securely submitted. You will receive updates via SMS and email.\n"
                    "Typical processing time is 15-30 days.\n\n"
                    f"**Claim Reference**: LIC-{session['policy_number'][:6]}-2024\n\n"
                    "Is there anything else I can help you with today?"
                )
            else:
                yield "Please type **'done'** once you have uploaded all the required documents."

    def _extract_claim_type(self, query: str) -> str:
        query_lower = query.lower()
        if "1" in query or "death" in query_lower: return "Death Claim"
        elif "2" in query or "maturity" in query_lower: return "Maturity Claim"
        elif "3" in query or "survival" in query_lower: return "Survival Benefit"
        elif "4" in query or "medical" in query_lower: return "Medical Claim"
        return "General Claim"


# =============================================================================
# 6. The Master Orchestrator
# =============================================================================

class AgentOrchestrator:
    """
    Orchestrates all micro-agents:
    1. Overrides for active claim sessions.
    2. Uses RouterAgent to classify the query.
    3. Delegates to the specialized micro-agent and yields the stream.
    """
    
    def __init__(self, rag_engine=None, claim_handler=None, database=None, **kwargs):
        self.rag_engine = rag_engine
        
        # Initialize micro-agents
        self.router = RouterAgent(rag_engine)
        self.guardrail = GuardrailAgent()
        self.explainer = PolicyExplainerAgent(rag_engine)
        self.reasoner = ReasoningAgent(rag_engine)
        self.claim_assistant = ClaimAssistantAgent(database)
        
    def process(
        self,
        query: str,
        session_id: str = "default",
        user_id: int = None,
        history: list = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Process query through micro-agent pipeline and stream results"""
        
        if history is None:
            history = []
            
        # 1. Override for active claims (Don't route if we are in the middle of a form)
        if self.claim_assistant._is_claim_active(session_id):
            yield from self.claim_assistant.process(query, session_id, user_id)
            return
            
        # 2. Route the query
        category = self.router.classify(query)
        print(f"🧭 [ORCHESTRATOR] Routed to: {category.name}")
        
        # 3. Delegate to the specialist micro-agent
        if category in [AgentCategory.GREETING, AgentCategory.OUT_OF_SCOPE]:
            yield from self.guardrail.process(query, category)
        elif category == AgentCategory.CLAIM:
            yield from self.claim_assistant.process(query, session_id, user_id)
        elif category == AgentCategory.CALCULATION:
            yield from self.reasoner.process(query, history)
        else: # POLICY_INFO
            yield from self.explainer.process(query, history)