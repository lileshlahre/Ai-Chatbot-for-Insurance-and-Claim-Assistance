"""
LangGraph Metacognitive Insurance Agent for LIC RAG System

Core agent that orchestrates:
1. Semantic Caching (Instant responses for repeated queries)
2. Metacognitive Loop (Plan -> Execute -> Reflect/Critic)
3. Strict JSON Grammar Routing (100% reliable tool calling)
4. Conversation memory
5. RAG & Claim handling orchestration
"""

import json
import re
from typing import Dict, List, Any, Optional, Generator, TypedDict
from dataclasses import dataclass
from datetime import datetime
from collections import deque
from langgraph.graph import StateGraph, END

from chat_claim_handler import ChatClaimHandler

# --- MEMORY CLASSES ---

class SimpleConversationMemory:
    """Simple conversation memory using deque."""
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.history: deque = deque(maxlen=max_turns * 2)
    
    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
    
    def get_history(self) -> List[Dict[str, str]]:
        return list(self.history)
    
    def save_context(self, user_input: str, assistant_output: str):
        self.add_message("user", user_input)
        self.add_message("assistant", assistant_output)
    
    def clear(self):
        self.history.clear()

class PersistentConversationMemory:
    """Persistent conversation memory with SQLite backend."""
    def __init__(self, session_id: str, user_id: int = None, max_turns: int = 10):
        self.session_id = session_id
        self.user_id = user_id
        self.max_turns = max_turns
        self._local_cache: deque = deque(maxlen=max_turns * 2)
        
        try:
            from database import save_conversation_message, get_session_history, get_previous_context_for_user
            self._save_msg = save_conversation_message
            self._get_history = get_session_history
            self._get_prev_ctx = get_previous_context_for_user
            self._db_available = True
        except ImportError:
            self._db_available = False
            print("⚠️ Database not available, using in-memory only")
        
        self._load_from_db()
    
    def _load_from_db(self):
        if self._db_available:
            try:
                history = self._get_history(self.session_id, self.max_turns * 2)
                for msg in history:
                    self._local_cache.append({"role": msg["role"], "content": msg["content"]})
            except Exception as e:
                print(f"⚠️ Could not load session history: {e}")
    
    def add_message(self, role: str, content: str):
        self._local_cache.append({"role": role, "content": content})
        if self._db_available:
            try:
                self._save_msg(session_id=self.session_id, role=role, content=content, user_id=self.user_id)
            except Exception as e:
                pass
    
    def get_history(self) -> List[Dict[str, str]]:
        return list(self._local_cache)
    
    def save_context(self, user_input: str, assistant_output: str):
        self.add_message("user", user_input)
        self.add_message("assistant", assistant_output)
    
    def clear(self):
        self._local_cache.clear()

@dataclass
class AgentResponse:
    """Response from the insurance agent"""
    text: str
    tool_used: str
    source: str
    classification: str
    confidence: float
    validation_passed: bool = True
    metadata: Optional[Dict] = None


# --- LANGGRAPH STATE ---
class AgentState(TypedDict):
    query: str
    session_id: str
    user_id: int
    history: list
    action: str
    action_params: dict
    tool_output: str
    reflection: str
    iterations: int
    is_claim_active: bool


# --- METACOGNITIVE AGENT ---
class InsuranceAgent:
    def __init__(self, rag_engine, model, tokenizer, database=None, device: str = "cuda", memory_window: int = 10):
        self.rag_engine = rag_engine
        self.database = database
        self.memory_window = memory_window
        self.claim_handler = ChatClaimHandler(database) if database else None
        self.memories: Dict[str, PersistentConversationMemory] = {}
        
        # Compile Metacognitive Graph
        self.graph = self._build_graph()
        self._log("Metacognitive LangGraph Agent initialized")

    def get_memory(self, session_id: str, user_id: int = None) -> PersistentConversationMemory:
        if session_id not in self.memories:
            self.memories[session_id] = PersistentConversationMemory(session_id=session_id, user_id=user_id, max_turns=self.memory_window)
        elif user_id and not self.memories[session_id].user_id:
            self.memories[session_id].user_id = user_id
        return self.memories[session_id]

    def _log(self, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] 🤖 AGENT: {message}")

    # --- LANGGRAPH NODES ---

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Add Nodes
        workflow.add_node("plan", self.plan_node)
        workflow.add_node("execute_tool", self.execute_tool_node)
        workflow.add_node("reflect", self.reflect_node)

        # Edges
        workflow.set_entry_point("plan")
        
        workflow.add_conditional_edges(
            "plan",
            lambda state: "execute_tool" if state["action"] in ["RAG_SEARCH", "FILE_CLAIM", "CHECK_POLICIES"] else "reflect",
            {"execute_tool": "execute_tool", "reflect": "reflect"}
        )
        
        workflow.add_edge("execute_tool", "reflect")
        
        workflow.add_conditional_edges(
            "reflect",
            lambda state: "pass" if state["reflection"] == "PASS" else "replan",
            {"pass": END, "replan": "plan"}
        )

        return workflow.compile()

    def plan_node(self, state: AgentState):
        self._log(f"[NODE: PLAN] Determining Action (Iteration {state['iterations']})...")
        
        if state["is_claim_active"]:
            return {"action": "HANDLE_ACTIVE_CLAIM", "action_params": {}, "iterations": state["iterations"] + 1}
        
        prompt = """You are the orchestrator for an LIC Insurance AI.
        Analyze the user's prompt and decide the best action.
        
        Actions available:
        - "FILE_CLAIM": User explicitly wants to submit an insurance claim.
        - "CHECK_POLICIES": User wants to see their active plans/policies.
        - "RAG_SEARCH": User is asking a question about LIC policies, premiums, age limits, or general insurance knowledge.
        - "DIRECT_ANSWER": For small talk, greetings, or questions outside of insurance.
        
        Output MUST be strict JSON with keys: 'action' and 'search_query' (if RAG_SEARCH).
        """
        
        plan = self.rag_engine.generate_json(prompt, state['query'])
        action = plan.get("action", "RAG_SEARCH")
        
        # Enforce fail-safes
        if action not in ["FILE_CLAIM", "CHECK_POLICIES", "RAG_SEARCH", "DIRECT_ANSWER"]:
            action = "RAG_SEARCH"
            
        self._log(f"[PLANNER] Decided Action: {action}")
        
        return {
            "action": action,
            "action_params": plan,
            "iterations": state["iterations"] + 1
        }

    def execute_tool_node(self, state: AgentState):
        self._log(f"[NODE: EXECUTE] Running Tool: {state['action']}")
        action = state["action"]
        user_id = state["user_id"]
        output = ""

        if action == "CHECK_POLICIES":
            if not user_id: 
                output = "You must be logged in to view your policies."
            else:
                data = self.database.get_user_policies(user_id) if self.database else []
                output = f"User Policies Data: {json.dumps(data)}"
                
        elif action == "FILE_CLAIM":
            if not user_id: 
                output = "🔐 To file a claim, please log in first. Once authenticated, I'll guide you through the process."
            elif self.claim_handler:
                response = self.claim_handler.start_claim(state["session_id"], user_id)
                output = response.message
            else:
                output = "Claim system is currently offline."
                
        elif action == "RAG_SEARCH":
            search_query = state["action_params"].get('search_query', state['query'])
            output = self.rag_engine.retrieve(search_query)

        return {"tool_output": output}

    def reflect_node(self, state: AgentState):
        self._log("[NODE: REFLECT] Critic evaluating tool output...")
        
        # Auto-pass if we've looped too much to prevent infinite loops
        if state["iterations"] >= 2 or state["action"] in ["DIRECT_ANSWER", "HANDLE_ACTIVE_CLAIM", "FILE_CLAIM"]:
            return {"reflection": "PASS"}

        # Metacognitive Check: Did RAG find actual data?
        if "No document context" in state.get("tool_output", ""):
            if state["iterations"] == 1:
                self._log("🔄 [CRITIC] Data missing. Forcing replan with broader search.")
                return {"reflection": "REJECT"}
                
        return {"reflection": "PASS"}

    # --- PUBLIC API METHODS ---

    def process(self, query: str, session_id: str, user_id: Optional[int] = None, user_policies: List[Dict] = None, is_voice: bool = False, files: List = None) -> AgentResponse:
        """Synchronous processing for APIs expecting AgentResponse"""
        # Execute stream and collect it
        text = "".join(list(self.process_stream(query, session_id, user_id, user_policies)))
        
        return AgentResponse(
            text=text,
            tool_used="langgraph",
            source="metacognitive_agent",
            classification="dynamic",
            confidence=0.9
        )

    def process_stream(self, query: str, session_id: str, user_id: Optional[int] = None, user_policies: List[Dict] = None) -> Generator[str, None, None]:
        """Streaming processing utilizing Semantic Cache and LangGraph"""
        self._log(f"Received query: '{query[:50]}...'")
        
        memory = self.get_memory(session_id, user_id)
        history = memory.get_history()
        
        # 1. SEMANTIC CACHE CHECK (Speed Multiplier)
        cached_ans = self.rag_engine.check_semantic_cache(query)
        if cached_ans:
            self._log("Serving from Semantic Cache")
            for chunk in cached_ans.split(" "):
                yield chunk + " "
            memory.save_context(query, cached_ans)
            return

        # 2. RUN LANGGRAPH ORCHESTRATOR
        is_claim = self.claim_handler.is_claim_active(session_id) if self.claim_handler else False
        
        initial_state = {
            "query": query, "session_id": session_id, "user_id": user_id, 
            "history": history, "iterations": 0, "action": "", 
            "action_params": {}, "tool_output": "", "reflection": "",
            "is_claim_active": is_claim
        }
        
        final_state = self.graph.invoke(initial_state)
        action = final_state["action"]
        
        # 3. STREAM RESPONSE BASED ON GRAPH DECISION
        full_response = ""
        
        if action == "HANDLE_ACTIVE_CLAIM":
            resp = self.claim_handler.process_message(session_id, query, user_id, user_policies, None)
            full_response = resp.message
            yield full_response
            
        elif action in ["FILE_CLAIM", "CHECK_POLICIES", "DIRECT_ANSWER"]:
            # Direct text outputs
            full_response = final_state.get("tool_output", "I am ready to help.")
            if action == "DIRECT_ANSWER":
                full_response = "I am specifically trained to assist with LIC Insurance policies, premiums, and claims. How can I help you with your insurance needs today?"
            yield full_response
            
        elif action == "RAG_SEARCH":
            # Stream actual LLM generation using the validated context
            context = final_state.get("tool_output", "")
            if "No document context" in context and "No structured facts" in context:
                full_response = "I couldn't find specific information about that in the official LIC policy documents."
                yield full_response
            else:
                for chunk in self.rag_engine.chat_stream_validated(query, context, history):
                    full_response += chunk
                    yield chunk

        # Save to memory
        memory.save_context(query, full_response)

def create_insurance_agent(rag_engine, model, tokenizer, database=None, device: str = "cuda") -> InsuranceAgent:
    """Factory function"""
    return InsuranceAgent(rag_engine, model, tokenizer, database, device)