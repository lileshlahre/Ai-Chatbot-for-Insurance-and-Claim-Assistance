import json
from typing import Optional, List, Dict, Generator

class MetacognitiveAgent:
    def __init__(self, rag_engine, database):
        self.rag = rag_engine
        self.db = database
        
        # Pull in the ChatClaimHandler from your previous files
        try:
            from chat_claim_handler import ChatClaimHandler
            self.claim_handler = ChatClaimHandler(database) if database else None
        except ImportError:
            self.claim_handler = None
            print("⚠️ ChatClaimHandler not found. Claims routing disabled.")

    def process(self, query: str, session_id: str = "default", user_id: Optional[int] = None, 
                user_policies: List[Dict] = None, is_voice: bool = False, files: List = None) -> Generator[str, None, None]:
        """
        The Metacognitive Loop: Plan -> Execute -> Critic -> Respond
        Now accepts all standard arguments required by main.py.
        """
        print(f"🧠 [AGENT] Initiating Metacognitive Loop for: '{query[:50]}...'")
        
        # Check if we are currently mid-claim
        if self.claim_handler and self.claim_handler.is_claim_active(session_id):
            response = self.claim_handler.process_message(session_id, query, user_id, user_policies, files)
            def claim_stream():
                yield response.message
            return claim_stream()
        
        # STEP 1: ROUTING & PLANNING (Forced JSON)
        router_prompt = """You are the master orchestrator for an LIC Insurance AI.
        Analyze the user's prompt. Decide which action to take.
        Output ONLY valid JSON with keys: 'action' and 'extracted_params'.
        
        Actions available:
        - "FILE_CLAIM": If user wants to submit an insurance claim.
        - "CHECK_POLICIES": If user wants to see their active plans/policies.
        - "RAG_SEARCH": For general knowledge, premiums, age limits, or policy details.
        """
        
        plan = self.rag.generate_json(router_prompt, query)
        action = plan.get('action', 'RAG_SEARCH')
        params = plan.get('extracted_params', {})
        
        print(f"🗺️ [PLANNER] Decided Action: {action} | Params: {params}")

        # STEP 2: EXECUTION
        if action == "CHECK_POLICIES":
            if not user_id: 
                def err_stream(): yield "You must be logged in to view your policies."
                return err_stream()
            data = self.db.get_user_policies(user_id) if self.db else []
            context = json.dumps(data)
            
        elif action == "FILE_CLAIM":
            if not user_id: 
                def auth_stream(): yield "🔐 To file a claim, please log in first. Once authenticated, I'll guide you through the claim filing process."
                return auth_stream()
            if self.claim_handler:
                response = self.claim_handler.start_claim(session_id, user_id)
                def start_stream(): yield response.message
                return start_stream()
            else:
                def broken_stream(): yield "Claim system is currently offline."
                return broken_stream()
                
        else: # RAG_SEARCH
            # We enforce a standard retrieve here
            search_query = params.get('search_query', query)
            context = self.rag.retrieve(search_query)

        # STEP 3: THE CRITIC (Metacognition & Final Streaming)
        # We use a generator to stream the final response directly from the RAG engine
        def generate_stream():
            for chunk in self.rag.chat_stream_validated(query, context=context):
                yield chunk
                
        return generate_stream()