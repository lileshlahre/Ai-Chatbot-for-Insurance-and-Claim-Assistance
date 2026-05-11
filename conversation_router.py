# Conversation State Management and Routing

import json
import re
from datetime import datetime
from typing import Dict, Any, Optional, List
from policy_metadata import (
    refresh_policies_catalog,
    get_all_dynamic_policies_summary,
    get_dynamic_policy_details,
    load_dynamic_policies
)
from menu_handler import MenuHandler

# Conversation States
class ConversationState:
    GREETING = "greeting"
    INQUIRY = "inquiry"
    PURCHASE_INIT = "purchase_init"
    PURCHASE_COLLECTING = "purchase_collecting"
    PURCHASE_CONFIRMATION = "purchase_confirmation"
    CLAIM_FLOW = "claim_flow"
    CALL_REQUEST = "call_request"

class ConversationStateManager:
    """Manages conversation state across multiple turns"""
    
    def __init__(self):
        self.states = {}  # session_id -> state_data
    
    def get_state(self, session_id: str) -> Dict[str, Any]:
        """Get conversation state for a session"""
        if session_id not in self.states:
            self.states[session_id] = {
                "current_state": ConversationState.GREETING,
                "context": {},
                "history": [],
                "created_at": datetime.now().isoformat()
            }
        return self.states[session_id]
    
    def update_state(self, session_id: str, new_state: str, context_updates: Optional[Dict] = None):
        """Update conversation state"""
        state = self.get_state(session_id)
        state["current_state"] = new_state
        state["updated_at"] = datetime.now().isoformat()
        
        if context_updates:
            state["context"].update(context_updates)
        
        return state
    
    def add_to_history(self, session_id: str, role: str, message: str):
        """Add message to conversation history"""
        state = self.get_state(session_id)
        state["history"].append({
            "role": role,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_context(self, session_id: str, key: str, default=None):
        """Get specific context value"""
        state = self.get_state(session_id)
        return state["context"].get(key, default)
    
    def clear_state(self, session_id: str):
        """Clear conversation state"""
        if session_id in self.states:
            del self.states[session_id]

class ConversationRouter:
    """Routes conversations based on intent and state"""
    
    def __init__(self):
        self.state_manager = ConversationStateManager()
        self.menu_handler = MenuHandler()  # NEW: Menu system
        
        # Intent keywords
        self.inquiry_keywords = ['what', 'how', 'explain', 'tell', 'info', 'details', 'benefits', 'features']
        self.purchase_keywords = ['buy', 'purchase', 'new policy', 'apply', 'get policy', 'want policy']
        self.claim_keywords = ['claim', 'file claim', 'submit claim', 'accident', 'death claim']
        self.call_keywords = ['call', 'talk', 'speak', 'agent', 'representative', 'phone']
    
    def classify_intent(self, message: str, current_state: str) -> str:
        """Classify user intent from message"""
        message_lower = message.lower()
        
        # If in middle of purchase flow, stay in purchase
        if current_state == ConversationState.PURCHASE_COLLECTING:
            return "continue_purchase"
        
        # Check for call request
        if any(keyword in message_lower for keyword in self.call_keywords):
            if 'call' in message_lower or 'talk' in message_lower or 'speak' in message_lower:
                return "call_request"
        
        # Check for claim intent
        if any(keyword in message_lower for keyword in self.claim_keywords):
            return "claim"
        
        # Check for purchase intent
        if any(keyword in message_lower for keyword in self.purchase_keywords):
            return "purchase"
        
        # Default to inquiry
        return "inquiry"
    
    def handle_greeting(self, session_id: str, user_id: Optional[int] = None) -> str:
        """Generate greeting message with menu system"""
        # Use menu handler for structured greeting
        greeting = self.menu_handler.get_greeting()
        
        # Initialize menu state
        self.state_manager.update_state(
            session_id, 
            ConversationState.INQUIRY,
            {"menu_state": "main"}
        )
        
        return greeting
    
    def handle_menu_response(self, session_id: str, message: str) -> Optional[Dict]:
        """Handle menu-driven responses (numbered selections)"""
        state = self.state_manager.get_state(session_id)
        context = state.get("context", {})
        
        # Let menu handler process the response
        menu_result = self.menu_handler.handle_response(message, context)
        
        # Update menu state
        new_menu_state = menu_result.get("menu_state", "main")
        context["menu_state"] = new_menu_state
        self.state_manager.update_state(session_id, state["current_state"], context)
        
        return menu_result
    
    def handle_inquiry(self, session_id: str, message: str, rag_context: str) -> str:
        """Handle general inquiries about policies"""
        # Extract policy name if mentioned
        policy_mentioned = self._extract_policy_name(message)
        
        if policy_mentioned:
            # Uses get_dynamic_policy_details from top-level import
            details = get_dynamic_policy_details(policy_mentioned)
            if details:
                response = details + "\n\n"
                response += "Would you like to:\n"
                response += "1. Purchase this policy\n"
                response += "2. Ask more questions\n"
                response += "3. Compare with other policies"
                return response
        
        # Otherwise return RAG-based response
        return None  # Will use default RAG response
    
    def handle_purchase_init(self, session_id: str, message: str) -> str:
        """Initialize policy purchase flow"""
        catalog = refresh_policies_catalog()
        
        # Extract policy name if mentioned
        policy_id = self._extract_policy_name(message)
        
        if policy_id:
            self.state_manager.update_state(
                session_id, 
                ConversationState.PURCHASE_COLLECTING,
                {"selected_policy": policy_id, "question_index": 0, "answers": {}}
            )
            return self._ask_next_purchase_question(session_id)
        else:
            # Show policy list
            response = "**Great! Let's help you purchase a policy.**\n\n"
            catalog = load_dynamic_policies()
            response += "Which policy would you like to purchase?\n\n"
            for i, (policy_id, policy) in enumerate(catalog.items(), 1):
                response += f"{i}. {policy['name']} - *{policy.get('ideal_for', 'Insurance coverage')}*\n"
            response += "\nPlease type the name or number of the policy you're interested in."
            
            self.state_manager.update_state(session_id, ConversationState.PURCHASE_INIT)
            return response
    
    def handle_purchase_collecting(self, session_id: str, message: str) -> str:
        """Collect purchase information step by step"""
        catalog = load_dynamic_policies()
        
        state = self.state_manager.get_state(session_id)
        context = state["context"]
        policy_id = context.get("selected_policy")
        question_index = context.get("question_index", 0)
        answers = context.get("answers", {})
        
        catalog = load_dynamic_policies()
        if not policy_id or policy_id not in catalog:
            return "Sorry, there was an error. Let's start over. Which policy would you like to purchase?"
        
        policy = catalog[policy_id]
        questions = policy["purchase_questions"]
        
        # Process answer to current question
        if question_index > 0:
            current_question = questions[question_index - 1]
            field = current_question["field"]
            
            # Validate and store answer
            is_valid, parsed_value = self._validate_answer(message, current_question)
            
            if not is_valid:
                return f"❌ Invalid input. {parsed_value}\n\nPlease try again: {current_question['question']}"
            
            answers[field] = parsed_value
            context["answers"] = answers
        
        # Check if all questions answered
        if question_index >= len(questions):
            # Validate eligibility
            is_eligible, eligibility_msg = validate_eligibility(policy_id, answers)
            
            if not is_eligible:
                return f"❌ **Not Eligible**: {eligibility_msg}\n\nWould you like to:\n1. Try a different policy\n2. Speak to an agent"
            
            # Calculate premium
            premium = calculate_premium(policy_id, answers)
            
            # Show confirmation
            confirmation = f"✅ **Eligibility Confirmed!**\n\n"
            confirmation += f"**Policy:** {policy['name']}\n"
            confirmation += f"**Sum Assured:** ₹{answers.get('sum_assured', 0):,}\n"
            confirmation += f"**Term:** {answers.get('term', 0)} years\n"
            confirmation += f"**Estimated Annual Premium:** ₹{premium:,}\n\n"
            confirmation += "**Next Steps:**\n"
            confirmation += "1. Review and confirm details\n"
            confirmation += "2. Upload KYC documents\n"
            confirmation += "3. Make payment\n\n"
            confirmation += "Type 'confirm' to proceed or 'modify' to change details."
            
            self.state_manager.update_state(session_id, ConversationState.PURCHASE_CONFIRMATION, context)
            return confirmation
        
        # Ask next question
        context["question_index"] = question_index + 1
        self.state_manager.update_state(session_id, ConversationState.PURCHASE_COLLECTING, context)
        
        return self._ask_next_purchase_question(session_id)
    
    def handle_claim_flow(self, session_id: str, user_logged_in: bool) -> str:
        """Handle claim submission flow"""
        if not user_logged_in:
            return "🔒 **Login Required**\n\nTo file a claim, please login first. Claims require authentication for security.\n\nClick the 'Login' button to continue."
        
        response = "📋 **File an Insurance Claim**\n\n"
        response += "I can help you file a claim for your existing policy.\n\n"
        response += "Please use the **'File Claim' button** on the left sidebar to:\n"
        response += "1. Select your policy\n"
        response += "2. Provide incident details\n"
        response += "3. Upload required documents (FIR, photos, license)\n\n"
        response += "The process takes just a few minutes!"
        
        return response
    
    def handle_call_request(self, session_id: str, user_logged_in: bool) -> str:
        """Handle request to talk to agent"""
        if not user_logged_in:
            return "☎️ **Agent Call Service**\n\nTo receive a call from our AI agent, please login first.\n\nThis helps us reach you at your registered phone number."
        
        response = "☎️ **Talk to Our AI Agent**\n\n"
        response += "Our AI assistant can call you to:\n"
        response += "• Answer policy questions\n"
        response += "• Guide through purchase process\n"
        response += "• Explain claim procedures\n\n"
        response += "Click the **'☎️ Call Agent'** button in the header to request a callback.\n\n"
        response += "Expected wait time: ~30 seconds"
        
        return response
    
    def _ask_next_purchase_question(self, session_id: str) -> str:
        """Ask the next question in purchase flow"""
        catalog = refresh_policies_catalog()
        
        context = self.state_manager.get_context(session_id, "selected_policy")
        policy_id = self.state_manager.get_context(session_id, "selected_policy")
        question_index = self.state_manager.get_context(session_id, "question_index", 0)
        
        catalog = load_dynamic_policies()
        policy = catalog.get(policy_id, {})
        questions = policy.get("purchase_questions", [])
        
        if question_index < len(questions):
            question = questions[question_index]
            return f"**Question {question_index + 1}/{len(questions)}:**\n\n{question['question']}"
        
        return "All questions answered!"
    
    def _validate_answer(self, answer: str, question: Dict) -> tuple:
        """Validate answer based on question type"""
        qtype = question["type"]
        validation = question.get("validation", {})
        
        try:
            if qtype == "int":
                value = int(answer.strip())
                
                if "min" in validation and value < validation["min"]:
                    return False, f"Value must be at least {validation['min']}"
                if "max" in validation and value > validation["max"]:
                    return False, f"Value must not exceed {validation['max']}"
                if "options" in validation and value not in validation["options"]:
                    return False, f"Value must be one of: {validation['options']}"
                
                return True, value
            
            elif qtype == "bool":
                answer_lower = answer.lower().strip()
                if answer_lower in ['yes', 'y', 'true', '1']:
                    return True, True
                elif answer_lower in ['no', 'n', 'false', '0', 'none']:
                    return True, False
                else:
                    return False, "Please answer 'yes' or 'no'"
            
            elif qtype == "string":
                if len(answer.strip()) < 2:
                    return False, "Please provide a valid answer"
                return True, answer.strip()
            
        except ValueError:
            return False, f"Please enter a valid {qtype}"
        
        return False, "Invalid input"
    
    def _extract_policy_name(self, message: str) -> Optional[str]:
        """Extract policy ID from user message"""
        catalog = refresh_policies_catalog()
        
        message_lower = message.lower()
        
        catalog = load_dynamic_policies()
        
        for policy_id, policy in catalog.items():
            policy_name_lower = policy['name'].lower()
            # Check for policy name match
            if policy_name_lower in message_lower:
                return policy_id
            
            # Check for partial matches
            name_words = policy_name_lower.split()
            if any(word in message_lower for word in name_words if len(word) > 4):
                return policy_id
        
        # Check for numeric selection (1, 2, 3, etc.)
        match = re.search(r'\b([1-5])\b', message)
        if match:
            num = int(match.group(1))
            policy_ids = list(catalog.keys())
            if 1 <= num <= len(policy_ids):
                return policy_ids[num - 1]
        
        return None

# Global router instance
conversation_router = ConversationRouter()
