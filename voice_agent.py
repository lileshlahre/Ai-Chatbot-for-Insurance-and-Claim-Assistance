# LangChain-Based Voice Call Agent
# Uses Seamless M4T for voice and LangChain for intelligent tool selection

from typing import Dict, Any, List, Optional
import json
from policy_metadata import (
    get_dynamic_policy_details, 
    refresh_policies_catalog,
    calculate_premium,
    load_dynamic_policies
)
from conversation_router import conversation_router

class AgentTools:
    """Tools available to the voice call agent"""
    
    def __init__(self, rag_retriever, user_policies=None):
        self.rag_retriever = rag_retriever
        self.user_policies = user_policies or []
    
    def get_policy_information(self, policy_name: str) -> str:
        """
        Get detailed information about a specific LIC policy.
        
        Args:
            policy_name: Name of the policy (e.g., "Jeevan Anand", "Jeevan Umang")
        
        Returns:
            Detailed policy information including features, eligibility, and benefits
        """
        # Load current policies
        policies = load_dynamic_policies()
        
        # Find matching policy
        policy_id = None
        for pid, policy in policies.items():
            if policy_name.lower() in policy['name'].lower():
                policy_id = pid
                break
        
        if policy_id:
            details = get_dynamic_policy_details(policy_id)
            policy = policies[policy_id]
            
            response = f"{details}\n\n"
            response += f"**Eligibility**: Age {policy['min_age']} to {policy['max_age']} years\n"
            response += f"**Minimum Sum Assured**: ₹{policy['min_sum_assured']:,}"
            return response
        else:
            all_policies = ", ".join([p['name'] for p in policies.values()])
            return f"I couldn't find a policy named '{policy_name}'. Available policies are: {all_policies}"
    
    def calculate_policy_premium(self, policy_name: str, age: int, sum_assured: int, 
                                term: int, is_smoker: bool = False) -> str:
        """
        Calculate approximate premium for a policy.
        
        Args:
            policy_name: Name of the policy
            age: Applicant's age
            sum_assured: Desired sum assured amount
            term: Policy term in years
            is_smoker: Whether applicant uses tobacco
        
        Returns:
            Premium calculation with breakdown
        """
        # Find policy
        policies = load_dynamic_policies()
        policy_id = None
        for pid, policy in policies.items():
            if policy_name.lower() in policy['name'].lower():
                policy_id = pid
                break
        
        if not policy_id:
            return f"Policy '{policy_name}' not found."
        
        user_data = {
            'age': age,
            'sum_assured': sum_assured,
            'term': term,
            'smoker': is_smoker
        }
        
        premium = calculate_premium(policy_id, user_data)
        
        response = f"**Premium Estimate for {policies[policy_id]['name']}**\n\n"
        response += f"- Age: {age} years\n"
        response += f"- Sum Assured: ₹{sum_assured:,}\n"
        response += f"- Term: {term} years\n"
        response += f"- Tobacco User: {'Yes' if is_smoker else 'No'}\n\n"
        response += f"**Estimated Annual Premium: ₹{premium:,}**\n\n"
        response += "_Note: This is an approximate calculation. Final premium may vary based on medical examination and other factors._"
        
        return response
    
    def search_policy_documents(self, query: str) -> str:
        """
        Search through policy documents using RAG to answer specific questions.
        
        Args:
            query: User's question about policies
        
        Returns:
            Answer based on policy documents
        """
        # Use the RAG retriever function
        results = self.rag_retriever(query)
        
        if results and len(results) > 0:
            # Format top results
            response = "Based on our policy documents:\n\n"
            for i, result in enumerate(results[:3], 1):
                response += f"{i}. {result.get('text', '')[:200]}...\n\n"
            return response
        else:
            return "I couldn't find specific information in our documents. Could you rephrase your question?"
    
    def get_user_policies(self) -> str:
        """
        Get information about the logged-in user's existing policies.
        
        Returns:
            List of user's active policies
        """
        if not self.user_policies:
            return "You don't have any active policies yet. Would you like to purchase a new policy?"
        
        response = "**Your Active Policies:**\n\n"
        for i, policy in enumerate(self.user_policies, 1):
            response += f"{i}. **{policy['policy_name']}**\n"
            response += f"   - Policy Number: {policy['policy_number']}\n"
            response += f"   - Type: {policy['policy_type']}\n\n"
        
        return response
    
    def list_all_policies(self) -> str:
        """
        List all available LIC policies with brief descriptions.
        
        Returns:
            Summary of all available policies
        """
        policies = load_dynamic_policies()
        response = "**Available LIC Insurance Policies:**\n\n"
        for i, (policy_id, policy) in enumerate(policies.items(), 1):
            response += f"{i}. **{policy['name']}** - {policy['type']}\n"
            response += f"   {policy.get('ideal_for', 'Life insurance coverage')}\n"
            response += f"   Age: {policy['min_age']}-{policy['max_age']} | Min Cover: ₹{policy['min_sum_assured']:,}\n\n"
        
        return response

class VoiceCallAgent:
    """
    Conversational voice agent for handling calls.
    Uses LangChain-style tool selection and Seamless M4T for voice.
    """
    
    def __init__(self, tools: AgentTools, user_name: str = "customer"):
        self.tools = tools
        self.user_name = user_name
        self.conversation_history = []
        self.available_tools = {
            "get_policy_information": self.tools.get_policy_information,
            "calculate_policy_premium": self.tools.calculate_policy_premium,
            "search_policy_documents": self.tools.search_policy_documents,
            "get_user_policies": self.tools.get_user_policies,
            "list_all_policies": self.tools.list_all_policies
        }
    
    def select_tool(self, user_message: str) -> tuple:
        """
        Intelligently select which tool to use based on user message.
        This is a simplified version - in production, use LangChain's ReAct agent.
        
        Returns:
            (tool_name, should_use_tool, extracted_params)
        """
        message_lower = user_message.lower()
        
        # Premium calculation keywords
        if any(word in message_lower for word in ['premium', 'cost', 'price', 'how much', 'calculate']):
            if any(word in message_lower for word in ['jeevan', 'endowment', 'policy']):
                return "calculate_policy_premium", True, {}
        
        # Specific policy information
        if any(word in message_lower for word in ['tell me about', 'what is', 'explain', 'features of']):
            policies = load_dynamic_policies()
            for policy_name in [p['name'] for p in policies.values()]:
                if policy_name.lower() in message_lower:
                    return "get_policy_information", True, {"policy_name": policy_name}
        
        # User's own policies
        if any(word in message_lower for word in ['my policy', 'my policies', 'what policies do i have']):
            return "get_user_policies", True, {}
        
        # List all policies
        if any(word in message_lower for word in ['all policies', 'available policies', 'what policies', 'list policies']):
            return "list_all_policies", True, {}
        
        # Default to RAG search for specific questions
        if '?' in user_message or any(word in message_lower for word in ['how', 'what', 'when', 'why', 'document']):
            return "search_policy_documents", True, {"query": user_message}
        
        return None, False, {}
    
    def generate_greeting(self) -> str:
        """Generate initial call greeting"""
        return f"Hello {self.user_name}! I'm your LIC AI assistant. I can help you with policy information, premium calculations, and answer any questions about your insurance. How can I help you today?"
    
    def process_message(self, user_message: str) -> str:
        """
        Process user message and generate response.
        Uses tool selection to decide how to respond.
        """
        # Add to history
        self.conversation_history.append({"role": "user", "content": user_message})
        
        # Select appropriate tool
        tool_name, should_use_tool, params = self.select_tool(user_message)
        
        if should_use_tool and tool_name in self.available_tools:
            try:
                tool_func = self.available_tools[tool_name]
                
                # Extract parameters if needed (simplified - in production use better NER)
                if tool_name == "calculate_policy_premium":
                    # This would need better parameter extraction in production
                    response = "To calculate the premium, I'll need some information. What's your age?"
                elif tool_name == "get_policy_information":
                    response = tool_func(**params)
                elif tool_name == "search_policy_documents":
                    response = tool_func(**params)
                else:
                    response = tool_func()
                
            except Exception as e:
                response = f"I encountered an error: {str(e)}. Let me try to help you another way."
        else:
            # General conversational response
            response = self._generate_conversational_response(user_message)
        
        # Add to history
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def _generate_conversational_response(self, user_message: str) -> str:
        """Generate a conversational response for general queries"""
        message_lower = user_message.lower()
        
        if any(greeting in message_lower for greeting in ['hi', 'hello', 'hey']):
            return "Hello! How can I assist you with your insurance needs today?"
        
        elif 'thank' in message_lower:
            return "You're welcome! Is there anything else I can help you with?"
        
        elif any(word in message_lower for word in ['bye', 'goodbye', 'end call']):
            return "Thank you for calling LIC. Have a great day! Goodbye."
        
        else:
            return "I can help you with policy information, premium calculations, and answer questions about your insurance. What would you like to know?"
    
    def get_conversation_summary(self) -> str:
        """Get a summary of the conversation for logging"""
        summary = f"Call with {self.user_name}\n"
        summary += f"Duration: {len(self.conversation_history)} exchanges\n\n"
        summary += "Conversation:\n"
        for msg in self.conversation_history:
            role = "User" if msg["role"] == "user" else "Agent"
            summary += f"{role}: {msg['content'][:100]}...\n"
        return summary

# Helper function to create agent for a user
def create_voice_agent(user_name: str, user_policies: List[Dict], rag_retriever_func) -> VoiceCallAgent:
    """
    Factory function to create a voice call agent for a user.
    
    Args:
        user_name: Name of the user
        user_policies: List of user's policies
        rag_retriever_func: Function to retrieve from RAG system
    
    Returns:
        Configured VoiceCallAgent
    """
    tools = AgentTools(rag_retriever=rag_retriever_func, user_policies=user_policies)
    agent = VoiceCallAgent(tools=tools, user_name=user_name)
    return agent
