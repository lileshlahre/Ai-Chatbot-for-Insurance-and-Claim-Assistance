"""
Insurance Tools for LangChain Agent

Defines the tools available to the insurance agent:
1. RAGInfoTool - Fetch policy information from knowledge base
2. ReasoningTool - Apply reasoning on fetched data
3. LLMExplanationTool - Explain/simplify/translate policy terms
4. ClaimProcessTool - Handle claim filing flow
5. OutOfScopeHandler - Reject non-insurance queries
"""

import re
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


@dataclass
class ToolResult:
    """Result from a tool execution"""
    success: bool
    content: str
    source: str  # "RAG", "LLM", "DATABASE", "GUARDRAIL"
    tool_name: str
    metadata: Optional[Dict[str, Any]] = None


class ToolLogger:
    """Centralized tool logging for transparency"""
    
    @staticmethod
    def log(tool_name: str, action: str, details: str = "", source: str = ""):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] 🔧 TOOL: {tool_name}")
        print(f"         📋 ACTION: {action}")
        if details:
            print(f"         📥 DETAILS: {details[:100]}{'...' if len(details) > 100 else ''}")
        if source:
            print(f"         📌 SOURCE: {source}")


class RAGInfoTool:
    """
    Fetches policy information from the RAG knowledge base.
    
    Use for: Direct policy queries, eligibility, features, etc.
    NOT for: Calculations, comparisons, explanations.
    """
    
    name = "rag_policy_info"
    description = "Fetch policy details, eligibility, coverage, features from the official policy database. Use this for direct information requests about specific policies."
    
    def __init__(self, rag_engine):
        self.rag_engine = rag_engine
    
    def execute(self, query: str, top_k: int = 3) -> ToolResult:
        """
        Execute RAG retrieval for policy information.
        
        Args:
            query: The user's query
            top_k: Number of top results to retrieve
            
        Returns:
            ToolResult with retrieved context
        """
        ToolLogger.log(self.name, "Retrieving policy information", query, "RAG_DATABASE")
        
        try:
            # Use the RAG engine's retrieve method
            context = self.rag_engine.retrieve(query, top_k=top_k)
            
            if not context or context.strip() == "":
                return ToolResult(
                    success=False,
                    content="I couldn't find relevant policy information in our database for this query.",
                    source="RAG",
                    tool_name=self.name,
                    metadata={"query": query, "results_found": 0}
                )
            
            return ToolResult(
                success=True,
                content=context,
                source="RAG",
                tool_name=self.name,
                metadata={"query": query, "top_k": top_k}
            )
            
        except Exception as e:
            ToolLogger.log(self.name, f"Error: {str(e)}", "", "ERROR")
            return ToolResult(
                success=False,
                content=f"Error retrieving policy information: {str(e)}",
                source="RAG",
                tool_name=self.name
            )


class ReasoningTool:
    """
    Applies logical reasoning on fetched policy data.
    
    Use for: Comparisons, calculations, scenario analysis, recommendations.
    Requires: RAG context to be fetched first.
    """
    
    name = "policy_reasoning"
    description = "Apply logical reasoning, comparison, or calculation on policy data. Use after fetching relevant policy information."
    
    REASONING_PROMPT = """You are an LIC insurance expert. Based on the policy information provided, answer the user's question with logical reasoning.

RULES:
1. ONLY use information from the provided context
2. For comparisons, list clear pros/cons
3. For calculations, show your work
4. For scenarios, cite relevant policy terms
5. If information is insufficient, say so clearly
6. Be specific with numbers and terms

Context (Policy Information):
{context}

User Question: {query}

Provide a detailed, reasoned answer:"""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def execute(self, query: str, context: str, history: List[Dict] = None) -> ToolResult:
        """
        Execute reasoning on retrieved context.
        
        Args:
            query: User's question requiring reasoning
            context: Retrieved policy information from RAG
            history: Conversation history
            
        Returns:
            ToolResult with reasoned answer
        """
        ToolLogger.log(self.name, "Applying reasoning to policy data", query, "LLM_REASONING")
        
        if not context or context.strip() == "":
            return ToolResult(
                success=False,
                content="I need policy information to reason about. Let me retrieve relevant data first.",
                source="LLM",
                tool_name=self.name
            )
        
        try:
            prompt = self.REASONING_PROMPT.format(context=context, query=query)
            
            messages = [
                {"role": "system", "content": "You are an expert LIC insurance advisor. Provide clear, accurate reasoning based on policy data."},
                {"role": "user", "content": prompt}
            ]
            
            # Add history if available
            if history:
                for msg in history[-3:]:  # Last 3 turns
                    if msg.get("role") in ["user", "assistant"]:
                        messages.insert(-1, msg)
            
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
                    max_new_tokens=512,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            return ToolResult(
                success=True,
                content=response,
                source="LLM_REASONING",
                tool_name=self.name,
                metadata={"query": query, "context_length": len(context)}
            )
            
        except Exception as e:
            ToolLogger.log(self.name, f"Reasoning error: {str(e)}", "", "ERROR")
            return ToolResult(
                success=False,
                content=f"Error during reasoning: {str(e)}",
                source="LLM",
                tool_name=self.name
            )


class LLMExplanationTool:
    """
    Explains, simplifies, or translates policy terms.
    
    Use for: Term explanations, simplification, Hindi translation.
    Does NOT: Introduce new policy facts.
    """
    
    name = "explain_terms"
    description = "Explain insurance terms, simplify policy language, or translate to Hindi. Does not provide new policy facts."
    
    EXPLANATION_PROMPT = """You are a friendly insurance educator. {task_instruction}

RULES:
1. Explain in simple, everyday language
2. Use analogies when helpful
3. Do NOT introduce new policy facts
4. If asked to translate, provide both Hindi and English
5. Keep explanations concise but complete

{context_section}

User Request: {query}

Your explanation:"""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def execute(self, query: str, context: str = "", task_type: str = "explain") -> ToolResult:
        """
        Execute explanation/simplification/translation.
        
        Args:
            query: User's request
            context: Optional context for grounded explanation
            task_type: "explain", "simplify", or "translate"
            
        Returns:
            ToolResult with explanation
        """
        task_instructions = {
            "explain": "Explain the insurance term or concept clearly.",
            "simplify": "Simplify this policy language for a common person.",
            "translate": "Translate and explain in Hindi (use Hinglish if needed)."
        }
        
        task_instruction = task_instructions.get(task_type, task_instructions["explain"])
        
        ToolLogger.log(self.name, f"Explaining ({task_type})", query[:50], "LLM_ONLY")
        
        try:
            context_section = f"Reference Context:\n{context}" if context else ""
            
            prompt = self.EXPLANATION_PROMPT.format(
                task_instruction=task_instruction,
                context_section=context_section,
                query=query
            )
            
            messages = [
                {"role": "system", "content": "You are a helpful insurance educator. Explain things simply."},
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
                    max_new_tokens=300,
                    temperature=0.5,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            return ToolResult(
                success=True,
                content=response,
                source="LLM_ONLY",
                tool_name=self.name,
                metadata={"task_type": task_type}
            )
            
        except Exception as e:
            ToolLogger.log(self.name, f"Explanation error: {str(e)}", "", "ERROR")
            return ToolResult(
                success=False,
                content=f"Error during explanation: {str(e)}",
                source="LLM",
                tool_name=self.name
            )


class OutOfScopeHandler:
    """
    Handles out-of-scope queries with appropriate rejection.
    
    Rejects: Political, fiction, non-insurance topics.
    Redirects: Back to insurance assistance.
    """
    
    name = "guardrail_reject"
    description = "Rejects non-insurance queries and redirects user."
    
    REJECTION_MESSAGES = {
        "political": "I'm an insurance assistant and cannot discuss political topics. However, I'd be happy to help you with:\n• Understanding LIC policies\n• Comparing insurance plans\n• Filing claims\n• Answering policy questions\n\nHow can I assist you with your insurance needs?",
        
        "fiction": "I'm specifically designed to help with insurance matters, not entertainment or fiction. I can assist you with:\n• Policy information and comparison\n• Claim filing guidance\n• Insurance term explanations\n\nWhat insurance question can I help you with?",
        
        "general": "I specialize in LIC insurance and claims assistance. I'm not able to help with topics outside this domain.\n\nI can help you with:\n• Understanding policy benefits and eligibility\n• Comparing different insurance plans\n• Guiding you through claim filing\n• Explaining insurance terminology\n\nWould you like to ask about any of these?"
    }
    
    def execute(self, query: str, rejection_type: str = "general") -> ToolResult:
        """
        Generate appropriate rejection message.
        
        Args:
            query: The off-topic query
            rejection_type: "political", "fiction", or "general"
            
        Returns:
            ToolResult with rejection message
        """
        ToolLogger.log(self.name, f"Rejecting out-of-scope query ({rejection_type})", query[:30], "GUARDRAIL")
        
        message = self.REJECTION_MESSAGES.get(rejection_type, self.REJECTION_MESSAGES["general"])
        
        return ToolResult(
            success=True,  # Rejection is successful handling
            content=message,
            source="GUARDRAIL",
            tool_name=self.name,
            metadata={"rejection_type": rejection_type, "original_query": query}
        )


class InsuranceToolkit:
    """
    Container for all insurance tools.
    Provides easy access and tool selection.
    """
    
    def __init__(self, rag_engine, model, tokenizer, device: str = "cuda"):
        self.rag_info = RAGInfoTool(rag_engine)
        self.reasoning = ReasoningTool(model, tokenizer, device)
        self.explanation = LLMExplanationTool(model, tokenizer, device)
        self.guardrail = OutOfScopeHandler()
        
        # Tool registry for dynamic access
        self.tools = {
            "rag_policy_info": self.rag_info,
            "policy_reasoning": self.reasoning,
            "explain_terms": self.explanation,
            "guardrail_reject": self.guardrail
        }
    
    def get_tool(self, tool_name: str):
        """Get tool by name"""
        return self.tools.get(tool_name)
    
    def list_tools(self) -> List[Dict[str, str]]:
        """List all available tools"""
        return [
            {"name": name, "description": tool.description}
            for name, tool in self.tools.items()
        ]


def create_toolkit(rag_engine, model, tokenizer, device: str = "cuda") -> InsuranceToolkit:
    """Factory function to create the insurance toolkit"""
    return InsuranceToolkit(rag_engine, model, tokenizer, device)
