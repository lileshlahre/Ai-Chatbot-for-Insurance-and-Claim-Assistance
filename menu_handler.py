"""
Menu-Driven Conversation Handler for LIC RAG System

Provides numbered menu system for:
1. Browse available plan categories
2. Browse available policies
3. File a claim (requires login)
"""

import json
import os
from typing import Dict, Optional, List
from knowledge_base_loader import KnowledgeBaseLoader


class MenuHandler:
    """Handles menu-driven conversation flow"""
    
    def __init__(self, kb_path="rag_knowledge_base.json"):
        self.kb_loader = KnowledgeBaseLoader(kb_path)
        self.categories = []
        self.policies_by_category = {}
        self.load_knowledge_base()
        
    def load_knowledge_base(self):
        """Load categories and policies from knowledge base"""
        try:
            if not os.path.exists(self.kb_loader.json_path):
                print(f"⚠️ Knowledge base not found: {self.kb_loader.json_path}")
                return
            
            with open(self.kb_loader.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract categories and policies
            for category in data.get("categories", []):
                cat_name = category.get("category_name", "")
                if cat_name:
                    self.categories.append(cat_name)
                    
                    # Extract policies in this category
                    policies = []
                    for plan in category.get("plans", []):
                        policy_name = plan.get("plan_name", "")
                        if policy_name:
                            policies.append(policy_name)
                    
                    self.policies_by_category[cat_name] = policies
            
            print(f"✅ Menu system loaded: {len(self.categories)} categories, {sum(len(p) for p in self.policies_by_category.values())} policies")
        except Exception as e:
            print(f"❌ Error loading knowledge base for menu: {e}")
    
    def get_greeting(self) -> str:
        """Return greeting message with main menu"""
        greeting = (
            "👋 Welcome to LIC Assistant!\n\n"
            "How can I help you today? Please respond with a number:\n\n"
            "1️⃣ Check available plans (by category)\n"
            "2️⃣ Check available policies (all policies)\n"
            "3️⃣ File a claim\n\n"
            "💬 Or ask me anything about LIC policies directly!"
        )
        return greeting
    
    def handle_response(self, user_input: str, session_state: Dict) -> Dict:
        """
        Handle user response based on current menu state
        
        Returns:
            {
                "message": "Response message",
                "menu_state": "current_menu_state",
                "bypass_rag": bool  # If True, skip RAG retrieval
            }
        """
        user_input = user_input.strip().lower()
        current_state = session_state.get("menu_state", "main")
        
        # --- GLOBAL BACK/PREVIOUS HANDLER ---
        if user_input in ["0", "0️⃣", "back", "previous", "return", "main menu"]:
            if current_state == "category_details":
                # Go back one step to category selection
                return self._show_categories()
            else:
                # For all other states (or if already at main), go back to the very beginning
                return {
                    "message": self.get_greeting(),
                    "menu_state": "main",
                    "bypass_rag": True
                }
        
        # Main menu
        if current_state == "main":
            if user_input in ["1", "one", "1️⃣"]:
                return self._show_categories()
            elif user_input in ["2", "two", "2️⃣"]:
                return self._show_all_policies()
            elif user_input in ["3", "three", "3️⃣"]:
                return self._initiate_claim_filing(session_state)
            else:
                # Not a menu option - allow RAG to handle
                return {
                    "message": None,
                    "menu_state": "main",
                    "bypass_rag": False
                }
        
        # Category selection state
        elif current_state == "category_selection":
            if user_input.isdigit():
                cat_num = int(user_input)
                if 1 <= cat_num <= len(self.categories):
                    session_state["selected_category"] = self.categories[cat_num - 1]
                    return self._show_category_details(session_state)
                else:
                    return {
                        "message": f"❌ Invalid selection. Please choose 1-{len(self.categories)} or 0 to go back.",
                        "menu_state": "category_selection",
                        "bypass_rag": True
                    }
            else:
                # Allow RAG to handle
                return {
                    "message": None,
                    "menu_state": "main",
                    "bypass_rag": False
                }
        
        # Category details state
        elif current_state == "category_details":
            cat_name = session_state.get("selected_category")
            policies = self.policies_by_category.get(cat_name, [])
            
            if user_input.isdigit():
                policy_num = int(user_input)
                if 1 <= policy_num <= len(policies):
                    policy_name = policies[policy_num - 1]
                    # Return RAG query for this specific policy
                    return {
                        "message": None,
                        "menu_state": "main",
                        "bypass_rag": False,
                        "rag_query": f"Tell me about {policy_name} policy"
                    }
                else:
                    return {
                        "message": f"❌ Invalid selection. Please choose 1-{len(policies)} or 0 to go back.",
                        "menu_state": "category_details",
                        "bypass_rag": True
                    }
            else:
                # Allow RAG to handle
                return {
                    "message": None,
                    "menu_state": "main",
                    "bypass_rag": False
                }
        
        # Default - allow RAG
        return {
            "message": None,
            "menu_state": "main",
            "bypass_rag": False
        }
    
    def _show_categories(self) -> Dict:
        """Show all plan categories"""
        message = "📋 **Available Plan Categories:**\n\n"
        for i, cat in enumerate(self.categories, 1):
            message += f"{i}. {cat}\n"
        
        message += "\n0️⃣ Back to Main Menu"
        message += "\n\n💬 Want to know more about a category? Respond with the category number!"
        
        return {
            "message": message,
            "menu_state": "category_selection",
            "bypass_rag": True
        }
    
    def _show_all_policies(self) -> Dict:
        """Show all policies grouped by category"""
        message = "🏦 **All Available LIC Policies:**\n\n"
        
        for cat_name in self.categories:
            message += f"**{cat_name}:**\n"
            policies = self.policies_by_category.get(cat_name, [])
            for policy in policies:
                # Clean up "LIC's" prefix for display
                display_name = policy.replace("LIC's ", "").replace("LIC ", "")
                message += f"  • {display_name}\n"
            message += "\n"
        
        message += "0️⃣ Back to Main Menu\n"
        message += "💬 Ask me about any policy to learn more!"
        
        return {
            "message": message,
            "menu_state": "main",
            "bypass_rag": True
        }
    
    def _show_category_details(self, session_state: Dict) -> Dict:
        """Show policies within selected category"""
        cat_name = session_state.get("selected_category")
        policies = self.policies_by_category.get(cat_name, [])
        
        message = f"📂 **{cat_name} Plans:**\n\n"
        for i, policy in enumerate(policies, 1):
            display_name = policy.replace("LIC's ", "").replace("LIC ", "")
            message += f"{i}. {display_name}\n"
        
        message += "\n0️⃣ Back to Categories"
        message += "\n\n💬 Want to know more about a specific plan? Respond with the plan number!"
        
        return {
            "message": message,
            "menu_state": "category_details",
            "bypass_rag": True
        }
    
    def _initiate_claim_filing(self, session_state: Dict) -> Dict:
        """Initiate claim filing process (check login)"""
        # Check if user is logged in
        is_logged_in = session_state.get("logged_in", False)
        user_name = session_state.get("user_name", "")
        
        if is_logged_in:
            message = (
                f"👤 Welcome back, {user_name}!\n\n"
                "📝 **Claim Filing Menu:**\n\n"
                "1️⃣ Death Claim\n"
                "2️⃣ Maturity Claim\n"
                "3️⃣ Surrender Claim\n"
                "4️⃣ Loan Against Policy\n\n"
                "0️⃣ Back to Main Menu\n\n"
                "Please select the type of claim:"
            )
            return {
                "message": message,
                "menu_state": "claim_type_selection",
                "bypass_rag": True
            }
        else:
            message = (
                "🔐 **Login Required**\n\n"
                "To file a claim, you need to log in first.\n\n"
                "Please provide your policy number and registered mobile number:\n"
                "Format: `POLICY:123456789 MOBILE:9876543210`\n\n"
                "0️⃣ Back to Main Menu"
            )
            return {
                "message": message,
                "menu_state": "login_prompt",
                "bypass_rag": True
            }


def create_menu_handler(kb_path="rag_knowledge_base.json") -> MenuHandler:
    """Factory function to create menu handler"""
    return MenuHandler(kb_path)