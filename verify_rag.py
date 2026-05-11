import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

# Mock Flask app context if needed, or just import state
from app import load_models, state

def test_rag_integration():
    print("🚀 Starting RAG Verification...")
    
    # 1. Initialize
    print("\n1️⃣  Initializing Models...")
    load_models()
    
    if not state["rag_engine"]:
        print("❌ RagEngine not initialized!")
        return
    
    rag = state["rag_engine"]
    print("✅ RagEngine initialized successfully")
    
    # 2. Test Adaptive Routing
    print("\n2️⃣  Testing Adaptive Routing...")
    query = "What is the death benefit for Jeevan Azad?"
    print(f"   Query: '{query}'")
    
    if rag.router:
        intent = rag.router.extract_intent_with_confidence(query)
        print(f"   Extracted Intent: {intent}")
        if "policy_name" in intent and "Jeevan Azad" in intent["policy_name"]["value"]:
            print("   ✅ Intent extraction working")
        else:
            print("   ⚠️ Intent extraction might be weak")
    else:
        print("   ⚠️ Router not available")
        
    # 3. Test Retrieval
    print("\n3️⃣  Testing Retrieval...")
    results = rag.retrieve(query)
    print(f"   Retrieval Result Length: {len(results)}")
    if "Jeevan Azad" in results:
        print("   ✅ Retrieved relevant content (found 'Jeevan Azad')")
    else:
        print("   ⚠️ Retrieval might be missing key terms")
        
    # 4. Test Generation (Self-RAG)
    print("\n4️⃣  Testing Generation (Self-RAG)...")
    # We use a simple non-streaming call
    response = rag.chat_with_validation(query)
    print(f"   Response: {response.get('answer', '')[:200]}...")
    print(f"   Confidence: {response.get('confidence')}")
    print(f"   Validation Passed: {response.get('validation_passed')}")
    
    if response.get('answer'):
        print("   ✅ Generation working")
    else:
        print("   ❌ Generation failed")

if __name__ == "__main__":
    test_rag_integration()
