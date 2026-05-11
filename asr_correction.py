# Post-ASR Correction for Insurance Policy Names
# Fixes M4T transcription errors for domain-specific terms

import os
from difflib import SequenceMatcher
import re

# Known LIC policy names (populated from PDFs + manual additions)
KNOWN_POLICIES = [
    # Main policies
    "Bima Ratna", "New Bima Ratna",
    "Jeevan Azad", "New Jeevan Azad",
    "Jeevan Anand", "New Jeevan Anand",
    "Jeevan Umang",
    "Jeevan Lakshya",
    "Jeevan Labh",
    "Jeevan Utsav",
    "Jeevan Shiromani",
    "Amritbaal",
    "Bima Jyoti",
    "New Endowment Plan",
    "Aam Aadmi Bima Yojana",
    
    # Riders
    "Accident Benefit Rider",
    "Premium Waiver Benefit Rider",
    "Disability Benefit Rider",
    "Linked Accidental Death Benefit",
]

# Common mishearings and corrections
# CRITICAL: These prevent Hindi→English translations!
COMMON_CORRECTIONS = {
    # Bima variations
    "bimah ratna": "Bima Ratna",
    "beema ratna": "Bima Ratna",
    "bima ratana": "Bima Ratna",
    "beema ratana": "Bima Ratna",
    "bhima ratna": "Bima Ratna",
    "dima ratna": "Bima Ratna",
    "beema ratana": "Bima Ratna",
    "bhima raatna": "Bima Ratna",
    "peema ratna": "Bima Ratna",
    
    # CRITICAL: Catch full translations to English
    "insurance policy": "Bima Ratna",  # Most common mistranslation
    "the insurance policy": "Bima Ratna",
    "about insurance policy": "about Bima Ratna policy",
    "the insurance plan": "Bima Ratna",
    
    # Jeevan Azad (MOST IMPORTANT - prevents "life free" translation)
    "life azad": "Jeevan Azad",
    "life aziz": "Jeevan Azad",
    "life free": "Jeevan Azad",  # "Azad" means "free" in Hindi - MUST catch this!
    "life is free": "Jeevan Azad",
    "jeevan free": "Jeevan Azad",
    "jivan azad": "Jeevan Azad",
    "jeewan azad": "Jeevan Azad",
    
    # Jeevan Anand
    "life anan": "Jeevan Anand",
    "life anand": "Jeevan Anand",
    "life happiness": "Jeevan Anand",  # "Anand" means "happiness"
    "jeevan anan": "Jeevan Anand",
    "jeewan anand": "Jeevan Anand",
    "jivan anand": "Jeevan Anand",
    
    # Jeevan Umang
    "life umang": "Jeevan Umang",
    "jeevan umung": "Jeevan Umang",
    "jeewan umang": "Jeevan Umang",
    
    # Jeevan Lakshya
    "life lakshya": "Jeevan Lakshya",
    "life laksh": "Jeevan Lakshya",
    "jeevan laksh": "Jeevan Lakshya",
    "jeewan lakshya": "Jeevan Lakshya",
    
    # Jeevan Labh
    "life labh": "Jeevan Labh",
    "life lav": "Jeevan Labh",
    "jeevan lav": "Jeevan Labh",
    "jeewan labh": "Jeevan Labh",
    
    # Jeevan Utsav
    "life utsav": "Jeevan Utsav",
    "jeewan utsav": "Jeevan Utsav",
    "jivan utsav": "Jeevan Utsav",
    
    # Amritbaal
    "amrit baal": "Amritbaal",
    "amritbal": "Amritbaal",
    "amrit ball": "Amritbaal",
}

def fuzzy_match_policy_name(text, policy_names=KNOWN_POLICIES, threshold=0.6):
    """
    Find the best matching policy name using fuzzy string matching.
    
    Args:
        text: Text to search for policy names
        policy_names: List of known policy names
        threshold: Minimum similarity score (0-1)
    
    Returns:
        Corrected text with best matching policy names
    """
    words = text.lower().split()
    
    # Try matching bi-grams and tri-grams
    for n in [3, 2, 1]:  # Try longer phrases first
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            
            best_match = None
            best_score = threshold
            
            for policy in policy_names:
                similarity = SequenceMatcher(None, phrase, policy.lower()).ratio()
                
                if similarity > best_score:
                    best_score = similarity
                    best_match = policy
            
            if best_match:
                # Replace the phrase with the correct policy name
                text = text.replace(phrase, best_match, 1)  # Case-insensitive would be better
                return text  # Return after first match
    
    return text

def correct_asr_transcription(transcribed_text):
    """
    Correct common ASR errors in insurance domain.
    
    CRITICAL: Handles Hindi-to-English translation errors like:
    - "Jeevan Azad" → "Life Free" (WRONG)
    - "Jeevan Anand" → "Life Happiness" (WRONG)
    
    Args:
        transcribed_text: Raw ASR output
    
    Returns:
        Corrected transcription
    """
    original = transcribed_text
    corrected = transcribed_text  # Don't lowercase yet - preserve case
    
    # Step 1: CRITICAL - Fix full sentence translations FIRST
    # Catch patterns like "tell me about the insurance policy"
    insurance_pattern = r"(?:tell me about|about|regarding|what is|explain)\s+(?:the\s+)?insurance\s+(?:policy|plan)"
    if re.search(insurance_pattern, corrected, re.IGNORECASE):
        # User probably said a policy name that got translated
        # Default to most common: Bima Ratna (adjust based on context if needed)
        corrected = re.sub(insurance_pattern, "tell me about Bima Ratna policy", corrected, flags=re.IGNORECASE)
        print(f"🔄 Fixed translated query: 'insurance policy' → 'Bima Ratna policy'")
    
    # Step 2: Fix specific translations (before fuzzy matching)
    # This catches "life X" → "Jeevan X" mistakes
    translation_fixes = {
        "insurance policy": "Bima Ratna",
        "insurance plan": "Bima Ratna",
        "life free": "Jeevan Azad",
        "life is free": "Jeevan Azad",
        "life azad": "Jeevan Azad",
        "life aziz": "Jeevan Azad",
        "life happiness": "Jeevan Anand",
        "life anand": "Jeevan Anand",
        "life umang": "Jeevan Umang",
        "life lakshya": "Jeevan Lakshya",
        "life labh": "Jeevan Labh",
        "life utsav": "Jeevan Utsav",
    }
    
    # Apply translation fixes (case-insensitive)
    corrected_lower = corrected.lower()
    for wrong, right in translation_fixes.items():
        if wrong in corrected_lower:
            # Find and replace preserving case
            pattern = re.compile(re.escape(wrong), re.IGNORECASE)
            corrected = pattern.sub(right, corrected)
            print(f"🔄 Translation fix: '{wrong}' → '{right}'")
    
    # Step 2: Apply known corrections (after translation fixes)
    corrected_lower = corrected.lower()
    for wrong, right in COMMON_CORRECTIONS.items():
        if right is not None and wrong in corrected_lower:
            # Use word boundaries to prevent substring matching (e.g. "jeevan anan" inside "Jeevan Anand")
            pattern = re.compile(r'\b' + re.escape(wrong) + r'\b', re.IGNORECASE)
            corrected = pattern.sub(right, corrected)
            print(f"✓ Corrected '{wrong}' → '{right}'")
    
    # Step 3: Fuzzy match against known policies
    # Look for patterns like "tell me about X policy"
    policy_pattern = r"(?:tell me about|what is|explain|about|regarding)\s+(.+?)\\s+(?:policy|plan|scheme|insurance)"
    match = re.search(policy_pattern, corrected, re.IGNORECASE)
    
    if match:
        suspected_policy = match.group(1).strip()
        
        # Try to find best matching policy
        best_match = None
        best_score = 0.5  # Threshold
        
        for policy in KNOWN_POLICIES:
            similarity = SequenceMatcher(None, suspected_policy.lower(), policy.lower()).ratio()
            
            # Also check phonetic similarity (removing common variations)
            normalized_suspected = suspected_policy.lower().replace('h', '').replace('ee', 'i')
            normalized_policy = policy.lower().replace('h', '').replace('ee', 'i')
            phonetic_sim = SequenceMatcher(None, normalized_suspected, normalized_policy).ratio()
            
            final_score = max(similarity, phonetic_sim)
            
            if final_score > best_score:
                best_score = final_score
                best_match = policy
        
        if best_match:
            corrected = corrected.replace(suspected_policy, best_match)
            print(f"🎯 Fuzzy matched '{suspected_policy}' → '{best_match}' (score: {best_score:.2f})")
    
    # Step 4: Final cleanup - fix capitalization for all known policies
    for policy in KNOWN_POLICIES:
        pattern = re.compile(re.escape(policy), re.IGNORECASE)
        corrected = pattern.sub(policy, corrected)
    
    if corrected != original:
        print(f"📝 ASR Correction: '{original}' → '{corrected}'")
        return corrected
    
    return original  # Return original if no changes

def add_policy_names_from_index(index_path="index.json"):
    """
    Dynamically add policy names from indexed documents.
    Call this after loading docs to update KNOWN_POLICIES.
    """
    global KNOWN_POLICIES
    
    if not os.path.exists(index_path):
        return
    
    import json
    with open(index_path, 'r') as f:
        index = json.load(f)
    
    for item in index:
        filename = item.get('original_file', '')
        # Extract policy name from filename
        name = filename.replace('.pdf', '').replace('_', ' ').strip()
        
        # Clean up common patterns
        name = re.sub(r'(?i)(lic|new|brochure|sales|plan)', '', name).strip()
        
        if name and name not in KNOWN_POLICIES:
            KNOWN_POLICIES.append(name)
            print(f"Added policy: {name}")

def add_policy_names_from_knowledge_base(kb_path="rag_knowledge_base.json"):
    """
    Load policy names from knowledge base JSON.
    This is the preferred method for getting accurate policy names.
    """
    global KNOWN_POLICIES
    
    if not os.path.exists(kb_path):
        print(f"⚠️ Knowledge base not found: {kb_path}")
        return
    
    try:
        from knowledge_base_loader import KnowledgeBaseLoader
        
        loader = KnowledgeBaseLoader(kb_path)
        policy_names = loader.get_all_policy_names()
        
        added_count = 0
        for policy_name in policy_names:
            # Clean up "LIC's" prefix and normalize
            clean_name = policy_name.replace("LIC's ", "").replace("LIC ", "").strip()
            
            if clean_name and clean_name not in KNOWN_POLICIES:
                KNOWN_POLICIES.append(clean_name)
                added_count += 1
            
            # Also add original with "LIC's"
            if policy_name not in KNOWN_POLICIES:
                KNOWN_POLICIES.append(policy_name)
                added_count += 1
        
        print(f"✅ Added {added_count} policy names from knowledge base")
        print(f"📋 Total known policies: {len(KNOWN_POLICIES)}")
        
    except Exception as e:
        print(f"❌ Error loading from knowledge base: {e}")

# Auto-load policy names from knowledge base on import
try:
    add_policy_names_from_knowledge_base()
except:
    pass  # Fail silently if knowledge base not available


# Phonetic distance calculation (for better matching)
def phonetic_distance(s1, s2):
    """
    Calculate phonetic distance between two strings.
    Useful for matching "Bima" vs "Bimah" vs "Beema"
    """
    # Simple phonetic normalization
    def normalize(s):
        s = s.lower()
        # Common phonetic equivalences in Hindi-English
        s = s.replace('ph', 'f')
        s = s.replace('aa', 'a')
        s = s.replace('ee', 'i')
        s = s.replace('oo', 'u')
        s = s.replace('h', '')  # Remove aspirated h
        return s
    
    n1 = normalize(s1)
    n2 = normalize(s2)
    
    return SequenceMatcher(None, n1, n2).ratio()
