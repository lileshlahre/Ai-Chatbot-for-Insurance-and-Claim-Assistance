# Dynamic Policy Metadata Extraction from Indexed PDFs

import json
import os
import re
from typing import Dict, List, Any

def extract_policy_name_from_filename(filename: str) -> str:
    """Extract policy name from PDF filename"""
    # Remove .pdf extension
    name = filename.replace('.pdf', '').replace('_', ' ')
    
    # Common patterns
    patterns = [
        r'Lic[\s_]*(NEW[\s_]*)?(.+?)[\s_]*(Broucher|Brochure|sales|Brochure)',
        r'LIC[\s_]*(.+)',
        r'(.+?)[\s_]*(Plan|Policy)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, name, re.IGNORECASE)
        if match:
            # Get the policy name group
            groups = match.groups()
            for group in groups:
                if group and group.lower() not in ['new', 'broucher', 'brochure', 'sales', 'plan', 'policy', None]:
                    return group.strip().title()
    
    # Fallback: clean up the filename
    return re.sub(r'[\s_]+', ' ', name).strip().title()

def extract_metadata_from_chunks(chunks_text: List[str]) -> Dict[str, Any]:
    """Extract policy metadata from chunk texts using pattern matching"""
    
    combined_text = " ".join(chunks_text[:5])  # Use first 5 chunks for metadata
    
    metadata = {
        "features": [],
        "min_age": None,
        "max_age": None,
        "min_sum_assured": None,
        "policy_type": "Life Insurance"
    }
    
    # Extract age limits
    age_patterns = [
        r'age[\s:]*(\d+)[\s]*to[\s]*(\d+)',
        r'(\d+)[\s]*to[\s]*(\d+)[\s]*years',
        r'minimum[\s]*age[\s:]*(\d+)',
        r'maximum[\s]*age[\s:]*(\d+)'
    ]
    
    for pattern in age_patterns:
        match = re.search(pattern, combined_text, re.IGNORECASE)
        if match:
            groups = match.groups()
            if len(groups) >= 2:
                metadata["min_age"] = int(groups[0])
                metadata["max_age"] = int(groups[1])
                break
            elif 'minimum' in pattern.lower():
                metadata["min_age"] = int(groups[0])
            elif 'maximum' in pattern.lower():
                metadata["max_age"] = int(groups[0])
    
    # Extract sum assured
    sum_patterns = [
        r'minimum[\s]*sum[\s]*assured[\s:]*₹?[\s]*(\d+,?\d*)',
        r'sum[\s]*assured[\s:]*₹?[\s]*(\d+,?\d*)',
    ]
    
    for pattern in sum_patterns:
        match = re.search(pattern, combined_text, re.IGNORECASE)
        if match:
            amount_str = match.group(1).replace(',', '')
            metadata["min_sum_assured"] = int(amount_str)
            break
    
    # Extract features (common insurance terms)
    feature_keywords = [
        'maturity benefit', 'death benefit', 'bonus', 'loan facility',
        'tax benefit', 'premium waiver', 'rider', 'guaranteed',
        'pension', 'annuity', 'survival benefit', 'money back'
    ]
    
    for keyword in feature_keywords:
        if keyword.lower() in combined_text.lower():
            metadata["features"].append(keyword.title())
    
    # Determine policy type
    if any(term in combined_text.lower() for term in ['endowment', 'maturity']):
        metadata["policy_type"] = "Endowment"
    elif any(term in combined_text.lower() for term in ['term', 'protection']):
        metadata["policy_type"] = "Term Insurance"
    elif any(term in combined_text.lower() for term in ['pension', 'annuity']):
        metadata["policy_type"] = "Pension Plan"
    elif any(term in combined_text.lower() for term in ['money back']):
        metadata["policy_type"] = "Money Back"
    
    return metadata

def load_dynamic_policies(index_path="index.json", docs_folder="docs"):
    """Load policy metadata dynamically from indexed PDFs"""
    
    if not os.path.exists(index_path):
        return {}
    
    with open(index_path, 'r', encoding='utf-8') as f:
        index_data = json.load(f)
    
    # Group chunks by original file
    policies_data = {}
    file_chunks = {}
    
    for item in index_data:
        # Skip entries without required fields
        if 'original_file' not in item or 'chunk_file' not in item:
            continue
            
        original_file = item['original_file']
        chunk_file = item['chunk_file']
        
        if original_file not in file_chunks:
            file_chunks[original_file] = []
        
        # Read chunk text
        chunk_path = os.path.join(docs_folder, chunk_file)
        if os.path.exists(chunk_path):
            with open(chunk_path, 'r', encoding='utf-8') as  f:
                chunk_text = f.read()
                file_chunks[original_file].append(chunk_text)
    
    # Create policy metadata for each file
    for filename, chunks in file_chunks.items():
        policy_id = filename.replace('.pdf', '').lower().replace(' ', '_').replace('-', '_')
        policy_name = extract_policy_name_from_filename(filename)
        metadata = extract_metadata_from_chunks(chunks)
        
        policies_data[policy_id] = {
            "id": policy_id,
            "name": policy_name,
            "type": metadata["policy_type"],
            "min_age": metadata["min_age"] or 18,  # Defaults
            "max_age": metadata["max_age"] or 65,
            "min_sum_assured": metadata["min_sum_assured"] or 100000,
            "features": metadata["features"] if metadata["features"] else ["Life Cover", "Insurance Protection"],
            "ideal_for": f"Customers seeking {metadata['policy_type'].lower()} benefits",
            "source_file": filename,
            "chunks_count": len(chunks)
        }
    
    return policies_data

def get_all_dynamic_policies_summary():
    """Returns a formatted summary of all dynamically loaded policies"""
    policies = load_dynamic_policies()
    
    if not policies:
        return "📋 **No policies found.** Please upload policy PDF documents first."
    
    summary = "📋 **Available LIC Policies** (from your documents):\n\n"
    for i, (policy_id, policy) in enumerate(policies.items(), 1):
        summary += f"{i}. **{policy['name']}** ({policy['type']})\n"
        summary += f"   - Source: {policy['source_file']}\n"
        summary += f"   - Age: {policy['min_age']}-{policy['max_age']} years\n"
        if policy['features']:
            summary += f"   - Features: {', '.join(policy['features'][:3])}\n"
        summary += "\n"
    
    return summary

def get_dynamic_policy_details(policy_id: str):
    """Returns detailed information about a dynamically loaded policy"""
    policies = load_dynamic_policies()
    
    if policy_id not in policies:
        return None
    
    policy = policies[policy_id]
    details = f"**{policy['name']}**\n\n"
    details += f"**Type:** {policy['type']}\n"
    details += f"**Eligibility:** Age {policy['min_age']}-{policy['max_age']} years\n"
    details += f"**Minimum Sum Assured:** ₹{policy['min_sum_assured']:,}\n"
    details += f"**Source Document:** {policy['source_file']}\n\n"
    
    if policy['features']:
        details += "**Features:**\n"
        for feature in policy['features']:
            details += f"- {feature}\n"
    
    return details

# For backward compatibility, make this the default catalog
DYNAMIC_POLICIES_CATALOG = {}

def refresh_policies_catalog():
    """Refresh the global policies catalog from indexed files"""
    global DYNAMIC_POLICIES_CATALOG
    DYNAMIC_POLICIES_CATALOG = load_dynamic_policies()
    return DYNAMIC_POLICIES_CATALOG
