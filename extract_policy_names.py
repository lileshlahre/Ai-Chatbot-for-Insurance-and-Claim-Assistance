#!/usr/bin/env python3
"""
Extract all policy names from PDFs to improve ASR correction.
This script reads all PDFs in docs/ folder and extracts policy names.
"""

import os
import re
import fitz  # PyMuPDF
from typing import List, Set

def extract_policy_names_from_pdf(pdf_path: str) -> Set[str]:
    """Extract potential policy names from a PDF"""
    policy_names = set()
    
    try:
        doc = fitz.open(pdf_path)
        
        # Read first 3 pages (usually contain metadata)
        full_text = ""
        for page_num in range(min(3, len(doc))):
            full_text += doc[page_num].get_text()
        
        doc.close()
        
        # Pattern 1: "LIC's [Policy Name]"
        matches = re.findall(r"LIC['\s]*s?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})", full_text, re.MULTILINE)
        policy_names.update(matches)
        
        # Pattern 2: Title case phrases (likely policy names)
        matches = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b', full_text)
        # Filter out common words
        common_words = {'Life Insurance', 'Corporation', 'India', 'Premium', 'Policy', 'Benefit', 'Table', 'Page'}
        policy_names.update([m for m in matches if m not in common_words and len(m.split()) >= 2])
        
        # Pattern 3: From filename
        filename = os.path.basename(pdf_path)
        # Remove .pdf and common patterns
        clean_name = filename.replace('.pdf', '').replace('_', ' ')
        clean_name = re.sub(r'(?i)(lic|new|brochure|sales|plan|\d+)', '', clean_name).strip()
        if clean_name and len(clean_name.split()) >= 2:
            policy_names.add(clean_name.title())
        
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    
    return policy_names

def extract_all_policy_names(docs_folder: str = "docs") -> List[str]:
    """Extract policy names from all PDFs in folder"""
    all_names = set()
    
    if not os.path.exists(docs_folder):
        print(f"Folder {docs_folder} not found")
        return []
    
    for filename in os.listdir(docs_folder):
        if filename.endswith('.pdf'):
            pdf_path = os.path.join(docs_folder, filename)
            print(f"Processing: {filename}")
            names = extract_policy_names_from_pdf(pdf_path)
            all_names.update(names)
            print(f"  Found: {names}")
    
    # Clean and deduplicate
    cleaned_names = []
    for name in all_names:
        # Remove single words
        if len(name.split()) >= 2:
            cleaned_names.append(name.strip())
    
    return sorted(set(cleaned_names))

def update_asr_correction_file(policy_names: List[str]):
    """Update asr_correction.py with extracted policy names"""
    
    # Create additions
    new_policies = '\n'.join([f'    "{name}",  # From PDF extraction' for name in policy_names])
    
    corrections = []
    for name in policy_names:
        # Add common mishearings
        lower = name.lower()
        
        # "Jeevan Azad" -> "life azad", "life free", etc.
        if "jeevan" in lower:
            english_version = lower.replace("jeevan", "life")
            corrections.append(f'    "{english_version}": "{name}",  # Translation correction')
            
        # "Bima" -> "bimah", "beema"
        if "bima" in lower:
            corrections.append(f'    "{lower.replace("bima", "bimah")}": "{name}",')
            corrections.append(f'    "{lower.replace("bima", "beema")}": "{name}",')
    
    new_corrections = '\n'.join(set(corrections))
    
    print("\n" + "="*60)
    print("ADD TO asr_correction.py KNOWN_POLICIES:")
    print("="*60)
    print(new_policies)
    print("\n" + "="*60)
    print("ADD TO asr_correction.py COMMON_CORRECTIONS:")
    print("="*60)
    print(new_corrections)
    print("="*60)

if __name__ == "__main__":
    print("Extracting policy names from PDFs...")
    policy_names = extract_all_policy_names("docs")
    
    print(f"\n✅ Found {len(policy_names)} unique policy names:")
    for name in policy_names:
        print(f"  - {name}")
    
    print("\nGenerating ASR correction updates...")
    update_asr_correction_file(policy_names)
