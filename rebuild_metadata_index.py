"""
Rebuild Index with Enhanced Metadata

This script processes all existing document chunks and extracts
comprehensive metadata with confidence scoring for soft routing.

Usage:
    python rebuild_metadata_index.py

This will:
1. Read the existing index.json
2. Extract metadata from each chunk using MetadataExtractor
3. Add metadata and confidence fields to each entry
4. Save the enhanced index.json
5. Generate a metadata report for human review
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any, Tuple
from collections import defaultdict

from adaptive_router import MetadataExtractor, extract_metadata_from_chunk


# Configuration
DOCS_DIR = "docs"
INDEX_PATH = "index.json"
OUTPUT_PATH = "index.json"  # Overwrite existing
REPORT_PATH = "metadata_extraction_report.json"


def load_index() -> List[Dict[str, Any]]:
    """Load existing index"""
    if not os.path.exists(INDEX_PATH):
        print(f"❌ Index file not found: {INDEX_PATH}")
        return []
    
    with open(INDEX_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_chunk_text(chunk_file: str) -> str:
    """Load text from chunk file"""
    chunk_path = os.path.join(DOCS_DIR, chunk_file)
    if os.path.exists(chunk_path):
        with open(chunk_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""


def extract_all_metadata(index_data: List[Dict]) -> Tuple[List[Dict], Dict]:
    """
    Process all index entries and extract metadata.
    
    Returns:
        Tuple of (enhanced_index, extraction_report)
    """
    extractor = MetadataExtractor()
    
    # Group entries by original file for consistent metadata
    file_groups = defaultdict(list)
    for entry in index_data:
        file_groups[entry['original_file']].append(entry)
    
    enhanced_entries = []
    report = {
        'timestamp': datetime.now().isoformat(),
        'total_files': len(file_groups),
        'total_chunks': len(index_data),
        'policies_found': [],
        'low_confidence_items': [],
        'extraction_stats': {
            'uin_found': 0,
            'policy_name_found': 0,
            'age_found': 0,
            'sum_assured_found': 0,
            'riders_found': 0
        }
    }
    
    print(f"📁 Processing {len(file_groups)} files with {len(index_data)} total chunks...")
    
    for file_idx, (original_file, chunks) in enumerate(file_groups.items()):
        print(f"  [{file_idx+1}/{len(file_groups)}] Processing: {original_file[:50]}...")
        
        # Combine first few chunks for better metadata extraction
        combined_text = "\n".join([
            load_chunk_text(c['chunk_file']) for c in chunks[:5]
        ])
        
        # Extract metadata for this file
        file_metadata, file_confidence = extract_metadata_from_chunk(combined_text, original_file)
        
        # Track extraction results
        if file_metadata.get('uin'):
            report['extraction_stats']['uin_found'] += 1
        if file_metadata.get('policy_name'):
            report['extraction_stats']['policy_name_found'] += 1
            report['policies_found'].append({
                'file': original_file,
                'name': file_metadata['policy_name'],
                'uin': file_metadata.get('uin', ''),
                'type': file_metadata.get('policy_type', 'Unknown')
            })
        if file_metadata.get('min_entry_age') is not None:
            report['extraction_stats']['age_found'] += 1
        if file_metadata.get('min_sum_assured') is not None:
            report['extraction_stats']['sum_assured_found'] += 1
        if file_metadata.get('available_riders'):
            report['extraction_stats']['riders_found'] += 1
        
        # Check for low confidence items
        for field, conf in file_confidence.items():
            if 0 < conf < 0.8:
                report['low_confidence_items'].append({
                    'file': original_file,
                    'field': field,
                    'confidence': conf,
                    'value': file_metadata.get(field)
                })
        
        # Apply metadata to all chunks from this file
        for chunk in chunks:
            enhanced_entry = chunk.copy()
            enhanced_entry['metadata'] = file_metadata
            enhanced_entry['metadata_confidence'] = file_confidence
            enhanced_entries.append(enhanced_entry)
    
    return enhanced_entries, report


def save_index(enhanced_data: List[Dict]):
    """Save enhanced index"""
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(enhanced_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved enhanced index to: {OUTPUT_PATH}")


def save_report(report: Dict):
    """Save extraction report"""
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"📊 Saved extraction report to: {REPORT_PATH}")


def print_summary(report: Dict):
    """Print extraction summary"""
    print("\n" + "="*60)
    print("📋 METADATA EXTRACTION SUMMARY")
    print("="*60)
    
    stats = report['extraction_stats']
    total = report['total_files']
    
    print(f"\n📁 Total files processed: {total}")
    print(f"📄 Total chunks: {report['total_chunks']}")
    
    print(f"\n🔍 Extraction Results:")
    print(f"   • UIN found:         {stats['uin_found']}/{total} ({100*stats['uin_found']/total:.1f}%)")
    print(f"   • Policy name found: {stats['policy_name_found']}/{total} ({100*stats['policy_name_found']/total:.1f}%)")
    print(f"   • Age limits found:  {stats['age_found']}/{total} ({100*stats['age_found']/total:.1f}%)")
    print(f"   • Sum assured found: {stats['sum_assured_found']}/{total} ({100*stats['sum_assured_found']/total:.1f}%)")
    print(f"   • Riders found:      {stats['riders_found']}/{total} ({100*stats['riders_found']/total:.1f}%)")
    
    print(f"\n⚠️  Items flagged for human review: {len(report['low_confidence_items'])}")
    
    if report['policies_found']:
        print(f"\n✅ Policies Identified:")
        unique_policies = {}
        for p in report['policies_found']:
            key = (p['name'], p.get('uin', ''))
            if key not in unique_policies:
                unique_policies[key] = p
        
        for i, (_, policy) in enumerate(sorted(unique_policies.items()), 1):
            uin_str = f" (UIN: {policy['uin']})" if policy['uin'] else ""
            print(f"   {i}. {policy['name']}{uin_str} - {policy['type']}")
    
    print("\n" + "="*60)


def main():
    print("🚀 Starting Metadata Index Rebuild...")
    print("-"*60)
    
    # Load existing index
    index_data = load_index()
    if not index_data:
        print("No index data found. Please run the indexing process first.")
        return
    
    # Extract metadata
    enhanced_data, report = extract_all_metadata(index_data)
    
    # Save results
    save_index(enhanced_data)
    save_report(report)
    
    # Print summary
    print_summary(report)
    
    print("\n🎉 Metadata rebuild complete!")
    print("   Run 'python app.py' to use the enhanced retrieval system.")


if __name__ == "__main__":
    main()
