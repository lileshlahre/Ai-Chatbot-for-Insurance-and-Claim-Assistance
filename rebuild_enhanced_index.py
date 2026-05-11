"""
Rebuild Enhanced Index

This script reprocesses all PDF documents with enhanced extraction:
1. Extract structured data (tables, benefits, formulas) from each PDF
2. Build enhanced Knowledge Graph with 15+ relation types
3. Update index.json with structured metadata
4. Generate detailed extraction report

Usage:
    python rebuild_enhanced_index.py

This will:
1. Process all PDFs in docs folder with StructuredPolicyExtractor
2. Build rich KG triples with EnhancedKGBuilder
3. Merge structured data into index.json
4. Save enhanced KG to kg/lic_kg_triples.json
5. Generate extraction_report.json for review
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any
from collections import defaultdict

from structured_extractor import StructuredPolicyExtractor, extract_all_policies
from enhanced_kg_builder import EnhancedKGBuilder


# Configuration
DOCS_DIR = "docs"
INDEX_PATH = "index.json"
KG_OUTPUT_PATH = "kg/lic_kg_triples.json"
REPORT_PATH = "enhanced_extraction_report.json"


def load_existing_index() -> List[Dict[str, Any]]:
    """Load existing index.json"""
    if not os.path.exists(INDEX_PATH):
        print(f"❌ Index file not found: {INDEX_PATH}")
        return []
    
    with open(INDEX_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_from_pdfs() -> Dict[str, Dict[str, Any]]:
    """
    Extract structured data from all PDF files.
    
    Returns:
        Dictionary mapping filename to structured data
    """
    print("📂 Extracting structured data from PDFs...")
    
    extractor = StructuredPolicyExtractor()
    results = {}
    
    pdf_files = [f for f in os.listdir(DOCS_DIR) if f.endswith('.pdf')]
    total = len(pdf_files)
    
    for i, filename in enumerate(pdf_files):
        pdf_path = os.path.join(DOCS_DIR, filename)
        print(f"  [{i+1}/{total}] {filename[:50]}...")
        
        try:
            result = extractor.extract_from_pdf(pdf_path)
            results[filename] = result.to_dict()
        except Exception as e:
            print(f"    ⚠️ Error: {e}")
            results[filename] = {"error": str(e), "source_file": filename}
    
    print(f"✅ Extracted data from {len(results)} PDFs")
    return results


def merge_with_index(index_data: List[Dict], structured_data: Dict[str, Dict]) -> List[Dict]:
    """
    Merge structured data into existing index entries.
    
    Args:
        index_data: Existing index.json entries
        structured_data: Extracted structured data by filename
        
    Returns:
        Enhanced index entries
    """
    print("🔄 Merging structured data with index...")
    
    enhanced = []
    
    for entry in index_data:
        original_file = entry.get('original_file', '')
        
        # Find matching structured data
        if original_file in structured_data:
            policy_data = structured_data[original_file]
            
            # Add structured_data field
            entry['structured_data'] = {
                'death_benefit_formula': policy_data.get('death_benefit_formula'),
                'survival_benefits': policy_data.get('survival_benefits', []),
                'guaranteed_additions': policy_data.get('guaranteed_additions', []),
                'maturity_benefit': policy_data.get('maturity_benefit'),
                'premium_table': policy_data.get('premium_table', []),
                'eligibility': policy_data.get('eligibility'),
                'key_features': policy_data.get('key_features', []),
                'loan_facility': policy_data.get('loan_facility')
            }
            
            # Enhance existing metadata
            if 'metadata' not in entry:
                entry['metadata'] = {}
            
            entry['metadata'].update({
                'policy_name': policy_data.get('policy_name', entry['metadata'].get('policy_name', '')),
                'uin': policy_data.get('uin', entry['metadata'].get('uin', '')),
                'policy_type': policy_data.get('policy_type', entry['metadata'].get('policy_type', '')),
                'available_riders': policy_data.get('available_riders', []),
            })
            
            # Add eligibility to metadata
            eligibility = policy_data.get('eligibility', {})
            if eligibility:
                entry['metadata']['min_entry_age'] = eligibility.get('min_entry_age')
                entry['metadata']['max_entry_age'] = eligibility.get('max_entry_age')
                entry['metadata']['min_sum_assured'] = eligibility.get('min_sum_assured')
                entry['metadata']['policy_terms'] = eligibility.get('policy_terms', [])
                entry['metadata']['premium_paying_terms'] = eligibility.get('premium_paying_terms', [])
            
            # Add extraction confidence
            if 'metadata_confidence' not in entry:
                entry['metadata_confidence'] = {}
            entry['metadata_confidence']['extraction'] = policy_data.get('extraction_confidence', 0.5)
        
        enhanced.append(entry)
    
    print(f"✅ Enhanced {len(enhanced)} index entries")
    return enhanced


def build_knowledge_graph(structured_data: Dict[str, Dict]) -> EnhancedKGBuilder:
    """
    Build enhanced Knowledge Graph from structured data.
    
    Args:
        structured_data: Extracted structured data by filename
        
    Returns:
        EnhancedKGBuilder instance
    """
    print("🕸️ Building enhanced Knowledge Graph...")
    
    builder = EnhancedKGBuilder()
    builder.build_from_all_policies(structured_data)
    
    return builder


def generate_report(
    structured_data: Dict[str, Dict],
    kg_builder: EnhancedKGBuilder
) -> Dict[str, Any]:
    """
    Generate detailed extraction report.
    
    Args:
        structured_data: Extracted structured data
        kg_builder: Built KG
        
    Returns:
        Report dictionary
    """
    print("📊 Generating extraction report...")
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_pdfs": len(structured_data),
            "successful_extractions": 0,
            "failed_extractions": 0,
            "total_kg_triples": len(kg_builder.triples),
            "unique_relations": len(kg_builder.get_unique_relations()),
            "unique_policies": len(set(t.subject for t in kg_builder.triples))
        },
        "extraction_details": {
            "uin_found": 0,
            "policy_name_found": 0,
            "death_benefit_formula_found": 0,
            "eligibility_found": 0,
            "survival_benefits_found": 0,
            "guaranteed_additions_found": 0,
            "riders_found": 0,
            "tables_extracted": 0
        },
        "policies_extracted": [],
        "low_confidence_items": [],
        "errors": []
    }
    
    for filename, data in structured_data.items():
        if 'error' in data:
            report["summary"]["failed_extractions"] += 1
            report["errors"].append({"file": filename, "error": data["error"]})
            continue
        
        report["summary"]["successful_extractions"] += 1
        
        # Track extraction details
        if data.get('uin'):
            report["extraction_details"]["uin_found"] += 1
        if data.get('policy_name'):
            report["extraction_details"]["policy_name_found"] += 1
        if data.get('death_benefit_formula'):
            report["extraction_details"]["death_benefit_formula_found"] += 1
        if data.get('eligibility'):
            report["extraction_details"]["eligibility_found"] += 1
        if data.get('survival_benefits'):
            report["extraction_details"]["survival_benefits_found"] += 1
        if data.get('guaranteed_additions'):
            report["extraction_details"]["guaranteed_additions_found"] += 1
        if data.get('available_riders'):
            report["extraction_details"]["riders_found"] += 1
        if data.get('extracted_tables'):
            report["extraction_details"]["tables_extracted"] += len(data.get('extracted_tables', []))
        
        # Track policy
        report["policies_extracted"].append({
            "file": filename,
            "policy_name": data.get('policy_name', 'Unknown'),
            "uin": data.get('uin', ''),
            "policy_type": data.get('policy_type', ''),
            "confidence": data.get('extraction_confidence', 0)
        })
        
        # Track low confidence
        if data.get('extraction_confidence', 1.0) < 0.6:
            report["low_confidence_items"].append({
                "file": filename,
                "confidence": data.get('extraction_confidence', 0),
                "missing_fields": _get_missing_fields(data)
            })
    
    # Add KG relations summary
    report["kg_relations"] = {}
    for relation in kg_builder.get_unique_relations():
        count = len(kg_builder.get_triples_by_relation(relation))
        report["kg_relations"][relation] = count
    
    return report


def _get_missing_fields(data: Dict) -> List[str]:
    """Get list of missing or empty fields"""
    missing = []
    important_fields = ['uin', 'policy_name', 'death_benefit_formula', 'eligibility']
    for field in important_fields:
        if not data.get(field):
            missing.append(field)
    return missing


def save_results(
    enhanced_index: List[Dict],
    kg_builder: EnhancedKGBuilder,
    report: Dict
):
    """Save all results to files"""
    
    # Save enhanced index
    with open(INDEX_PATH, 'w', encoding='utf-8') as f:
        json.dump(enhanced_index, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved enhanced index to: {INDEX_PATH}")
    
    # Save KG
    os.makedirs(os.path.dirname(KG_OUTPUT_PATH), exist_ok=True)
    kg_builder.save_to_file(KG_OUTPUT_PATH)
    
    # Save report
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"📊 Saved extraction report to: {REPORT_PATH}")


def print_summary(report: Dict):
    """Print extraction summary"""
    print("\n" + "="*60)
    print("📋 ENHANCED EXTRACTION SUMMARY")
    print("="*60)
    
    s = report["summary"]
    print(f"\n📁 PDFs Processed: {s['total_pdfs']}")
    print(f"   ✅ Successful: {s['successful_extractions']}")
    print(f"   ❌ Failed: {s['failed_extractions']}")
    
    print(f"\n🕸️ Knowledge Graph:")
    print(f"   • Total Triples: {s['total_kg_triples']}")
    print(f"   • Unique Policies: {s['unique_policies']}")
    print(f"   • Unique Relations: {s['unique_relations']}")
    
    d = report["extraction_details"]
    total = s["successful_extractions"] or 1
    print(f"\n🔍 Extraction Results:")
    print(f"   • UIN found:              {d['uin_found']}/{total} ({100*d['uin_found']/total:.1f}%)")
    print(f"   • Policy name found:      {d['policy_name_found']}/{total} ({100*d['policy_name_found']/total:.1f}%)")
    print(f"   • Death benefit found:    {d['death_benefit_formula_found']}/{total} ({100*d['death_benefit_formula_found']/total:.1f}%)")
    print(f"   • Eligibility found:      {d['eligibility_found']}/{total} ({100*d['eligibility_found']/total:.1f}%)")
    print(f"   • Survival benefits:      {d['survival_benefits_found']}/{total} ({100*d['survival_benefits_found']/total:.1f}%)")
    print(f"   • Guaranteed additions:   {d['guaranteed_additions_found']}/{total} ({100*d['guaranteed_additions_found']/total:.1f}%)")
    print(f"   • Riders found:           {d['riders_found']}/{total} ({100*d['riders_found']/total:.1f}%)")
    print(f"   • Tables extracted:       {d['tables_extracted']}")
    
    if report.get("kg_relations"):
        print(f"\n📋 KG Relations:")
        for relation, count in sorted(report["kg_relations"].items(), key=lambda x: -x[1])[:10]:
            print(f"   • {relation}: {count}")
    
    if report.get("low_confidence_items"):
        print(f"\n⚠️ Low Confidence Items: {len(report['low_confidence_items'])}")
        for item in report["low_confidence_items"][:5]:
            print(f"   • {item['file'][:40]}... (conf: {item['confidence']:.2f})")
    
    if report.get("errors"):
        print(f"\n❌ Errors: {len(report['errors'])}")
        for err in report["errors"][:3]:
            print(f"   • {err['file'][:40]}...: {err['error'][:50]}")
    
    print("\n" + "="*60)


def main():
    """Main entry point"""
    print("🚀 Starting Enhanced Index Rebuild...")
    print("-"*60)
    
    # 1. Load existing index
    index_data = load_existing_index()
    if not index_data:
        print("No existing index found. Please run initial indexing first.")
        return
    
    # 2. Extract structured data from PDFs
    structured_data = extract_from_pdfs()
    
    # 3. Build enhanced Knowledge Graph
    kg_builder = build_knowledge_graph(structured_data)
    
    # 4. Merge with existing index
    enhanced_index = merge_with_index(index_data, structured_data)
    
    # 5. Generate report
    report = generate_report(structured_data, kg_builder)
    
    # 6. Save results
    save_results(enhanced_index, kg_builder, report)
    
    # 7. Print summary
    print_summary(report)
    
    print("\n🎉 Enhanced rebuild complete!")
    print("   Run 'python app.py' to use the enhanced system.")


if __name__ == "__main__":
    main()
