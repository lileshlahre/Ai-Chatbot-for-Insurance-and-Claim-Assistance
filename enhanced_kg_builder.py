"""
Enhanced Knowledge Graph Builder

Builds a rich Knowledge Graph from structured policy data.
Expands the relation types from the current limited set to 15+ comprehensive relations.

Current KG (limited):
- hasDeathBenefitFormula
- hasTATForDeathClaim
- hasRider

Enhanced KG (comprehensive):
- hasUIN
- hasPolicyType
- hasMinEntryAge / hasMaxEntryAge
- hasMinSumAssured / hasMaxSumAssured
- hasPolicyTerm
- hasPremiumPayingTerm
- hasSurvivalBenefit
- hasMaturityBenefit
- hasGuaranteedAddition
- hasDeathBenefitFormula (with full formula)
- hasEligibilityCondition
- hasPremiumTable
- hasRider
- hasLoanFacility
- hasKeyFeature
"""

import os
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


@dataclass
class KGTriple:
    """A single Knowledge Graph triple with metadata"""
    subject: str
    relation: str
    object: Any  # Can be string, number, or structured dict
    source: str
    confidence: float = 0.8
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "source": self.source,
            "confidence": self.confidence
        }


class EnhancedKGBuilder:
    """
    Builds enhanced Knowledge Graph from structured policy data.
    """
    
    def __init__(self):
        self.triples: List[KGTriple] = []
    
    def build_from_structured_data(self, structured_data: Dict[str, Any]) -> List[KGTriple]:
        """
        Build KG triples from structured policy data.
        
        Args:
            structured_data: Output from StructuredPolicyExtractor
            
        Returns:
            List of KGTriple objects
        """
        triples = []
        
        policy_name = structured_data.get('policy_name', 'Unknown Policy')
        source_file = structured_data.get('source_file', '')
        
        if not policy_name or policy_name == 'Unknown Policy':
            # Try to derive from source file
            policy_name = source_file.replace('.pdf', '').replace('_', ' ').title()
        
        # 1. UIN
        if structured_data.get('uin'):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasUIN",
                object=structured_data['uin'],
                source=source_file,
                confidence=1.0
            ))
        
        # 2. Policy Type
        if structured_data.get('policy_type'):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasPolicyType",
                object=structured_data['policy_type'],
                source=source_file,
                confidence=0.9
            ))
        
        # 3. Eligibility
        eligibility = structured_data.get('eligibility', {})
        if eligibility:
            if eligibility.get('min_entry_age'):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasMinEntryAge",
                    object=eligibility['min_entry_age'],
                    source=source_file,
                    confidence=0.85
                ))
            
            if eligibility.get('max_entry_age'):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasMaxEntryAge",
                    object=eligibility['max_entry_age'],
                    source=source_file,
                    confidence=0.85
                ))
            
            if eligibility.get('min_sum_assured'):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasMinSumAssured",
                    object=eligibility['min_sum_assured'],
                    source=source_file,
                    confidence=0.85
                ))
            
            if eligibility.get('max_sum_assured'):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasMaxSumAssured",
                    object=eligibility['max_sum_assured'],
                    source=source_file,
                    confidence=0.85
                ))
            
            # Policy Terms (multiple)
            for term in eligibility.get('policy_terms', []):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasPolicyTerm",
                    object=term,
                    source=source_file,
                    confidence=0.9
                ))
            
            # Premium Paying Terms (multiple)
            for ppt in eligibility.get('premium_paying_terms', []):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasPremiumPayingTerm",
                    object=ppt,
                    source=source_file,
                    confidence=0.85
                ))
        
        # 4. Death Benefit Formula
        dbf = structured_data.get('death_benefit_formula', {})
        if dbf and dbf.get('formula'):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasDeathBenefitFormula",
                object=dbf['formula'],
                source=source_file,
                confidence=dbf.get('confidence', 0.8)
            ))
            
            if dbf.get('minimum_guarantee'):
                triples.append(KGTriple(
                    subject=policy_name,
                    relation="hasDeathBenefitMinimum",
                    object=dbf['minimum_guarantee'],
                    source=source_file,
                    confidence=0.85
                ))
        
        # 5. Survival Benefits
        for sb in structured_data.get('survival_benefits', []):
            obj = {
                "year": sb.get('payment_year'),
                "percentage": sb.get('percentage'),
                "policy_term": sb.get('policy_term')
            }
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasSurvivalBenefit",
                object=obj,
                source=source_file,
                confidence=0.8
            ))
        
        # 6. Guaranteed Additions
        for ga in structured_data.get('guaranteed_additions', []):
            obj = {
                "years": ga.get('years'),
                "rate_per_1000": ga.get('rate_per_1000')
            }
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasGuaranteedAddition",
                object=obj,
                source=source_file,
                confidence=0.85
            ))
        
        # 7. Maturity Benefit
        if structured_data.get('maturity_benefit'):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasMaturityBenefit",
                object=structured_data['maturity_benefit'],
                source=source_file,
                confidence=0.8
            ))
        
        # 8. Riders
        for rider in structured_data.get('available_riders', []):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasRider",
                object=rider,
                source=source_file,
                confidence=0.9
            ))
        
        # 9. Key Features
        for feature in structured_data.get('key_features', []):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasKeyFeature",
                object=feature,
                source=source_file,
                confidence=0.75
            ))
        
        # 10. Loan Facility
        if structured_data.get('loan_facility'):
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasLoanFacility",
                object=structured_data['loan_facility'],
                source=source_file,
                confidence=0.8
            ))
        
        # 11. Premium Table entries
        for entry in structured_data.get('premium_table', []):
            obj = {
                "age": entry.get('age'),
                **{k: v for k, v in entry.items() if k != 'age'}
            }
            triples.append(KGTriple(
                subject=policy_name,
                relation="hasPremiumEntry",
                object=obj,
                source=source_file,
                confidence=0.85
            ))
        
        # 12. Add standard turnaround times (from common LIC standards)
        triples.append(KGTriple(
            subject=policy_name,
            relation="hasTATForDeathClaim",
            object=15,  # LIC standard: 15 days
            source=source_file,
            confidence=0.95
        ))
        
        triples.append(KGTriple(
            subject=policy_name,
            relation="hasTATForGrievance",
            object=14,  # IRDAI standard: 14 days
            source=source_file,
            confidence=0.95
        ))
        
        self.triples.extend(triples)
        return triples
    
    def build_from_all_policies(self, all_structured_data: Dict[str, Dict[str, Any]]) -> List[KGTriple]:
        """
        Build KG from multiple policies.
        
        Args:
            all_structured_data: Dict mapping filename to structured data
            
        Returns:
            All triples
        """
        self.triples = []
        
        for filename, data in all_structured_data.items():
            data['source_file'] = filename
            self.build_from_structured_data(data)
        
        return self.triples
    
    def get_unique_relations(self) -> List[str]:
        """Get list of unique relation types in the KG"""
        return list(set(t.relation for t in self.triples))
    
    def get_triples_by_subject(self, subject: str) -> List[KGTriple]:
        """Get all triples for a given subject"""
        return [t for t in self.triples if t.subject.lower() == subject.lower()]
    
    def get_triples_by_relation(self, relation: str) -> List[KGTriple]:
        """Get all triples for a given relation"""
        return [t for t in self.triples if t.relation == relation]
    
    def to_json(self) -> Dict[str, Any]:
        """Export KG as JSON"""
        return {
            "facts": [t.to_dict() for t in self.triples],
            "statistics": {
                "total_triples": len(self.triples),
                "unique_subjects": len(set(t.subject for t in self.triples)),
                "unique_relations": len(self.get_unique_relations()),
                "relations": self.get_unique_relations()
            }
        }
    
    def save_to_file(self, filepath: str):
        """Save KG to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_json(), f, indent=2, ensure_ascii=False)
        print(f"✅ Saved KG with {len(self.triples)} triples to {filepath}")
    
    def load_from_file(self, filepath: str):
        """Load existing KG from file"""
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.triples = []
            for fact in data.get('facts', []):
                self.triples.append(KGTriple(
                    subject=fact['subject'],
                    relation=fact['relation'],
                    object=fact['object'],
                    source=fact.get('source', ''),
                    confidence=fact.get('confidence', 0.8)
                ))
            
            print(f"📂 Loaded {len(self.triples)} triples from {filepath}")
    
    def merge_with_existing(self, existing_kg_path: str):
        """
        Merge new triples with existing KG, avoiding duplicates.
        """
        if os.path.exists(existing_kg_path):
            with open(existing_kg_path, 'r', encoding='utf-8') as f:
                existing = json.load(f)
            
            # Create set of existing (subject, relation, object) tuples for dedup
            existing_set = set()
            for fact in existing.get('facts', []):
                key = (fact['subject'], fact['relation'], str(fact['object']))
                existing_set.add(key)
            
            # Add only new triples
            new_count = 0
            for triple in self.triples:
                key = (triple.subject, triple.relation, str(triple.object))
                if key not in existing_set:
                    existing['facts'].append(triple.to_dict())
                    existing_set.add(key)
                    new_count += 1
            
            print(f"➕ Added {new_count} new triples (skipped {len(self.triples) - new_count} duplicates)")
            return existing
        else:
            return self.to_json()
    
    def print_summary(self):
        """Print summary of the KG"""
        print("\n" + "="*60)
        print("📊 KNOWLEDGE GRAPH SUMMARY")
        print("="*60)
        
        print(f"\n📈 Total Triples: {len(self.triples)}")
        print(f"📚 Unique Policies: {len(set(t.subject for t in self.triples))}")
        print(f"🔗 Unique Relations: {len(self.get_unique_relations())}")
        
        print("\n📋 Relations Found:")
        for relation in sorted(self.get_unique_relations()):
            count = len(self.get_triples_by_relation(relation))
            print(f"   • {relation}: {count} triples")
        
        # Sample policies
        subjects = list(set(t.subject for t in self.triples))[:5]
        print(f"\n🏷️ Sample Policies:")
        for subj in subjects:
            triples = self.get_triples_by_subject(subj)
            print(f"   • {subj}: {len(triples)} facts")
        
        # Average confidence
        avg_conf = sum(t.confidence for t in self.triples) / len(self.triples) if self.triples else 0
        print(f"\n✅ Average Confidence: {avg_conf:.2f}")
        
        print("="*60 + "\n")


def build_enhanced_kg(structured_data_dict: Dict[str, Dict], output_path: str = "kg/lic_kg_triples.json"):
    """
    Convenience function to build and save enhanced KG.
    
    Args:
        structured_data_dict: Dict mapping filename to structured policy data
        output_path: Path to save the KG JSON
        
    Returns:
        EnhancedKGBuilder instance
    """
    builder = EnhancedKGBuilder()
    builder.build_from_all_policies(structured_data_dict)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    builder.save_to_file(output_path)
    builder.print_summary()
    
    return builder


if __name__ == "__main__":
    # Test with sample data
    sample_data = {
        "test_policy.pdf": {
            "policy_name": "LIC's Test Plan",
            "uin": "512N123V01",
            "policy_type": "Endowment",
            "eligibility": {
                "min_entry_age": 18,
                "max_entry_age": 55,
                "min_sum_assured": 500000,
                "policy_terms": [15, 20, 25],
                "premium_paying_terms": [11, 16, 21]
            },
            "death_benefit_formula": {
                "formula": "Higher of 125% of Basic Sum Assured or 7 times Annualized Premium",
                "minimum_guarantee": "105% of total premiums paid",
                "confidence": 0.9
            },
            "survival_benefits": [
                {"policy_term": 15, "payment_year": 13, "percentage": 25}
            ],
            "guaranteed_additions": [
                {"years": "1-5", "rate_per_1000": 50}
            ],
            "available_riders": ["Premium Waiver Benefit Rider"],
            "key_features": ["Limited premium payment", "Guaranteed additions"],
            "source_file": "test_policy.pdf"
        }
    }
    
    builder = build_enhanced_kg(sample_data, "kg/test_kg.json")
    print(json.dumps(builder.to_json(), indent=2, ensure_ascii=False))
