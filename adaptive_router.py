"""
Adaptive Soft-Protocol Routing with Dynamic Confidence

This module implements probabilistic retrieval with metadata priors,
replacing hard filtering with soft scoring based on confidence levels.

Mathematical Foundation:
    S_final(q, d) = (1 - λ) · S_base(q, d) + λ · Σ(C_i · 𝕀_i(d)) / k

Where:
    - S_base: Vector similarity (0 to 1)
    - λ: Metadata weight hyperparameter (default: 0.3)
    - C_i: Confidence score for metadata field i (0 to 1)
    - 𝕀_i(d): Indicator (1 if doc matches, 0 otherwise)
    - k: Number of metadata fields
"""

import re
import json
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum


class PolicyType(Enum):
    """Enumeration of LIC policy types"""
    ENDOWMENT = "Endowment"
    TERM = "Term Insurance"
    MONEY_BACK = "Money Back"
    WHOLE_LIFE = "Whole Life"
    PENSION = "Pension"
    CHILD = "Children's Plan"
    RIDER = "Rider"
    UNKNOWN = "Unknown"


@dataclass
class PolicyMetadata:
    """Structured metadata for an LIC policy document"""
    policy_name: str = ""
    uin: str = ""  # Unique Identification Number (e.g., 512N345V02)
    policy_type: PolicyType = PolicyType.UNKNOWN
    
    # Age eligibility
    min_entry_age: Optional[int] = None
    max_entry_age: Optional[int] = None
    min_maturity_age: Optional[int] = None
    max_maturity_age: Optional[int] = None
    
    # Sum assured
    min_sum_assured: Optional[int] = None
    max_sum_assured: Optional[int] = None
    
    # Terms
    premium_payment_terms: List[int] = field(default_factory=list)
    policy_terms: List[int] = field(default_factory=list)
    
    # Features
    available_riders: List[str] = field(default_factory=list)
    key_features: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "uin": self.uin,
            "policy_type": self.policy_type.value,
            "min_entry_age": self.min_entry_age,
            "max_entry_age": self.max_entry_age,
            "min_maturity_age": self.min_maturity_age,
            "max_maturity_age": self.max_maturity_age,
            "min_sum_assured": self.min_sum_assured,
            "max_sum_assured": self.max_sum_assured,
            "premium_payment_terms": self.premium_payment_terms,
            "policy_terms": self.policy_terms,
            "available_riders": self.available_riders,
            "key_features": self.key_features
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PolicyMetadata':
        policy_type_str = data.get("policy_type", "Unknown")
        try:
            policy_type = PolicyType(policy_type_str)
        except ValueError:
            policy_type = PolicyType.UNKNOWN
            
        return cls(
            policy_name=data.get("policy_name", ""),
            uin=data.get("uin", ""),
            policy_type=policy_type,
            min_entry_age=data.get("min_entry_age"),
            max_entry_age=data.get("max_entry_age"),
            min_maturity_age=data.get("min_maturity_age"),
            max_maturity_age=data.get("max_maturity_age"),
            min_sum_assured=data.get("min_sum_assured"),
            max_sum_assured=data.get("max_sum_assured"),
            premium_payment_terms=data.get("premium_payment_terms", []),
            policy_terms=data.get("policy_terms", []),
            available_riders=data.get("available_riders", []),
            key_features=data.get("key_features", [])
        )


@dataclass
class MetadataConfidence:
    """Confidence scores for extracted metadata fields"""
    policy_name: float = 0.0
    uin: float = 0.0
    policy_type: float = 0.0
    min_entry_age: float = 0.0
    max_entry_age: float = 0.0
    min_sum_assured: float = 0.0
    available_riders: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "policy_name": self.policy_name,
            "uin": self.uin,
            "policy_type": self.policy_type,
            "min_entry_age": self.min_entry_age,
            "max_entry_age": self.max_entry_age,
            "min_sum_assured": self.min_sum_assured,
            "available_riders": self.available_riders
        }
    
    def get_low_confidence_fields(self, threshold: float = 0.8) -> List[str]:
        """Returns fields with confidence below threshold for human review"""
        low_conf = []
        for field_name, conf in self.to_dict().items():
            if 0 < conf < threshold:  # Only flag fields that were attempted
                low_conf.append(field_name)
        return low_conf


@dataclass
class SearchResult:
    """A document result with metadata and scoring information"""
    text: str
    metadata: Dict[str, Any]
    original_file: str
    vector_score: float
    final_score: float = 0.0
    metadata_boost: float = 0.0


class MetadataExtractor:
    """
    Extracts policy metadata from document text with confidence scoring.
    Uses pattern matching and heuristics to identify policy attributes.
    """
    
    # Regex patterns for extraction
    UIN_PATTERN = re.compile(r'UIN[:\s]*([0-9]+[A-Z]+[0-9]+V[0-9]+)', re.IGNORECASE)
    
    POLICY_NAME_PATTERNS = [
        re.compile(r"LIC['\u2019]?s?\s+([\w\s]+?)(?:\s*\(UIN|\s+Plan\b|\s+is\b)", re.IGNORECASE),
        re.compile(r"(Jeevan\s+\w+)", re.IGNORECASE),
        re.compile(r"(Bima\s+\w+)", re.IGNORECASE),
        re.compile(r"(Amritbaal|Nav\s+Jeevan\s+Shree)", re.IGNORECASE),
    ]
    
    AGE_PATTERNS = [
        # "Minimum Age at entry: 5 years"
        re.compile(r'[Mm]inimum\s+[Aa]ge\s+(?:at\s+)?[Ee]ntry[:\s]*(\d+)\s*(?:years?)?', re.IGNORECASE),
        re.compile(r'[Mm]aximum\s+[Aa]ge\s+(?:at\s+)?[Ee]ntry[:\s]*(\d+)\s*(?:years?)?', re.IGNORECASE),
        # "Age: 8 to 65 years"
        re.compile(r'[Aa]ge[:\s]+(\d+)\s*(?:to|-)\s*(\d+)\s*years?', re.IGNORECASE),
        # "8 years (Completed)" or "(Nearer Birthday)"
        re.compile(r'(\d+)\s*years?\s*\((?:Completed|Nearer\s+Birthday)\)', re.IGNORECASE),
    ]
    
    SUM_ASSURED_PATTERNS = [
        re.compile(r'[Mm]inimum\s+(?:Basic\s+)?[Ss]um\s+[Aa]ssured[:\s]*(?:Rs\.?|₹)?\s*([\d,]+)', re.IGNORECASE),
        re.compile(r'[Mm]aximum\s+(?:Basic\s+)?[Ss]um\s+[Aa]ssured[:\s]*(?:Rs\.?|₹)?\s*([\d,]+)', re.IGNORECASE),
        re.compile(r'[Ss]um\s+[Aa]ssured[:\s]*(?:Rs\.?|₹)?\s*([\d,]+)', re.IGNORECASE),
    ]
    
    POLICY_TERM_PATTERN = re.compile(r'[Pp]olicy\s+[Tt]erm[:\s]*(\d+)\s*(?:years?|,)', re.IGNORECASE)
    PPT_PATTERN = re.compile(r'[Pp]remium\s+[Pp]aying\s+[Tt]erm[:\s]*(\d+)', re.IGNORECASE)
    
    # Rider patterns
    RIDER_PATTERNS = [
        re.compile(r"LIC['\u2019]?s?\s+((?:Accidental|Accident|Premium|Term)\s+[\w\s]+Rider)", re.IGNORECASE),
        re.compile(r"(ADDB|ABR|TAR|PWB)\s+Rider", re.IGNORECASE),
    ]
    
    # Policy type keywords
    POLICY_TYPE_KEYWORDS = {
        PolicyType.ENDOWMENT: ['endowment', 'maturity benefit', 'guaranteed additions'],
        PolicyType.TERM: ['term insurance', 'term assurance', 'protection only', 'pure risk'],
        PolicyType.MONEY_BACK: ['money back', 'survival benefit', 'periodic payment'],
        PolicyType.WHOLE_LIFE: ['whole life', 'lifelong', 'till life assured survives'],
        PolicyType.PENSION: ['pension', 'annuity', 'retirement'],
        PolicyType.CHILD: ['children', 'child', 'minor life assured', 'amritbaal'],
        PolicyType.RIDER: ['rider', 'add-on', 'optional benefit']
    }
    
    def extract_from_text(self, text: str, filename: str = "") -> Tuple[PolicyMetadata, MetadataConfidence]:
        """
        Extract policy metadata from text with confidence scoring.
        
        Args:
            text: The document text to analyze
            filename: Optional filename for additional context
            
        Returns:
            Tuple of (PolicyMetadata, MetadataConfidence)
        """
        metadata = PolicyMetadata()
        confidence = MetadataConfidence()
        
        # 1. Extract UIN (highest confidence - explicit pattern)
        uin_match = self.UIN_PATTERN.search(text)
        if uin_match:
            metadata.uin = uin_match.group(1)
            confidence.uin = 1.0  # UIN is explicit, 100% confident
        
        # 2. Extract Policy Name
        for pattern in self.POLICY_NAME_PATTERNS:
            match = pattern.search(text)
            if match:
                name = match.group(1).strip()
                # Clean up the name
                name = re.sub(r'\s+', ' ', name)
                if len(name) > 3 and name.lower() not in ['the', 'this', 'plan']:
                    metadata.policy_name = name.title()
                    confidence.policy_name = 0.9  # High confidence for pattern match
                    break
        
        # Fallback: extract from filename
        if not metadata.policy_name and filename:
            name = self._extract_name_from_filename(filename)
            if name:
                metadata.policy_name = name
                confidence.policy_name = 0.7  # Lower confidence from filename
        
        # 3. Determine Policy Type
        metadata.policy_type, confidence.policy_type = self._classify_policy_type(text)
        
        # 4. Extract Age Limits
        ages = self._extract_ages(text)
        if ages.get('min_entry'):
            metadata.min_entry_age = ages['min_entry']
            confidence.min_entry_age = ages.get('min_entry_conf', 0.8)
        if ages.get('max_entry'):
            metadata.max_entry_age = ages['max_entry']
            confidence.max_entry_age = ages.get('max_entry_conf', 0.8)
        
        # 5. Extract Sum Assured
        sums = self._extract_sum_assured(text)
        if sums.get('min'):
            metadata.min_sum_assured = sums['min']
            confidence.min_sum_assured = 0.85
        if sums.get('max'):
            metadata.max_sum_assured = sums['max']
        
        # 6. Extract Terms
        metadata.policy_terms = self._extract_policy_terms(text)
        metadata.premium_payment_terms = self._extract_ppt(text)
        
        # 7. Extract Riders
        metadata.available_riders = self._extract_riders(text)
        if metadata.available_riders:
            confidence.available_riders = 0.9
        
        # 8. Consistency checks
        self._validate_and_adjust(metadata, confidence)
        
        return metadata, confidence
    
    def _extract_name_from_filename(self, filename: str) -> str:
        """Extract policy name from filename"""
        # Remove extension and common prefixes
        name = filename.replace('.pdf', '').replace('.txt', '')
        name = re.sub(r'^(CIS|Final|Policy|Document|Sales|Brochure)[_\s]+', '', name, flags=re.IGNORECASE)
        name = re.sub(r'[_\s]+(CIS|Final|Policy|Document|Sales|Brochure|Eng|website|V\d+).*$', '', name, flags=re.IGNORECASE)
        
        # Extract likely policy name
        match = re.search(r"((?:Jeevan|Bima|Nav|Amritbaal|New\s+)?[\w\s]+?)(?:_|$)", name)
        if match:
            return match.group(1).strip().title()
        return name.strip().title()
    
    def _classify_policy_type(self, text: str) -> Tuple[PolicyType, float]:
        """Classify policy type based on keyword presence"""
        text_lower = text.lower()
        scores = {}
        
        for ptype, keywords in self.POLICY_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[ptype] = score
        
        if not scores:
            return PolicyType.UNKNOWN, 0.0
        
        # Get the type with highest keyword matches
        best_type = max(scores, key=scores.get)
        max_score = scores[best_type]
        
        # Confidence based on number of matching keywords
        confidence = min(0.95, 0.6 + (max_score * 0.15))
        
        return best_type, confidence
    
    def _extract_ages(self, text: str) -> Dict[str, Any]:
        """Extract age limits from text"""
        result = {}
        
        # Try to find explicit min/max age patterns
        min_match = re.search(r'[Mm]inimum\s+[Aa]ge\s+(?:at\s+)?[Ee]ntry[:\s]*(\d+)', text)
        max_match = re.search(r'[Mm]aximum\s+[Aa]ge\s+(?:at\s+)?[Ee]ntry[:\s]*(\d+)', text)
        
        if min_match:
            result['min_entry'] = int(min_match.group(1))
            result['min_entry_conf'] = 0.95
        if max_match:
            result['max_entry'] = int(max_match.group(1))
            result['max_entry_conf'] = 0.95
        
        # Try range pattern "8 to 65 years"
        if 'min_entry' not in result or 'max_entry' not in result:
            range_match = re.search(r'[Ee]ntry.*?(\d+)\s*(?:to|-)\s*(\d+)\s*years?', text)
            if range_match:
                if 'min_entry' not in result:
                    result['min_entry'] = int(range_match.group(1))
                    result['min_entry_conf'] = 0.85
                if 'max_entry' not in result:
                    result['max_entry'] = int(range_match.group(2))
                    result['max_entry_conf'] = 0.85
        
        return result
    
    def _extract_sum_assured(self, text: str) -> Dict[str, int]:
        """Extract sum assured amounts"""
        result = {}
        
        # Minimum sum assured
        min_match = re.search(r'[Mm]inimum\s+(?:Basic\s+)?[Ss]um\s+[Aa]ssured[:\s]*(?:Rs\.?|₹)?\s*([\d,]+)', text)
        if min_match:
            amount = min_match.group(1).replace(',', '')
            result['min'] = int(amount)
        
        # Maximum (often "No Limit")
        max_section = re.search(r'[Mm]aximum\s+(?:Basic\s+)?[Ss]um\s+[Aa]ssured[:\s]*(.{0,50})', text)
        if max_section:
            if 'no limit' not in max_section.group(1).lower():
                amount_match = re.search(r'([\d,]+)', max_section.group(1))
                if amount_match:
                    result['max'] = int(amount_match.group(1).replace(',', ''))
        
        return result
    
    def _extract_policy_terms(self, text: str) -> List[int]:
        """Extract available policy terms"""
        terms = set()
        
        # "Policy Term: 15, 20, 25 years"
        term_section = re.search(r'[Pp]olicy\s+[Tt]erm[:\s]*([^\n]+)', text)
        if term_section:
            numbers = re.findall(r'(\d+)\s*(?:years?|,|\s|and)', term_section.group(1))
            terms.update(int(n) for n in numbers if 5 <= int(n) <= 40)
        
        return sorted(list(terms))
    
    def _extract_ppt(self, text: str) -> List[int]:
        """Extract premium paying terms"""
        ppts = set()
        
        # "Premium Paying Term: 5 to 16 years"
        ppt_section = re.search(r'[Pp]remium\s+[Pp]aying\s+[Tt]erm[:\s]*([^\n]+)', text)
        if ppt_section:
            numbers = re.findall(r'(\d+)', ppt_section.group(1))
            ppts.update(int(n) for n in numbers if 5 <= int(n) <= 30)
        
        return sorted(list(ppts))
    
    def _extract_riders(self, text: str) -> List[str]:
        """Extract available rider names"""
        riders = set()
        
        for pattern in self.RIDER_PATTERNS:
            for match in pattern.finditer(text):
                rider_name = match.group(1).strip()
                # Normalize rider names
                rider_name = re.sub(r'\s+', ' ', rider_name)
                riders.add(rider_name)
        
        # Also look for common abbreviations
        if 'ADDB' in text.upper():
            riders.add('Accidental Death and Disability Benefit Rider')
        if 'TAR' in text.upper() or 'Term Assurance' in text:
            riders.add('New Term Assurance Rider')
        if 'PWB' in text.upper() or 'Premium Waiver' in text:
            riders.add('Premium Waiver Benefit Rider')
        
        return list(riders)
    
    def _validate_and_adjust(self, metadata: PolicyMetadata, confidence: MetadataConfidence):
        """Validate extracted data and adjust confidence for inconsistencies"""
        # Check age consistency
        if metadata.min_entry_age and metadata.max_entry_age:
            if metadata.min_entry_age > metadata.max_entry_age:
                # Swap if reversed
                metadata.min_entry_age, metadata.max_entry_age = metadata.max_entry_age, metadata.min_entry_age
                confidence.min_entry_age *= 0.7
                confidence.max_entry_age *= 0.7
        
        # Sum assured sanity check
        if metadata.min_sum_assured and metadata.min_sum_assured < 10000:
            # Likely parsed incorrectly, reduce confidence
            confidence.min_sum_assured *= 0.5


class AdaptiveSoftRouter:
    """
    Implements Adaptive Soft-Protocol Routing for probabilistic retrieval.
    
    Instead of hard filtering by metadata, this applies a weighted scoring
    that boosts documents matching metadata constraints based on confidence.
    """
    
    def __init__(self, metadata_weight: float = 0.3):
        """
        Initialize the router.
        
        Args:
            metadata_weight: Lambda (λ) parameter controlling metadata influence.
                            0.0 = pure semantic search, 1.0 = pure metadata match.
                            Default 0.3 gives mild metadata preference.
        """
        self.metadata_weight = metadata_weight
        self.extractor = MetadataExtractor()
    
    def extract_intent_with_confidence(self, query: str) -> Dict[str, Dict[str, Any]]:
        """
        Extract user intent from query with confidence scores.
        
        This is a rule-based extraction. For LLM-based extraction,
        override this method in a subclass.
        
        Returns:
            Dict mapping field names to {"value": ..., "confidence": 0-1}
        """
        intents = {}
        query_lower = query.lower()
        
        # 1. Policy name detection
        policy_names = [
            ('bima ratna', 'Bima Ratna'),
            ('jeevan azad', 'Jeevan Azad'),
            ('jeevan utsav', 'Jeevan Utsav'),
            ('jeevan umang', 'Jeevan Umang'),
            ('jeevan labh', 'Jeevan Labh'),
            ('jeevan anand', 'Jeevan Anand'),
            ('jeevan lakshya', 'Jeevan Lakshya'),
            ('bima jyoti', 'Bima Jyoti'),
            ('bima shree', 'Bima Shree'),
            ('amritbaal', 'Amritbaal'),
            ('nav jeevan shree', 'Nav Jeevan Shree'),
            ('endowment plan', 'New Endowment Plan'),
            ('money back', 'Money Back Plan'),
            ('single premium', 'Single Premium'),
        ]
        
        for pattern, name in policy_names:
            if pattern in query_lower:
                intents['policy_name'] = {
                    'value': name,
                    'confidence': 0.95 if pattern == name.lower() else 0.85
                }
                break
        
        # 2. Policy type detection
        type_keywords = {
            'endowment': ('Endowment', 0.9),
            'term': ('Term Insurance', 0.85),
            'money back': ('Money Back', 0.9),
            'whole life': ('Whole Life', 0.9),
            'pension': ('Pension', 0.9),
            'child': ('Children\'s Plan', 0.8),
        }
        
        for keyword, (ptype, conf) in type_keywords.items():
            if keyword in query_lower:
                intents['policy_type'] = {'value': ptype, 'confidence': conf}
                break
        
        # 3. Age detection
        age_match = re.search(r'(\d+)\s*(?:year|yr)s?\s*(?:old|age)?', query_lower)
        if age_match:
            age = int(age_match.group(1))
            if 0 < age < 100:
                intents['user_age'] = {'value': age, 'confidence': 0.9}
        
        # Also check for explicit age queries
        if 'minimum age' in query_lower or 'min age' in query_lower:
            intents['query_about_min_age'] = {'value': True, 'confidence': 0.95}
        if 'maximum age' in query_lower or 'max age' in query_lower:
            intents['query_about_max_age'] = {'value': True, 'confidence': 0.95}
        
        # 4. Sum assured detection
        sum_match = re.search(r'(?:rs\.?|₹|rupees?)\s*([\d,]+(?:\s*(?:lakh|lac|crore))?)', query_lower)
        if sum_match:
            amount_str = sum_match.group(1)
            amount = self._parse_amount(amount_str)
            if amount:
                intents['sum_assured'] = {'value': amount, 'confidence': 0.85}
        
        # 5. Rider detection
        rider_keywords = ['rider', 'accident', 'disability', 'premium waiver']
        for kw in rider_keywords:
            if kw in query_lower:
                intents['wants_rider_info'] = {'value': True, 'confidence': 0.9}
                break
        
        return intents
    
    def _parse_amount(self, amount_str: str) -> Optional[int]:
        """Parse Indian currency amounts like '5 lakh', '10,00,000'"""
        amount_str = amount_str.lower().replace(',', '')
        
        # Check for lakh/crore
        if 'crore' in amount_str:
            num = re.search(r'([\d.]+)', amount_str)
            if num:
                return int(float(num.group(1)) * 10000000)
        elif 'lakh' in amount_str or 'lac' in amount_str:
            num = re.search(r'([\d.]+)', amount_str)
            if num:
                return int(float(num.group(1)) * 100000)
        else:
            try:
                return int(amount_str)
            except ValueError:
                return None
        return None
    
    def score_documents(
        self,
        results: List[SearchResult],
        router_output: Dict[str, Dict[str, Any]]
    ) -> List[SearchResult]:
        """
        Apply soft-routing scoring to search results.
        
        Formula: S_final = (1 - λ) · S_base + λ · (Σ(C_i · 𝕀_i(d)) / k)
        
        Args:
            results: List of SearchResult with vector_score populated
            router_output: Dict from extract_intent_with_confidence()
            
        Returns:
            List of SearchResult sorted by final_score descending
        """
        if not router_output:
            # No metadata constraints, just return by vector score
            for r in results:
                r.final_score = r.vector_score
            return sorted(results, key=lambda x: x.final_score, reverse=True)
        
        k = len(router_output)  # Number of metadata fields
        
        for result in results:
            boost = 0.0
            matches = 0
            
            # Check each extracted intent
            for field_name, intent_data in router_output.items():
                intent_value = intent_data['value']
                confidence = intent_data['confidence']
                
                # Get the corresponding metadata from document
                doc_metadata = result.metadata
                
                match_score = self._compute_match(field_name, intent_value, doc_metadata)
                boost += confidence * match_score
                matches += 1
            
            # Normalize boost
            normalized_boost = boost / k if k > 0 else 0
            
            # Apply formula
            result.metadata_boost = normalized_boost
            result.final_score = (
                (1 - self.metadata_weight) * result.vector_score +
                self.metadata_weight * normalized_boost
            )
        
        return sorted(results, key=lambda x: x.final_score, reverse=True)
    
    def _compute_match(
        self,
        field_name: str,
        intent_value: Any,
        doc_metadata: Dict[str, Any]
    ) -> float:
        """
        Compute match score (0 or 1) for a field.
        Uses fuzzy matching for text fields.
        """
        # Policy name matching
        if field_name == 'policy_name':
            doc_name = doc_metadata.get('policy_name', '').lower()
            intent_name = str(intent_value).lower()
            
            if intent_name in doc_name or doc_name in intent_name:
                return 1.0
            # Partial match
            if any(word in doc_name for word in intent_name.split()):
                return 0.5
            return 0.0
        
        # Policy type matching
        if field_name == 'policy_type':
            doc_type = doc_metadata.get('policy_type', '').lower()
            intent_type = str(intent_value).lower()
            return 1.0 if intent_type in doc_type or doc_type in intent_type else 0.0
        
        # Age eligibility check
        if field_name == 'user_age':
            min_age = doc_metadata.get('min_entry_age')
            max_age = doc_metadata.get('max_entry_age')
            user_age = int(intent_value)
            
            if min_age is not None and max_age is not None:
                if min_age <= user_age <= max_age:
                    return 1.0
                # Close to bounds gets partial credit
                if user_age < min_age and min_age - user_age <= 5:
                    return 0.3
                if user_age > max_age and user_age - max_age <= 5:
                    return 0.3
            return 0.0
        
        # Sum assured check
        if field_name == 'sum_assured':
            min_sa = doc_metadata.get('min_sum_assured')
            if min_sa is not None:
                return 1.0 if int(intent_value) >= min_sa else 0.3
            return 0.5  # Unknown, give neutral score
        
        # Query about specific features
        if field_name.startswith('query_about_') or field_name.startswith('wants_'):
            # Document likely contains relevant info if metadata exists
            return 0.8
        
        return 0.0


class LLMIntentRouter(AdaptiveSoftRouter):
    """
    Extended router that uses an LLM for intent extraction.
    Provides higher quality entity extraction with true confidence scoring.
    """
    
    def __init__(self, model=None, tokenizer=None, metadata_weight: float = 0.3):
        super().__init__(metadata_weight)
        self.model = model
        self.tokenizer = tokenizer
        self._use_llm = model is not None and tokenizer is not None
    
    def extract_intent_with_confidence(self, query: str) -> Dict[str, Dict[str, Any]]:
        """
        Use LLM to extract intent if available, otherwise fallback to rules.
        """
        if not self._use_llm:
            return super().extract_intent_with_confidence(query)
        
        # LLM-based extraction
        prompt = self._build_extraction_prompt(query)
        
        try:
            response = self._call_llm(prompt)
            intents = self._parse_llm_response(response)
            return intents
        except Exception as e:
            print(f"⚠️ LLM intent extraction failed: {e}, falling back to rules")
            return super().extract_intent_with_confidence(query)
    
    def _build_extraction_prompt(self, query: str) -> str:
        return f"""You are an entity extraction assistant for LIC insurance queries.

Extract the following entities from the user query and assign a confidence score (0.0 to 1.0) based on how explicit the information is.

Entities to extract:
- policy_name: Name of LIC policy (e.g., "Jeevan Azad", "Bima Ratna")
- policy_type: Type of policy (Endowment, Term, Money Back, Whole Life, Pension)
- user_age: Age of the person asking
- sum_assured: Desired sum assured amount in rupees
- wants_rider_info: Whether asking about riders (true/false)

User Query: "{query}"

Respond in JSON format:
{{"policy_name": {{"value": "...", "confidence": 0.9}}, ...}}

Only include entities you found. If unsure, use lower confidence (0.3-0.6).
"""
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM and return response text"""
        if self.tokenizer is None or self.model is None:
            return "{}"
        
        messages = [{"role": "user", "content": prompt}]
        text_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text_input, return_tensors="pt")
        
        # Move to model device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.1,
            do_sample=False
        )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the assistant response
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        return response
    
    def _parse_llm_response(self, response: str) -> Dict[str, Dict[str, Any]]:
        """Parse JSON response from LLM"""
        # Find JSON in response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return {}


# Convenience function for quick extraction
def extract_metadata_from_chunk(text: str, filename: str = "") -> Tuple[Dict, Dict]:
    """
    Extract metadata from a single chunk and return as dicts.
    
    Returns:
        Tuple of (metadata_dict, confidence_dict)
    """
    extractor = MetadataExtractor()
    metadata, confidence = extractor.extract_from_text(text, filename)
    return metadata.to_dict(), confidence.to_dict()
