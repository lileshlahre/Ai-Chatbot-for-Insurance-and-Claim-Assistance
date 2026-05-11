"""
Structured Policy Extractor

Extracts structured data from LIC policy PDFs including:
- Tables (premium tables, eligibility tables, benefit tables)
- Benefit charts (survival benefits, maturity benefits, guaranteed additions)
- Premium factors (age-based, term-based factors)
- Death benefit formulas (mathematical expressions)

Uses PyMuPDF for PDF parsing and table extraction.
"""

import os
import re
import json
import fitz  # PyMuPDF
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum


class TableType(Enum):
    """Types of tables found in LIC policy documents"""
    PREMIUM = "premium_table"
    ELIGIBILITY = "eligibility_table"
    BENEFIT = "benefit_table"
    SURRENDER = "surrender_value_table"
    GUARANTEED_ADDITION = "guaranteed_addition_table"
    UNKNOWN = "unknown"


@dataclass
class ExtractedTable:
    """Represents an extracted table with metadata"""
    table_type: TableType
    headers: List[str]
    rows: List[List[str]]
    page_number: int
    confidence: float = 0.8
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.table_type.value,
            "headers": self.headers,
            "rows": self.rows,
            "page": self.page_number,
            "confidence": self.confidence
        }


@dataclass
class DeathBenefitFormula:
    """Represents a death benefit formula"""
    formula_text: str
    components: List[str]
    minimum_guarantee: Optional[str] = None
    conditions: List[str] = field(default_factory=list)
    confidence: float = 0.8
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "formula": self.formula_text,
            "components": self.components,
            "minimum_guarantee": self.minimum_guarantee,
            "conditions": self.conditions,
            "confidence": self.confidence
        }


@dataclass
class SurvivalBenefit:
    """Represents a survival benefit structure"""
    policy_term: int
    payment_year: int
    percentage: float
    condition: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_term": self.policy_term,
            "payment_year": self.payment_year,
            "percentage": self.percentage,
            "condition": self.condition
        }


@dataclass
class GuaranteedAddition:
    """Represents guaranteed addition rates"""
    year_range: str
    rate_per_1000: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "years": self.year_range,
            "rate_per_1000": self.rate_per_1000
        }


@dataclass
class SettlementOption:
    """Minimum installment amounts for settlement options"""
    monthly: Optional[int] = None
    quarterly: Optional[int] = None
    half_yearly: Optional[int] = None
    yearly: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "monthly": self.monthly,
            "quarterly": self.quarterly,
            "half_yearly": self.half_yearly,
            "yearly": self.yearly
        }


@dataclass
class PPTMapping:
    """Premium Paying Term mapped to Policy Term"""
    policy_term: int
    premium_paying_term: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_term": self.policy_term,
            "premium_paying_term": self.premium_paying_term
        }


@dataclass
class PremiumEntry:
    """Single premium table entry"""
    age: int
    premiums: Dict[str, float]  # {term: premium}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "age": self.age,
            **self.premiums
        }


@dataclass
class PolicyEligibility:
    """
    Policy eligibility criteria - Channel-Aware!
    
    Separates Standard eligibility (for general public) from 
    POSP eligibility (Point of Sales Persons - restricted terms).
    This prevents the "Last Write Wins" problem where POSP exceptions
    overwrite standard rules.
    """
    # === STANDARD ELIGIBILITY (General Public - The Default!) ===
    min_entry_age: Optional[int] = None
    max_entry_age: Optional[int] = None  # e.g., 55 for term 15
    min_maturity_age: Optional[int] = None
    max_maturity_age: Optional[int] = None
    min_sum_assured: Optional[int] = None
    max_sum_assured: Optional[str] = "No Limit"  # Default: No upper limit for standard
    sum_assured_multiples: Optional[int] = None
    policy_terms: List[int] = field(default_factory=list)
    premium_paying_terms: List[int] = field(default_factory=list)
    
    # === POSP ELIGIBILITY (Point of Sales Persons - Exception!) ===
    posp_max_entry_age: Optional[int] = None
    posp_max_age_formula: Optional[str] = None  # e.g., "65 Years - Policy Term"
    posp_max_sum_assured: Optional[int] = None  # e.g., 2500000 (25 Lakhs)
    posp_min_sum_assured: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            # Standard
            "min_entry_age": self.min_entry_age,
            "max_entry_age": self.max_entry_age,
            "min_maturity_age": self.min_maturity_age,
            "max_maturity_age": self.max_maturity_age,
            "min_sum_assured": self.min_sum_assured,
            "max_sum_assured": self.max_sum_assured,
            "sum_assured_multiples": self.sum_assured_multiples,
            "policy_terms": self.policy_terms,
            "premium_paying_terms": self.premium_paying_terms,
            # POSP
            "posp_max_entry_age": self.posp_max_entry_age,
            "posp_max_age_formula": self.posp_max_age_formula,
            "posp_max_sum_assured": self.posp_max_sum_assured,
            "posp_min_sum_assured": self.posp_min_sum_assured
        }


@dataclass
class StructuredPolicyData:
    """Complete structured data extracted from a policy document"""
    policy_name: str = ""
    uin: str = ""
    policy_type: str = ""
    
    # Core metadata
    eligibility: Optional[PolicyEligibility] = None
    
    # Benefit structures
    death_benefit_formula: Optional[DeathBenefitFormula] = None
    survival_benefits: List[SurvivalBenefit] = field(default_factory=list)
    guaranteed_additions: List[GuaranteedAddition] = field(default_factory=list)
    maturity_benefit: Optional[str] = None
    
    # Tables
    premium_table: List[PremiumEntry] = field(default_factory=list)
    extracted_tables: List[ExtractedTable] = field(default_factory=list)
    
    # Critical structured data (fixes Table Blindness)
    settlement_options: Optional[SettlementOption] = None
    ppt_mappings: List[PPTMapping] = field(default_factory=list)
    
    # Additional info
    available_riders: List[str] = field(default_factory=list)
    key_features: List[str] = field(default_factory=list)
    loan_facility: Optional[str] = None
    surrender_info: Optional[str] = None
    
    # Source tracking
    source_file: str = ""
    extraction_confidence: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "uin": self.uin,
            "policy_type": self.policy_type,
            "eligibility": self.eligibility.to_dict() if self.eligibility else None,
            "death_benefit_formula": self.death_benefit_formula.to_dict() if self.death_benefit_formula else None,
            "survival_benefits": [sb.to_dict() for sb in self.survival_benefits],
            "guaranteed_additions": [ga.to_dict() for ga in self.guaranteed_additions],
            "maturity_benefit": self.maturity_benefit,
            "premium_table": [pe.to_dict() for pe in self.premium_table],
            "extracted_tables": [t.to_dict() for t in self.extracted_tables],
            "settlement_options": self.settlement_options.to_dict() if self.settlement_options else None,
            "ppt_mappings": [ppt.to_dict() for ppt in self.ppt_mappings],
            "available_riders": self.available_riders,
            "key_features": self.key_features,
            "loan_facility": self.loan_facility,
            "surrender_info": self.surrender_info,
            "source_file": self.source_file,
            "extraction_confidence": self.extraction_confidence
        }


class StructuredPolicyExtractor:
    """
    Main extractor class for extracting structured data from LIC policy PDFs.
    """
    
    def __init__(self):
        # Patterns for extracting various data
        self.uin_pattern = re.compile(r'UIN[:\s]*(\d{3}[A-Z]\d{3}V\d{2})', re.IGNORECASE)
        
        self.death_benefit_patterns = [
            re.compile(r'(higher\s+of\s+[\d\.]+%.*?(?:sum\s+assured|premium).*?)(?:\.|$)', re.IGNORECASE | re.DOTALL),
            re.compile(r'sum\s+assured\s+on\s+death.*?(?:defined\s+as|is|shall\s+be)\s+(.*?)(?:\.|where)', re.IGNORECASE | re.DOTALL),
            re.compile(r'death\s+benefit.*?(?:payable|shall\s+be)\s+(.*?)(?:\.|$)', re.IGNORECASE | re.DOTALL),
        ]
        
        self.survival_benefit_pattern = re.compile(
            r'(\d+)%\s+of\s+(?:the\s+)?(?:basic\s+)?sum\s+assured.*?(?:at\s+the\s+end\s+of|after)\s+(?:each\s+of\s+)?(\d+)(?:th|st|nd|rd)?\s*(?:and\s+(\d+)(?:th|st|nd|rd)?)?\s*policy\s*year',
            re.IGNORECASE
        )
        
        self.guaranteed_addition_pattern = re.compile(
            r'(?:from\s+)?(\d+)(?:st|nd|rd|th)?\s+to\s+(\d+)(?:st|nd|rd|th)?\s*(?:year)?.*?[₹`]?\s*(\d+)',
            re.IGNORECASE
        )
        
        self.age_patterns = [
            re.compile(r'minimum\s+age\s+(?:at\s+entry)?[:\s]*(\d+)\s*years?', re.IGNORECASE),
            re.compile(r'maximum\s+age\s+(?:at\s+entry)?[:\s]*(\d+)\s*years?', re.IGNORECASE),
            re.compile(r'age\s+(?:at\s+entry)?[:\s]*(\d+)\s*(?:to|-)\s*(\d+)\s*years?', re.IGNORECASE),
        ]
        
        self.sum_assured_pattern = re.compile(
            r'minimum\s+(?:basic\s+)?sum\s+assured[:\s]*[₹`]?\s*([\d,]+)',
            re.IGNORECASE
        )
        
        self.policy_term_pattern = re.compile(
            r'policy\s+term[:\s]*([\d,\s]+(?:and\s+)?\d+)\s*years?',
            re.IGNORECASE
        )
        
        self.rider_patterns = [
            re.compile(r"LIC['']s\s+([A-Za-z\s]+(?:Rider|Benefit\s+Rider))", re.IGNORECASE),
            re.compile(r'\(UIN[:\s]*\d{3}[A-Z]\d{3}V\d{2}\).*?([A-Za-z\s]+Rider)', re.IGNORECASE),
        ]
    
    def extract_from_pdf(self, pdf_path: str) -> StructuredPolicyData:
        """
        Extract structured data from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            StructuredPolicyData with all extracted information
        """
        result = StructuredPolicyData()
        result.source_file = os.path.basename(pdf_path)
        
        try:
            doc = fitz.open(pdf_path)
            
            # Extract full text
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
            
            # Extract tables from each page
            all_tables = []
            for page_num, page in enumerate(doc):
                tables = self._extract_tables_from_page(page, page_num)
                all_tables.extend(tables)
            
            doc.close()
            
            # Process extracted content
            result.policy_name = self._extract_policy_name(full_text, result.source_file)
            result.uin = self._extract_uin(full_text)
            result.policy_type = self._classify_policy_type(full_text)
            result.eligibility = self._extract_eligibility(full_text)
            result.death_benefit_formula = self._extract_death_benefit_formula(full_text)
            result.survival_benefits = self._extract_survival_benefits(full_text)
            result.guaranteed_additions = self._extract_guaranteed_additions(full_text)
            result.maturity_benefit = self._extract_maturity_benefit(full_text)
            result.available_riders = self._extract_riders(full_text)
            result.key_features = self._extract_key_features(full_text)
            result.loan_facility = self._extract_loan_info(full_text)
            result.extracted_tables = all_tables
            result.premium_table = self._extract_premium_entries(all_tables, full_text)
            
            # NEW: Extract critical table data (fixes Table Blindness)
            result.settlement_options = self._extract_settlement_options(all_tables, full_text)
            result.ppt_mappings = self._extract_ppt_mappings(all_tables, full_text)
            
            # Calculate overall confidence
            result.extraction_confidence = self._calculate_confidence(result)
            
        except Exception as e:
            print(f"Error extracting from {pdf_path}: {e}")
            result.extraction_confidence = 0.0
        
        return result
    
    def _extract_tables_from_page(self, page: fitz.Page, page_num: int) -> List[ExtractedTable]:
        """Extract tables from a PDF page using PyMuPDF's table extraction"""
        tables = []
        
        try:
            # Use PyMuPDF's table finder
            table_finder = page.find_tables()
            
            for table in table_finder:
                extracted = table.extract()
                if extracted and len(extracted) > 1:
                    # First row is typically headers
                    headers = [str(cell) if cell else "" for cell in extracted[0]]
                    rows = [[str(cell) if cell else "" for cell in row] for row in extracted[1:]]
                    
                    # Classify table type
                    table_type = self._classify_table(headers, rows)
                    
                    tables.append(ExtractedTable(
                        table_type=table_type,
                        headers=headers,
                        rows=rows,
                        page_number=page_num + 1,
                        confidence=0.85
                    ))
        except Exception as e:
            # Fallback: table extraction not available in older PyMuPDF
            pass
        
        return tables
    
    def _classify_table(self, headers: List[str], rows: List[List[str]]) -> TableType:
        """Classify a table based on its headers and content"""
        header_text = " ".join(headers).lower()
        
        if any(term in header_text for term in ["premium", "annual premium", "age"]):
            return TableType.PREMIUM
        elif any(term in header_text for term in ["eligibility", "minimum", "maximum"]):
            return TableType.ELIGIBILITY
        elif any(term in header_text for term in ["benefit", "survival", "maturity"]):
            return TableType.BENEFIT
        elif any(term in header_text for term in ["surrender", "gsv", "ssv"]):
            return TableType.SURRENDER
        elif any(term in header_text for term in ["guaranteed", "addition"]):
            return TableType.GUARANTEED_ADDITION
        
        return TableType.UNKNOWN
    
    def _extract_policy_name(self, text: str, filename: str) -> str:
        """Extract policy name from text or filename"""
        # Try to find in text first
        patterns = [
            re.compile(r"LIC['']s\s+([A-Za-z\s]+(?:Plan|Ratna|Jyoti|Anand|Labh|Lakshya|Azad|Umang|Utsav|Shree|Endowment))", re.IGNORECASE),
            re.compile(r'([A-Za-z]+\s*(?:Bima|Jeevan)\s+[A-Za-z]+)', re.IGNORECASE),
        ]
        
        for pattern in patterns:
            match = pattern.search(text[:2000])  # Search in first part
            if match:
                return match.group(1).strip().title()
        
        # Fallback to filename
        name = filename.replace('.pdf', '').replace('_', ' ')
        name = re.sub(r'(brochure|sales|broucher|lic|final|cis|policy|document)', '', name, flags=re.IGNORECASE)
        return name.strip().title()
    
    def _extract_uin(self, text: str) -> str:
        """Extract UIN (Unique Identification Number)"""
        match = self.uin_pattern.search(text)
        return match.group(1) if match else ""
    
    def _classify_policy_type(self, text: str) -> str:
        """Classify the policy type based on content"""
        text_lower = text.lower()
        
        if "money back" in text_lower:
            return "Money Back"
        elif "endowment" in text_lower:
            return "Endowment"
        elif "term" in text_lower and "insurance" in text_lower:
            return "Term Insurance"
        elif "pension" in text_lower or "annuity" in text_lower:
            return "Pension"
        elif "whole life" in text_lower:
            return "Whole Life"
        elif "child" in text_lower:
            return "Children's Plan"
        elif "rider" in text_lower and "plan" not in text_lower:
            return "Rider"
        elif "savings" in text_lower:
            return "Savings Plan"
        
        return "Life Insurance"
    
    def _extract_eligibility(self, text: str) -> PolicyEligibility:
        """
        Extract eligibility criteria with Channel-Awareness.
        
        Separates Standard (general public) from POSP (Point of Sales Persons)
        to prevent the "Last Write Wins" problem where POSP exceptions 
        overwrite standard rules.
        """
        eligibility = PolicyEligibility()
        text_lower = text.lower()
        
        # Split text into sections to identify POSP vs Standard content
        # POSP section usually appears later in the document (Page 13+)
        posp_markers = ['point of sales', 'posp', 'point of sale person', 
                        'insurance marketing firm', 'corporate agent']
        
        is_posp_section = False
        sections = text.split('\n\n')
        
        for section in sections:
            section_lower = section.lower()
            
            # Check if this is a POSP section
            is_posp = any(marker in section_lower for marker in posp_markers)
            
            if is_posp:
                # === POSP-SPECIFIC EXTRACTION ===
                # Look for POSP-specific sum assured limits (usually 25 Lakhs)
                posp_sa_patterns = [
                    re.compile(r'maximum\s+(?:basic\s+)?sum\s+assured.*?(\d+)\s*lakhs?', re.IGNORECASE | re.DOTALL),
                    re.compile(r'sum\s+assured.*?(?:shall\s+)?(?:not\s+)?exceed.*?(\d+)\s*lakhs?', re.IGNORECASE | re.DOTALL),
                    re.compile(r'(\d+)\s*lakhs?.*?maximum\s+sum\s+assured', re.IGNORECASE | re.DOTALL),
                ]
                for pattern in posp_sa_patterns:
                    match = pattern.search(section)
                    if match:
                        lakhs_value = int(match.group(1))
                        eligibility.posp_max_sum_assured = lakhs_value * 100000
                        break
                
                # POSP age formula (e.g., "65 years - Policy Term")
                posp_age_patterns = [
                    re.compile(r'(65\s*(?:years?)?\s*(?:minus|-)?\s*policy\s+term)', re.IGNORECASE),
                    re.compile(r'maximum.*?age.*?(65.*?policy\s+term)', re.IGNORECASE),
                ]
                for pattern in posp_age_patterns:
                    match = pattern.search(section)
                    if match:
                        eligibility.posp_max_age_formula = "65 Years - Policy Term"
                        break
                
                # POSP max entry age if explicitly stated
                posp_max_age = re.search(r'maximum\s+age.*?(\d+)\s*years?', section_lower)
                if posp_max_age:
                    eligibility.posp_max_entry_age = int(posp_max_age.group(1))
            
            else:
                # === STANDARD ELIGIBILITY EXTRACTION ===
                # Age extraction (only from non-POSP sections)
                for pattern in self.age_patterns:
                    matches = pattern.findall(section)
                    for match in matches:
                        if isinstance(match, tuple):
                            if len(match) >= 2:
                                if eligibility.min_entry_age is None:
                                    eligibility.min_entry_age = int(match[0])
                                if eligibility.max_entry_age is None:
                                    eligibility.max_entry_age = int(match[1])
                        else:
                            age = int(match)
                            if "minimum" in pattern.pattern.lower():
                                if eligibility.min_entry_age is None:
                                    eligibility.min_entry_age = age
                            else:
                                if eligibility.max_entry_age is None:
                                    eligibility.max_entry_age = age
                
                # Check for "No Limit" on sum assured (standard case)
                if 'no limit' in section_lower and 'sum assured' in section_lower:
                    eligibility.max_sum_assured = "No Limit"
                elif 'no upper limit' in section_lower:
                    eligibility.max_sum_assured = "No Limit"
        
        # === GLOBAL EXTRACTION (applies to full text) ===
        # Minimum sum assured
        match = self.sum_assured_pattern.search(text)
        if match:
            eligibility.min_sum_assured = int(match.group(1).replace(',', ''))
        
        # Policy terms
        match = self.policy_term_pattern.search(text)
        if match:
            terms_text = match.group(1)
            terms = re.findall(r'\d+', terms_text)
            eligibility.policy_terms = [int(t) for t in terms]
        
        # Premium paying terms
        ppt_pattern = re.compile(r'(\d+)\s*years?\s+for\s+policy\s+term\s+(\d+)', re.IGNORECASE)
        ppt_matches = ppt_pattern.findall(text)
        if ppt_matches:
            eligibility.premium_paying_terms = list(set(int(m[0]) for m in ppt_matches))
        
        # Fallback: if max_sum_assured is still None, try to detect explicit limits
        # only for standard section
        if eligibility.max_sum_assured == "No Limit":
            # Try to find if there's an explicit upper limit stated (not in POSP context)
            non_posp_sections = [s for s in sections if not any(m in s.lower() for m in posp_markers)]
            non_posp_text = '\n'.join(non_posp_sections)
            max_sa_match = re.search(r'maximum\s+(?:basic\s+)?sum\s+assured[:\s]*[₹`]?\s*([\d,]+)', non_posp_text, re.IGNORECASE)
            if max_sa_match:
                # Only override if it's a numeric value (not "No Limit")
                val = max_sa_match.group(1).replace(',', '')
                if val.isdigit():
                    eligibility.max_sum_assured = int(val)
        
        return eligibility
    
    def _extract_death_benefit_formula(self, text: str) -> Optional[DeathBenefitFormula]:
        """Extract death benefit formula"""
        for pattern in self.death_benefit_patterns:
            match = pattern.search(text)
            if match:
                formula_text = match.group(1).strip()
                
                # Clean up formula text
                formula_text = re.sub(r'\s+', ' ', formula_text)
                
                # Extract components
                components = []
                if "125%" in formula_text or "basic sum assured" in formula_text.lower():
                    components.append("125% of Basic Sum Assured")
                if "7" in formula_text and "annualized" in formula_text.lower():
                    components.append("7 times Annualized Premium")
                if "10" in formula_text and "annualized" in formula_text.lower():
                    components.append("10 times Annualized Premium")
                
                # Extract minimum guarantee
                min_guarantee = None
                min_pattern = re.compile(r'(not\s+(?:be\s+)?less\s+than\s+\d+%.*?premiums?\s+paid)', re.IGNORECASE)
                min_match = min_pattern.search(text)
                if min_match:
                    min_guarantee = min_match.group(1).strip()
                
                return DeathBenefitFormula(
                    formula_text=formula_text[:500],  # Limit length
                    components=components if components else [formula_text[:100]],
                    minimum_guarantee=min_guarantee,
                    confidence=0.85 if components else 0.6
                )
        
        return None
    
    def _extract_survival_benefits(self, text: str) -> List[SurvivalBenefit]:
        """Extract survival benefit structure"""
        benefits = []
        
        # Pattern for survival benefits
        matches = self.survival_benefit_pattern.findall(text)
        for match in matches:
            percentage = float(match[0])
            year1 = int(match[1])
            year2 = int(match[2]) if match[2] else None
            
            benefits.append(SurvivalBenefit(
                policy_term=0,  # Will be filled from context
                payment_year=year1,
                percentage=percentage
            ))
            
            if year2:
                benefits.append(SurvivalBenefit(
                    policy_term=0,
                    payment_year=year2,
                    percentage=percentage
                ))
        
        return benefits
    
    def _extract_guaranteed_additions(self, text: str) -> List[GuaranteedAddition]:
        """Extract guaranteed addition rates"""
        additions = []
        
        # Look for guaranteed additions section
        ga_section = re.search(r'guaranteed\s+addition.*?(?:policy\s+year|surrender)', text, re.IGNORECASE | re.DOTALL)
        if ga_section:
            section_text = ga_section.group(0)
            
            matches = self.guaranteed_addition_pattern.findall(section_text)
            for match in matches:
                year_start = int(match[0])
                year_end = int(match[1])
                rate = float(match[2])
                
                additions.append(GuaranteedAddition(
                    year_range=f"{year_start}-{year_end}",
                    rate_per_1000=rate
                ))
        
        return additions
    
    def _extract_maturity_benefit(self, text: str) -> Optional[str]:
        """Extract maturity benefit description"""
        pattern = re.compile(r'maturity\s+benefit[:\s]*(.*?)(?:\.|death|where)', re.IGNORECASE | re.DOTALL)
        match = pattern.search(text)
        if match:
            return re.sub(r'\s+', ' ', match.group(1).strip())[:300]
        return None
    
    def _extract_riders(self, text: str) -> List[str]:
        """Extract available rider names"""
        riders = set()
        
        for pattern in self.rider_patterns:
            matches = pattern.findall(text)
            for match in matches:
                rider_name = match.strip().title()
                if len(rider_name) > 5 and "Rider" in rider_name:
                    riders.add(rider_name)
        
        # Common LIC riders
        common_riders = [
            "Accidental Death and Disability Benefit Rider",
            "Accident Benefit Rider",
            "New Term Assurance Rider",
            "Premium Waiver Benefit Rider"
        ]
        
        for rider in common_riders:
            if rider.lower() in text.lower():
                riders.add(rider)
        
        return list(riders)
    
    def _extract_key_features(self, text: str) -> List[str]:
        """Extract key features list"""
        features = []
        
        # Look for key features section
        feature_section = re.search(r'key\s+features?(.*?)(?:eligibility|benefit|$)', text, re.IGNORECASE | re.DOTALL)
        if feature_section:
            section_text = feature_section.group(1)
            
            # Extract bullet points or numbered items
            items = re.findall(r'[•\-\*]\s*([^\n•\-\*]+)', section_text)
            features = [item.strip() for item in items if len(item.strip()) > 10][:10]
        
        return features
    
    def _extract_loan_info(self, text: str) -> Optional[str]:
        """Extract loan facility information"""
        pattern = re.compile(r'(?:policy\s+)?loan.*?(?:available|facility).*?(?:\.|$)', re.IGNORECASE | re.DOTALL)
        match = pattern.search(text)
        if match:
            return re.sub(r'\s+', ' ', match.group(0).strip())[:200]
        return None
    
    def _extract_premium_entries(self, tables: List[ExtractedTable], text: str) -> List[PremiumEntry]:
        """Extract premium table entries from extracted tables"""
        entries = []
        
        for table in tables:
            if table.table_type == TableType.PREMIUM:
                for row in table.rows:
                    try:
                        # First column is typically age
                        age = int(re.search(r'\d+', row[0]).group())
                        premiums = {}
                        
                        for i, header in enumerate(table.headers[1:], 1):
                            if i < len(row):
                                # Extract numeric value
                                num_match = re.search(r'[\d,]+', row[i].replace(',', ''))
                                if num_match:
                                    premiums[header] = float(num_match.group().replace(',', ''))
                        
                        if premiums:
                            entries.append(PremiumEntry(age=age, premiums=premiums))
                    except (ValueError, AttributeError, IndexError):
                        continue
        
        return entries
    
    def _extract_settlement_options(self, tables: List[ExtractedTable], text: str) -> Optional[SettlementOption]:
        """
        Extract minimum installment amounts for settlement options.
        Looks for tables with Mode of Payment / Minimum Installment Amount.
        """
        settlement = SettlementOption()
        
        # Try to find from extracted tables first
        for table in tables:
            headers_lower = [h.lower() for h in table.headers]
            
            # Check if this looks like a settlement options table
            if any('mode' in h and 'payment' in h for h in headers_lower) or \
               any('installment' in h for h in headers_lower):
                
                for row in table.rows:
                    if not row or len(row) < 2:
                        continue
                    
                    mode = row[0].lower()
                    amount_str = row[1] if len(row) > 1 else ""
                    
                    # Extract numeric value
                    amount_match = re.search(r'[₹`]?\s*([\\d,]+)', amount_str.replace(',', ''))
                    if amount_match:
                        amount = int(amount_match.group(1).replace(',', ''))
                        
                        if 'monthly' in mode:
                            settlement.monthly = amount
                        elif 'quarterly' in mode:
                            settlement.quarterly = amount
                        elif 'half' in mode and 'year' in mode:
                            settlement.half_yearly = amount
                        elif 'yearly' in mode or 'annual' in mode:
                            settlement.yearly = amount
        
        # Fallback: Try regex patterns in text
        if not settlement.monthly:
            patterns = [
                (r'monthly[:\\s]+[₹`]?\\s*([\\d,]+)', 'monthly'),
                (r'quarterly[:\\s]+[₹`]?\\s*([\\d,]+)', 'quarterly'),
                (r'half[\\s-]*yearly[:\\s]+[₹`]?\\s*([\\d,]+)', 'half_yearly'),
                (r'(?:yearly|annual)[:\\s]+[₹`]?\\s*([\\d,]+)', 'yearly'),
            ]
            
            for pattern, field in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    setattr(settlement, field, int(match.group(1).replace(',', '')))
        
        # Return None if we didn't find any data
        if not any([settlement.monthly, settlement.quarterly, settlement.half_yearly, settlement.yearly]):
            return None
        
        return settlement
    
    def _extract_ppt_mappings(self, tables: List[ExtractedTable], text: str) -> List[PPTMapping]:
        """
        Extract Premium Paying Term (PPT) mappings to Policy Terms.
        Example: 15 year policy → 11 year PPT
        """
        mappings = []
        
        # Try to find from extracted tables
        for table in tables:
            headers_lower = [h.lower() for h in table.headers]
            
            # Check if this looks like a PPT mapping table
            has_policy_term = any('policy' in h and 'term' in h for h in headers_lower)
            has_ppt = any('premium' in h and 'pay' in h for h in headers_lower) or \
                     any('ppt' in h for h in headers_lower)
            
            if has_policy_term and has_ppt:
                for row in table.rows:
                    if not row or len(row) < 2:
                        continue
                    
                    try:
                        # Extract policy term
                        pt_match = re.search(r'(\\d+)', str(row[0]))
                        ppt_match = re.search(r'(\\d+)', str(row[1]))
                        
                        if pt_match and ppt_match:
                            mappings.append(PPTMapping(
                                policy_term=int(pt_match.group(1)),
                                premium_paying_term=int(ppt_match.group(1))
                            ))
                    except (ValueError, IndexError):
                        continue
        
        # Fallback: Try regex patterns (common formats)
        if not mappings:
            # Pattern: "11 years for Policy Term 15 years"
            pattern = re.compile(r'(\\d+)\\s*years?\\s+for\\s+policy\\s+term\\s+(\\d+)\\s*years?', re.IGNORECASE)
            matches = pattern.findall(text)
            
            for ppt, pt in matches:
                mappings.append(PPTMapping(
                    policy_term=int(pt),
                    premium_paying_term=int(ppt)
                ))
        
        # Deduplicate
        seen = set()
        unique_mappings = []
        for m in mappings:
            key = (m.policy_term, m.premium_paying_term)
            if key not in seen:
                seen.add(key)
                unique_mappings.append(m)
        
        return unique_mappings
    
    def _calculate_confidence(self, result: StructuredPolicyData) -> float:
        """Calculate overall extraction confidence"""
        scores = []
        
        if result.uin:
            scores.append(1.0)
        else:
            scores.append(0.3)
        
        if result.policy_name and len(result.policy_name) > 3:
            scores.append(0.9)
        else:
            scores.append(0.4)
        
        if result.death_benefit_formula:
            scores.append(result.death_benefit_formula.confidence)
        else:
            scores.append(0.3)
        
        if result.eligibility and (result.eligibility.min_entry_age or result.eligibility.policy_terms):
            scores.append(0.85)
        else:
            scores.append(0.4)
        
        if result.survival_benefits:
            scores.append(0.8)
        elif result.guaranteed_additions:
            scores.append(0.7)
        else:
            scores.append(0.5)
        
        return sum(scores) / len(scores) if scores else 0.0


def extract_structured_policy(pdf_path: str) -> Dict[str, Any]:
    """
    Convenience function to extract structured data from a PDF.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Dictionary with structured policy data
    """
    extractor = StructuredPolicyExtractor()
    result = extractor.extract_from_pdf(pdf_path)
    return result.to_dict()


def extract_all_policies(docs_dir: str = "docs") -> Dict[str, Dict[str, Any]]:
    """
    Extract structured data from all PDFs in a directory.
    
    Args:
        docs_dir: Directory containing PDF files
        
    Returns:
        Dictionary mapping filename to structured data
    """
    extractor = StructuredPolicyExtractor()
    results = {}
    
    for filename in os.listdir(docs_dir):
        if filename.endswith('.pdf'):
            pdf_path = os.path.join(docs_dir, filename)
            print(f"  Processing: {filename[:50]}...")
            result = extractor.extract_from_pdf(pdf_path)
            results[filename] = result.to_dict()
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        result = extract_structured_policy(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("Usage: python structured_extractor.py <pdf_path>")
        print("\nTesting with docs folder...")
        results = extract_all_policies()
        print(f"\nProcessed {len(results)} PDFs")
        
        # Show summary
        for fname, data in list(results.items())[:3]:
            print(f"\n{fname}:")
            print(f"  Policy: {data.get('policy_name')}")
            print(f"  UIN: {data.get('uin')}")
            print(f"  Type: {data.get('policy_type')}")
            print(f"  Confidence: {data.get('extraction_confidence', 0):.2f}")
