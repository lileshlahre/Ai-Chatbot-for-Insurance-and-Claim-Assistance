"""
Chat-Based Claim Handler for LIC RAG System

Handles the complete claim filing process through conversational chat:
1. Collects claim details step-by-step
2. Handles document uploads (PDF, images)
3. Validates user authentication
4. Submits claims to database
5. Provides claim tracking
"""

import os
import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from werkzeug.utils import secure_filename


class ClaimStep(Enum):
    """Steps in the claim filing process"""
    INIT = "init"
    INCIDENT_DATE = "incident_date"
    INCIDENT_TIME = "incident_time"
    INCIDENT_TYPE = "incident_type"
    POLICY_SELECT = "policy_select"
    DESCRIPTION = "description"
    DOCUMENTS = "documents"
    CONFIRMATION = "confirmation"
    COMPLETE = "complete"


@dataclass
class ClaimData:
    """Data collected during claim filing"""
    user_id: int
    policy_id: Optional[int] = None
    policy_name: Optional[str] = None
    incident_date: Optional[str] = None
    incident_time: Optional[str] = None
    incident_type: Optional[str] = None
    description: Optional[str] = None
    documents: List[str] = field(default_factory=list)
    current_step: ClaimStep = ClaimStep.INIT


@dataclass
class ClaimResponse:
    """Response from claim handler"""
    message: str
    current_step: ClaimStep
    is_complete: bool
    requires_document_upload: bool = False
    claim_reference: Optional[str] = None
    metadata: Optional[Dict] = None


class ChatClaimHandler:
    """
    Handles claim filing through conversational chat.
    
    Guides user through each step, validates inputs,
    handles document uploads, and submits claims.
    """
    
    # Incident types we support
    INCIDENT_TYPES = [
        ("1", "Death Claim", "death"),
        ("2", "Maturity Claim", "maturity"),
        ("3", "Accident/Disability Claim", "accident"),
        ("4", "Health/Hospitalization Claim", "health"),
        ("5", "Surrender/Withdrawal", "surrender"),
    ]
    
    # Document requirements per incident type
    DOCUMENT_REQUIREMENTS = {
        "death": ["Death Certificate", "Policy Document", "Nominee ID Proof", "Claimant's Bank Details"],
        "maturity": ["Policy Document", "ID Proof", "Bank Details"],
        "accident": ["Accident Report/FIR", "Medical Reports", "Hospital Bills", "Policy Document"],
        "health": ["Hospital Discharge Summary", "Medical Bills", "Prescription", "Policy Document"],
        "surrender": ["Policy Document", "ID Proof", "Surrender Request Form"],
    }
    
    # Prompts for each step
    STEP_PROMPTS = {
        ClaimStep.INIT: """I'll help you file a claim. Let me guide you through the process.

📋 **Claim Filing Requirements:**
• Your policy details
• Incident information
• Supporting documents (PDF/images)

Let's start! **When did the incident occur?**
Please provide the date in DD/MM/YYYY format (e.g., 25/12/2024)""",

        ClaimStep.INCIDENT_DATE: "What was the **approximate time** of the incident? (e.g., 10:30 AM, Evening, Morning)",
        
        ClaimStep.INCIDENT_TIME: """What **type of claim** would you like to file?

1️⃣ Death Claim
2️⃣ Maturity Claim  
3️⃣ Accident/Disability Claim
4️⃣ Health/Hospitalization Claim
5️⃣ Surrender/Withdrawal

Please enter the number (1-5):""",

        ClaimStep.INCIDENT_TYPE: "Which **policy** is this claim for?\n\n{policy_list}\n\nPlease enter the policy number:",
        
        ClaimStep.POLICY_SELECT: "Please provide a **brief description** of the incident or reason for claim:",
        
        ClaimStep.DESCRIPTION: """📎 **Document Upload Required**

For your {incident_type} claim, please upload the following documents:
{document_list}

You can upload PDF files or images (JPG, PNG).
Type 'skip' if you want to submit documents later, or upload your files now.""",

        ClaimStep.DOCUMENTS: """✅ **Please Review Your Claim Details:**

📅 Incident Date: {incident_date}
🕐 Incident Time: {incident_time}
📝 Claim Type: {incident_type}
📋 Policy: {policy_name}
📄 Description: {description}
📎 Documents: {document_count} uploaded

Type **'confirm'** to submit or **'edit'** to make changes:""",

        ClaimStep.CONFIRMATION: """🎉 **Claim Submitted Successfully!**

📋 **Claim Reference Number:** {claim_ref}

Your claim has been registered. Here's what happens next:
1. Our team will review your documents within 2-3 business days
2. You may receive a call for additional information
3. Track your claim status anytime by asking me

Thank you for using LIC services. Is there anything else I can help you with?""",
    }
    
    def __init__(self, database, upload_folder: str = "claim_uploads"):
        """
        Initialize claim handler.
        
        Args:
            database: Database module with claim functions
            upload_folder: Folder for claim document uploads
        """
        self.database = database
        self.upload_folder = upload_folder
        self.active_claims: Dict[str, ClaimData] = {}  # session_id -> ClaimData
        
        # Ensure upload folders exist
        os.makedirs(upload_folder, exist_ok=True)
        for subfolder in ['fir', 'photos', 'documents', 'medical']:
            os.makedirs(os.path.join(upload_folder, subfolder), exist_ok=True)
    
    def start_claim(self, session_id: str, user_id: int) -> ClaimResponse:
        """
        Start a new claim filing process.
        
        Args:
            session_id: Current session ID
            user_id: Authenticated user ID
            
        Returns:
            ClaimResponse with initial prompt
        """
        self._log(f"Starting claim for user {user_id}")
        
        # Initialize claim data
        self.active_claims[session_id] = ClaimData(
            user_id=user_id,
            current_step=ClaimStep.INIT
        )
        
        return ClaimResponse(
            message=self.STEP_PROMPTS[ClaimStep.INIT],
            current_step=ClaimStep.INCIDENT_DATE,  # Next step
            is_complete=False
        )
    
    def process_message(
        self, 
        session_id: str, 
        message: str, 
        user_id: int,
        user_policies: List[Dict] = None,
        files: List = None
    ) -> ClaimResponse:
        """
        Process a message in the claim filing flow.
        
        Args:
            session_id: Current session ID
            message: User's message
            user_id: Authenticated user ID
            user_policies: User's policies from database
            files: Uploaded files (if any)
            
        Returns:
            ClaimResponse with next step or completion
        """
        # Check if claim is active for this session
        if session_id not in self.active_claims:
            return self.start_claim(session_id, user_id)
        
        claim = self.active_claims[session_id]
        message_lower = message.lower().strip()
        
        # Handle cancel
        if message_lower in ['cancel', 'stop', 'exit', 'quit']:
            return self._cancel_claim(session_id)
        
        # Process based on current step
        current_step = claim.current_step
        
        if current_step == ClaimStep.INIT:
            return self._process_incident_date(session_id, message)
        
        elif current_step == ClaimStep.INCIDENT_DATE:
            return self._process_incident_time(session_id, message)
        
        elif current_step == ClaimStep.INCIDENT_TIME:
            return self._process_incident_type(session_id, message)
        
        elif current_step == ClaimStep.INCIDENT_TYPE:
            return self._process_policy_select(session_id, message, user_policies)
        
        elif current_step == ClaimStep.POLICY_SELECT:
            return self._process_description(session_id, message)
        
        elif current_step == ClaimStep.DESCRIPTION:
            return self._process_documents(session_id, message, files)
        
        elif current_step == ClaimStep.DOCUMENTS:
            return self._process_confirmation(session_id, message)
        
        else:
            # Claim already complete
            return ClaimResponse(
                message="Your claim has already been submitted. Would you like to file a new claim?",
                current_step=ClaimStep.COMPLETE,
                is_complete=True
            )
    
    def _process_incident_date(self, session_id: str, message: str) -> ClaimResponse:
        """Process incident date input"""
        claim = self.active_claims[session_id]
        
        # Try to parse date
        date_patterns = [
            r'(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})',  # DD/MM/YYYY
            r'(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})',    # YYYY/MM/DD
        ]
        
        parsed_date = None
        for pattern in date_patterns:
            match = re.search(pattern, message)
            if match:
                try:
                    parts = match.groups()
                    if len(parts[0]) == 4:  # YYYY/MM/DD format
                        parsed_date = f"{parts[2]}/{parts[1]}/{parts[0]}"
                    else:
                        parsed_date = f"{parts[0]}/{parts[1]}/{parts[2]}"
                    break
                except:
                    continue
        
        if not parsed_date:
            return ClaimResponse(
                message="❌ I couldn't understand that date. Please provide in DD/MM/YYYY format (e.g., 25/12/2024):",
                current_step=ClaimStep.INIT,
                is_complete=False
            )
        
        claim.incident_date = parsed_date
        claim.current_step = ClaimStep.INCIDENT_DATE
        
        return ClaimResponse(
            message=self.STEP_PROMPTS[ClaimStep.INCIDENT_DATE],
            current_step=ClaimStep.INCIDENT_TIME,
            is_complete=False
        )
    
    def _process_incident_time(self, session_id: str, message: str) -> ClaimResponse:
        """Process incident time input"""
        claim = self.active_claims[session_id]
        
        # Accept various time formats
        claim.incident_time = message.strip()
        claim.current_step = ClaimStep.INCIDENT_TIME
        
        return ClaimResponse(
            message=self.STEP_PROMPTS[ClaimStep.INCIDENT_TIME],
            current_step=ClaimStep.INCIDENT_TYPE,
            is_complete=False
        )
    
    def _process_incident_type(self, session_id: str, message: str) -> ClaimResponse:
        """Process incident type selection"""
        claim = self.active_claims[session_id]
        
        # Try to match selection
        selected_type = None
        message_lower = message.lower().strip()
        
        for num, name, code in self.INCIDENT_TYPES:
            if message.strip() == num or code in message_lower or name.lower() in message_lower:
                selected_type = (name, code)
                break
        
        if not selected_type:
            return ClaimResponse(
                message="❌ Please select a valid option (1-5):\n\n" + self.STEP_PROMPTS[ClaimStep.INCIDENT_TIME],
                current_step=ClaimStep.INCIDENT_TYPE,
                is_complete=False
            )
        
        claim.incident_type = selected_type[1]
        claim.current_step = ClaimStep.INCIDENT_TYPE
        
        # Get user policies for the prompt
        return ClaimResponse(
            message="Great! Now, which policy is this claim for?\n\nPlease provide your policy number or tell me the policy name:",
            current_step=ClaimStep.POLICY_SELECT,
            is_complete=False,
            metadata={"incident_type": selected_type[0]}
        )
    
    def _process_policy_select(
        self, 
        session_id: str, 
        message: str, 
        user_policies: List[Dict] = None
    ) -> ClaimResponse:
        """Process policy selection"""
        claim = self.active_claims[session_id]
        
        # Try to match policy from user's policies
        if user_policies:
            for policy in user_policies:
                policy_num = str(policy.get('policy_number', ''))
                policy_name = policy.get('policy_name', '').lower()
                
                if policy_num in message or policy_name in message.lower():
                    claim.policy_id = policy.get('id')
                    claim.policy_name = policy.get('policy_name')
                    break
        
        if not claim.policy_id:
            # Accept as text if not matched
            claim.policy_name = message.strip()
        
        claim.current_step = ClaimStep.POLICY_SELECT
        
        return ClaimResponse(
            message=self.STEP_PROMPTS[ClaimStep.POLICY_SELECT],
            current_step=ClaimStep.DESCRIPTION,
            is_complete=False
        )
    
    def _process_description(self, session_id: str, message: str) -> ClaimResponse:
        """Process incident description"""
        claim = self.active_claims[session_id]
        
        if len(message.strip()) < 10:
            return ClaimResponse(
                message="❌ Please provide a more detailed description (at least a few sentences):",
                current_step=ClaimStep.DESCRIPTION,
                is_complete=False
            )
        
        claim.description = message.strip()
        claim.current_step = ClaimStep.DESCRIPTION
        
        # Get required documents for this claim type
        doc_requirements = self.DOCUMENT_REQUIREMENTS.get(
            claim.incident_type, 
            ["Policy Document", "ID Proof", "Supporting Documents"]
        )
        doc_list = "\n".join([f"• {doc}" for doc in doc_requirements])
        
        incident_type_names = {
            "death": "Death Claim",
            "maturity": "Maturity Claim",
            "accident": "Accident/Disability Claim",
            "health": "Health/Hospitalization Claim",
            "surrender": "Surrender/Withdrawal"
        }
        
        prompt = self.STEP_PROMPTS[ClaimStep.DESCRIPTION].format(
            incident_type=incident_type_names.get(claim.incident_type, claim.incident_type),
            document_list=doc_list
        )
        
        return ClaimResponse(
            message=prompt,
            current_step=ClaimStep.DOCUMENTS,
            is_complete=False,
            requires_document_upload=True
        )
    
    def _process_documents(
        self, 
        session_id: str, 
        message: str, 
        files: List = None
    ) -> ClaimResponse:
        """Process document uploads"""
        claim = self.active_claims[session_id]
        
        # Handle file uploads
        if files:
            for file in files:
                if file and self._allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
                    unique_filename = f"claim_{session_id}_{timestamp}_{filename}"
                    
                    # Determine subfolder based on file type
                    subfolder = "documents"
                    file_lower = filename.lower()
                    if 'fir' in file_lower:
                        subfolder = "fir"
                    elif any(ext in file_lower for ext in ['.jpg', '.jpeg', '.png']):
                        subfolder = "photos"
                    elif 'medical' in file_lower or 'hospital' in file_lower:
                        subfolder = "medical"
                    
                    file_path = os.path.join(self.upload_folder, subfolder, unique_filename)
                    file.save(file_path)
                    claim.documents.append(file_path)
                    
                    self._log(f"Document uploaded: {unique_filename}")
        
        # Handle skip
        if message.lower().strip() == 'skip':
            claim.current_step = ClaimStep.DOCUMENTS
        elif files and len(files) > 0:
            claim.current_step = ClaimStep.DOCUMENTS
        else:
            # If no files and no skip, prompt again or check if more to upload
            if 'done' in message.lower() or 'finish' in message.lower():
                claim.current_step = ClaimStep.DOCUMENTS
            else:
                return ClaimResponse(
                    message="📎 Please upload your documents now, or type 'skip' to submit documents later, or 'done' when finished:",
                    current_step=ClaimStep.DOCUMENTS,
                    is_complete=False,
                    requires_document_upload=True
                )
        
        # Move to confirmation
        incident_type_names = {
            "death": "Death Claim",
            "maturity": "Maturity Claim",
            "accident": "Accident/Disability Claim",
            "health": "Health/Hospitalization Claim",
            "surrender": "Surrender/Withdrawal"
        }
        
        prompt = self.STEP_PROMPTS[ClaimStep.DOCUMENTS].format(
            incident_date=claim.incident_date,
            incident_time=claim.incident_time,
            incident_type=incident_type_names.get(claim.incident_type, claim.incident_type),
            policy_name=claim.policy_name or "Not specified",
            description=claim.description[:100] + "..." if len(claim.description) > 100 else claim.description,
            document_count=len(claim.documents)
        )
        
        return ClaimResponse(
            message=prompt,
            current_step=ClaimStep.CONFIRMATION,
            is_complete=False
        )
    
    def _process_confirmation(self, session_id: str, message: str) -> ClaimResponse:
        """Process confirmation and submit claim"""
        claim = self.active_claims[session_id]
        message_lower = message.lower().strip()
        
        if 'edit' in message_lower or 'change' in message_lower or 'no' in message_lower:
            # Allow editing - go back to start
            claim.current_step = ClaimStep.INIT
            return ClaimResponse(
                message="Let's start over. " + self.STEP_PROMPTS[ClaimStep.INIT],
                current_step=ClaimStep.INCIDENT_DATE,
                is_complete=False
            )
        
        if 'confirm' in message_lower or 'yes' in message_lower or 'submit' in message_lower:
            # Submit the claim
            try:
                claim_ref, claim_id = self.database.create_claim(
                    user_id=claim.user_id,
                    policy_id=claim.policy_id or 0,
                    incident_date=claim.incident_date,
                    incident_time=claim.incident_time,
                    incident_type=claim.incident_type,
                    description=claim.description
                )
                
                # Add attachments
                for doc_path in claim.documents:
                    file_type = "DOCUMENT"
                    if 'fir' in doc_path.lower():
                        file_type = "FIR"
                    elif any(ext in doc_path.lower() for ext in ['.jpg', '.jpeg', '.png']):
                        file_type = "PHOTO"
                    elif 'medical' in doc_path.lower():
                        file_type = "MEDICAL"
                    
                    self.database.add_claim_attachment(
                        claim_id=claim_id,
                        file_type=file_type,
                        file_name=os.path.basename(doc_path),
                        file_path=doc_path
                    )
                
                # Clear active claim
                del self.active_claims[session_id]
                
                prompt = self.STEP_PROMPTS[ClaimStep.CONFIRMATION].format(claim_ref=claim_ref)
                
                return ClaimResponse(
                    message=prompt,
                    current_step=ClaimStep.COMPLETE,
                    is_complete=True,
                    claim_reference=claim_ref
                )
                
            except Exception as e:
                self._log(f"Claim submission error: {e}")
                return ClaimResponse(
                    message=f"❌ Error submitting claim: {str(e)}\n\nPlease try again or contact support.",
                    current_step=ClaimStep.CONFIRMATION,
                    is_complete=False
                )
        
        # If neither confirm nor edit
        return ClaimResponse(
            message="Please type **'confirm'** to submit your claim or **'edit'** to make changes:",
            current_step=ClaimStep.CONFIRMATION,
            is_complete=False
        )
    
    def _cancel_claim(self, session_id: str) -> ClaimResponse:
        """Cancel the current claim"""
        if session_id in self.active_claims:
            del self.active_claims[session_id]
        
        return ClaimResponse(
            message="❌ Claim filing cancelled. You can start again anytime by saying 'I want to file a claim'.",
            current_step=ClaimStep.COMPLETE,
            is_complete=True
        )
    
    def is_claim_active(self, session_id: str) -> bool:
        """Check if a claim is active for this session"""
        return session_id in self.active_claims
    
    def get_claim_status(self, session_id: str) -> Optional[ClaimStep]:
        """Get current step for active claim"""
        if session_id in self.active_claims:
            return self.active_claims[session_id].current_step
        return None
    
    def _allowed_file(self, filename: str) -> bool:
        """Check if file extension is allowed"""
        allowed = {'pdf', 'jpg', 'jpeg', 'png', 'gif'}
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed
    
    def _log(self, message: str):
        """Log with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] 📋 CLAIM: {message}")


def create_claim_handler(database, upload_folder: str = "claim_uploads") -> ChatClaimHandler:
    """Factory function to create claim handler"""
    return ChatClaimHandler(database, upload_folder)
