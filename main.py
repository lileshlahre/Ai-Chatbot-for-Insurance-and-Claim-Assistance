import os
os.add_dll_directory(r"C:\ffmpeg\bin")
os.environ["TORCH_AUDIO_USE_LEGACY_BACKEND"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import base64
import torch
import secrets
import asyncio
import tempfile
import scipy.io.wavfile
import numpy as np
import torchaudio
from datetime import datetime
from typing import List, Optional, Dict
import re
import json  # Added for NDJSON streaming

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from werkzeug.utils import secure_filename

# Imports
import database
from rag_engine import RagEngine
from micro_agents import AgentOrchestrator
from hybrid_asr import HybridASR
from conversation_router import conversation_router
from policy_metadata import (
    refresh_policies_catalog, 
    get_dynamic_policy_details
)
import edge_tts

# Folders setup
UPLOAD_FOLDER = 'docs'
CLAIM_UPLOAD_FOLDER = 'claim_uploads'
ALLOWED_CLAIM_EXTENSIONS = {'pdf', 'jpg', 'jpeg', 'png'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("kg", exist_ok=True)
os.makedirs(CLAIM_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'fir'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'photos'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'licenses'), exist_ok=True)

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

# Global State & Memory
state = {
    "rag": None,
    "asr": None,
    "agent": None
}

# --- NEW: GLOBAL CHAT HISTORY TRACKER ---
# Stores { "session_id": [{"role": "user", "content": "..."}, ...] }
chat_histories: Dict[str, List[Dict[str, str]]] = {}

# --- LIFESPAN MANAGER ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting FastAPI Server...")
    database.init_db()
    state["rag"] = RagEngine()
    
    # Pass database into the orchestrator so the ClaimAssistant can use it
    state["agent"] = AgentOrchestrator(
        rag_engine=state["rag"], 
        claim_handler=None, 
        database=database
    )
    
    state["asr"] = HybridASR(device="cpu", use_m4t=False)
    yield
    print("🛑 Shutting down server...")

# Initialize FastAPI
app = FastAPI(title="LIC AI Agent API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(SessionMiddleware, secret_key=secrets.token_hex(32))

# --- SET UP TEMPLATES AND STATIC FILES ---
templates = Jinja2Templates(directory="templates")
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic Models
class AskQuery(BaseModel):
    query: str

class LoginData(BaseModel):
    username: str
    password: str

# --- ZERO-VRAM TTS HELPER ---
def contains_hindi(text: str) -> bool:
    """Helper function to detect Devanagari (Hindi) script."""
    for char in text:
        if '\u0900' <= char <= '\u097F':
            return True
    return False

async def generate_tts_base64(text: str) -> str:
    # --- Clean Markdown for Natural Speech ---
    clean_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)          # Remove **bold**
    clean_text = re.sub(r'\*([^*]+)\*', r'\1', clean_text)        # Remove *italics*
    clean_text = re.sub(r'#+\s*', '', clean_text)                 # Remove # Headers
    clean_text = re.sub(r'^[-\*]\s+', '', clean_text, flags=re.MULTILINE) # Remove bullet points
    
    # --- CRITICAL FIX: REMOVE COMMAS FROM NUMBERS FOR TTS ---
    # This turns "500,000" into "500000" so the Hindi TTS engine reads it properly as "Paanch Lakh"
    clean_text = re.sub(r'(?<=\d),(?=\d)', '', clean_text)
    
    # --- DYNAMIC LANGUAGE DETECTION ---
    if contains_hindi(clean_text):
        voice = "hi-IN-MadhurNeural"  # Realistic Male Hindi Voice
        # voice = "hi-IN-SwaraNeural" # Use this if you want a Female Hindi Voice
    else:
        voice = "en-IN-PrabhatNeural" # Standard Indian-English Voice
        
    communicate = edge_tts.Communicate(clean_text, voice)
    
    # Create the file and immediately close the Python file handle to prevent WinError 32
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_path = temp_file.name
    temp_file.close() 
    
    try:
        # Save audio using the path
        await communicate.save(temp_path)
        
        # Read the file
        with open(temp_path, "rb") as f:
            audio_bytes = f.read()
            
        return base64.b64encode(audio_bytes).decode('utf-8')
    finally:
        # Guarantee cleanup even if something fails
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"Warning: Could not remove temp TTS file: {e}")

# ==========================================
#                 ROUTES
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serves the main frontend UI."""
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# --- AUTHENTICATION & SESSIONS ---

@app.post("/login")
async def login(data: LoginData, request: Request):
    user = database.authenticate_user(data.username, data.password)
    if user:
        request.session['user_id'] = user['id']
        request.session['username'] = user['username']
        request.session['full_name'] = user['full_name']
        policies = database.get_user_policies(user['id'])
        return {"success": True, "user": user, "policies": policies}
    return JSONResponse(status_code=401, content={"error": "Invalid credentials"})

@app.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return {"success": True}

@app.get("/check_session")
async def check_session(request: Request):
    user_id = request.session.get('user_id')
    if user_id:
        policies = database.get_user_policies(user_id)
        return {
            "logged_in": True, 
            "user": {
                "id": user_id, 
                "username": request.session.get('username'), 
                "full_name": request.session.get('full_name')
            }, 
            "policies": policies
        }
    return {"logged_in": False}


# --- USER DATA & CLAIMS ---

@app.get("/get_user_policies")
async def get_user_policies_route(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Not authenticated"})
    return {"policies": database.get_user_policies(user_id)}

@app.get("/get_claims")
async def get_claims(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Not authenticated"})
    return {"claims": database.get_user_claims(user_id)}

@app.post("/submit_claim")
async def submit_claim(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Not authenticated"})
    
    form = await request.form()
    policy_id = form.get('policy_id')
    incident_date = form.get('incident_date')
    incident_time = form.get('incident_time')
    incident_type = form.get('incident_type')
    description = form.get('description')
    
    if not all([policy_id, incident_date, incident_time, incident_type, description]):
        return JSONResponse(status_code=400, content={"error": "All fields required"})
        
    try:
        claim_ref_id, claim_id = database.create_claim(user_id, int(policy_id), incident_date, incident_time, incident_type, description)
        file_mapping = {'fir': ('fir', 'FIR'), 'license': ('licenses', 'LICENSE'), 'photos': ('photos', 'PHOTO')}
        
        for form_key, (folder, file_type) in file_mapping.items():
            files = form.getlist(form_key)
            for file in files:
                if hasattr(file, 'filename') and file.filename and allowed_file(file.filename, ALLOWED_CLAIM_EXTENSIONS):
                    filename = secure_filename(file.filename)
                    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
                    unique_filename = f"{claim_ref_id}_{timestamp}_{filename}"
                    file_path = os.path.join(CLAIM_UPLOAD_FOLDER, folder, unique_filename)
                    
                    with open(file_path, "wb") as buffer:
                        buffer.write(await file.read())
                        
                    database.add_claim_attachment(claim_id, file_type, unique_filename, file_path)
                    
        return {"success": True, "claim_reference_id": claim_ref_id, "message": f"Claim submitted! Reference: {claim_ref_id}"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# --- POLICY CATALOG ---

@app.get("/policies_catalog")
async def policies_catalog():
    catalog = refresh_policies_catalog()
    policies_list = [
        {
            "id": pid, "name": p["name"], "type": p["type"], "ideal_for": p["ideal_for"],
            "min_age": p["min_age"], "max_age": p["max_age"], "features": p["features"][:3], "source_file": p["source_file"]
        } for pid, p in catalog.items()
    ]
    return {"policies": policies_list}

@app.get("/policy_details/{policy_id}")
async def policy_details(policy_id: str):
    catalog = refresh_policies_catalog()
    details = get_dynamic_policy_details(policy_id)
    if details:
        return {"details": details, "policy": catalog.get(policy_id)}
    return JSONResponse(status_code=404, content={"error": "Policy not found"})


# --- SYSTEM MANAGEMENT ---

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    processed_count = 0
    for file in files:
        if file.filename and file.filename.endswith('.pdf'):
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            
            with open(path, "wb") as buffer:
                buffer.write(await file.read())
            
            if state["rag"]:
                state["rag"].process_file(path, filename)
                processed_count += 1
                
    if state["rag"] and processed_count > 0:
        state["rag"].reload_index(force_reembed=True)
        
    return {"message": "Files uploaded successfully", "files_processed": processed_count}

@app.post("/clear")
async def clear_data():
    if state["rag"]:
        for f in [INDEX_PATH, KG_PATH, EMBEDDINGS_CACHE_PATH, FAISS_INDEX_PATH]:
            if os.path.exists(f):
                os.remove(f)
        
        state["rag"].docs = []
        state["rag"].doc_embeddings = None
        state["rag"].faiss_index = None
        state["rag"].kg_facts = []
        chat_histories.clear() # Clear memory too
    return {"message": "Cleared"}


# --- CORE AGENT CHAT & VOICE ---

@app.post("/ask")
async def ask_question(data: AskQuery, request: Request):
    user_id = request.session.get('user_id')
    user_policies = database.get_user_policies(user_id) if user_id else []
    
    # Handle Session ID
    session_id = request.session.get("session_id")
    if not session_id:
        session_id = secrets.token_hex(16)
        request.session["session_id"] = session_id
        
    # Initialize history for this session if it doesn't exist
    if session_id not in chat_histories:
        chat_histories[session_id] = []
        
    # --- Menu Interceptor ---
    menu_result = conversation_router.handle_menu_response(session_id, data.query)
    if menu_result and menu_result.get("message"):
        async def string_generator():
            yield menu_result["message"]
        return StreamingResponse(string_generator(), media_type='text/plain')
    
    query_to_process = menu_result["rag_query"] if menu_result and menu_result.get("rag_query") else data.query
    
    # Run through the Agent Orchestrator WITH HISTORY
    result_stream = state["agent"].process(
        query=query_to_process, 
        session_id=session_id,
        user_id=user_id,
        user_policies=user_policies,
        history=chat_histories[session_id] # --- INJECT HISTORY FOR RRF ---
    )
    
    # We must wrap the generator to capture the full response and save it to history
    async def stream_and_record():
        full_response = ""
        for chunk in result_stream:
            full_response += chunk
            yield chunk
            
        # Save conversation to memory after generating
        chat_histories[session_id].append({"role": "user", "content": query_to_process})
        chat_histories[session_id].append({"role": "assistant", "content": full_response})
        
    return StreamingResponse(stream_and_record(), media_type='text/plain')

@app.post("/ask_with_files")
async def ask_with_files(request: Request):
    form = await request.form()
    query = form.get('query', '')
    files = form.getlist('files')
    
    if not query:
        return JSONResponse(status_code=400, content={"error": "No query"})
        
    session_id = request.session.get("session_id")
    if not session_id:
        session_id = secrets.token_hex(16)
        request.session["session_id"] = session_id
        
    if session_id not in chat_histories:
        chat_histories[session_id] = []
        
    user_id = request.session.get('user_id')
    user_policies = database.get_user_policies(user_id) if user_id else []
    
    # Call process() and consume the generator stream completely into text
    result_stream = state["agent"].process(
        query=query, session_id=session_id, user_id=user_id,
        user_policies=user_policies, is_voice=False, files=files,
        history=chat_histories[session_id]
    )
    
    final_text = "".join(list(result_stream))
    
    # Save conversation to memory
    chat_histories[session_id].append({"role": "user", "content": query})
    chat_histories[session_id].append({"role": "assistant", "content": final_text})
    
    return {
        "response": final_text, 
        "tool_used": "MicroAgentOrchestrator",
        "source": "System", 
        "classification": "file_upload",
        "confidence": 1.0
    }


@app.post("/initiate_call")
async def initiate_call(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Not authenticated"})
        
    if 'call_session_id' not in request.session:
        request.session['call_session_id'] = secrets.token_hex(16)
        
    call_id = f"CALL-{int(time.time())}"
    user_policies = database.get_user_policies(user_id)
    full_name = request.session.get('full_name', 'User')
    
    return {
        "call_id": call_id,
        "call_session_id": request.session['call_session_id'],
        "status": "ready",
        "message": f"Voice agent ready for {full_name}. Use /voice_call_interact to start conversation.",
        "user_policies_count": len(user_policies)
    }


@app.post("/voice_call_interact")
async def voice_call_interact(request: Request):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Not authenticated"})
        
    form = await request.form()
    is_init = form.get('init', 'false') == 'true'
    temp_path = None
    
    try:
        if is_init:
            from voice_agent import create_voice_agent
            user_policies = database.get_user_policies(user_id)
            
            def rag_retriever(query):
                if state["rag"]:
                    return [{"text": state["rag"].retrieve(query), "score": 1.0}]
                return []
            
            agent = create_voice_agent(
                user_name=request.session.get('full_name', 'User'),
                user_policies=user_policies,
                rag_retriever_func=rag_retriever
            )
            request.session['voice_agent_active'] = True
            greeting_text = agent.generate_greeting()
            
            audio_base64 = await generate_tts_base64(greeting_text)
            return {"agent_text": greeting_text, "audio_base64": audio_base64, "status": "active"}
            
        audio_file = form.get('audio')
        if not audio_file:
            return JSONResponse(status_code=400, content={"error": "No audio provided"})
            
        temp_filename = f"call_in_{int(time.time())}.wav"
        temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        
        with open(temp_path, "wb") as buffer:
            buffer.write(await audio_file.read())
            
        waveform, sample_rate = torchaudio.load(temp_path)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)
            
        waveform = waveform / torch.max(torch.abs(waveform))
        waveform = waveform.squeeze()
        if waveform.dim() == 0:
            waveform = waveform.unsqueeze(0)
        
        waveform = torch.clamp(waveform * 1.2, -1.0, 1.0).unsqueeze(0)
        
        # --- Faster-Whisper ASR ---
        asr_result = state["asr"].transcribe_hybrid(waveform=waveform, sample_rate=16000)
        user_text_corrected = asr_result.get("text", "")
        
        from voice_agent import create_voice_agent
        user_policies = database.get_user_policies(user_id)
        
        def rag_retriever(query):
            if state["rag"]:
                return [{"text": state["rag"].retrieve(query), "score": 1.0}]
            return []
            
        agent = create_voice_agent(
            user_name=request.session.get('full_name', 'User'), 
            user_policies=user_policies, 
            rag_retriever_func=rag_retriever
        )
        
        agent_text = agent.process_message(user_text_corrected)
        audio_base64 = await generate_tts_base64(agent_text)
        
        return {
            "user_transcription": user_text_corrected, 
            "agent_text": agent_text,
            "audio_base64": audio_base64,
            "status": "active"
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/voice_ask")
async def voice_ask(request: Request, audio: UploadFile = File(...)):
    """Zero-Latency Sentence-by-Sentence Voice Streaming API"""
    temp_in = f"temp_in_{int(time.time())}.webm"
    temp_wav = f"temp_out_{int(time.time())}.wav"
    
    with open(temp_in, "wb") as f:
        f.write(await audio.read())
        
    try:
        import subprocess
        ffmpeg_path = r"C:\ffmpeg\bin\ffmpeg.exe"
        subprocess.run([
            ffmpeg_path, '-y', '-i', temp_in,
            '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
            temp_wav
        ], check=True, capture_output=True, timeout=10)
    except Exception as e:
        print(f"FFmpeg conversion failed: {e}")
        temp_wav = temp_in 
        
    asr_result = state["asr"].transcribe_hybrid(audio_path=temp_wav)
    transcribed_text = asr_result.get("text", "").strip()
    
    if os.path.exists(temp_in): os.remove(temp_in)
    if os.path.exists(temp_wav): os.remove(temp_wav)
    
    if len(transcribed_text) < 2:
        return JSONResponse(status_code=400, content={"error": "No speech detected"})

    user_id = request.session.get('user_id')
    session_id = request.session.get("session_id", secrets.token_hex(16))
    user_policies = database.get_user_policies(user_id) if user_id else []
    
    if session_id not in chat_histories:
        chat_histories[session_id] = []

    # --- ZERO-LATENCY EVENT STREAM GENERATOR ---
    async def event_stream():
        # Step 1: Instantly send what the user said to the UI
        yield json.dumps({"type": "transcription", "text": transcribed_text}) + "\n"
        
        # Start RAG + LLM Generation
        result_stream = state["agent"].process(
            query=transcribed_text, 
            session_id=session_id, 
            user_id=user_id,
            user_policies=user_policies,
            history=chat_histories[session_id]
        )
        
        sentence_buffer = ""
        full_text = ""
        
        # Step 2: Stream Tokens and Detect Sentences
        for chunk in result_stream:
            sentence_buffer += chunk
            full_text += chunk
            
            # If we hit punctuation, trigger TTS for that sentence and send it immediately!
            if any(punct in sentence_buffer for punct in ['. ', '? ', '! ', '\n']):
                clean_sent = re.sub(r'[*#]', '', sentence_buffer).strip()
                if clean_sent:
                    # Generate Audio while LLM generates the next sentence
                    audio_b64 = await generate_tts_base64(clean_sent)
                    yield json.dumps({"type": "audio_chunk", "text": sentence_buffer, "audio": audio_b64}) + "\n"
                sentence_buffer = ""
                
        # Send any remaining trailing words
        clean_sent = re.sub(r'[*#]', '', sentence_buffer).strip()
        if clean_sent:
            audio_b64 = await generate_tts_base64(clean_sent)
            yield json.dumps({"type": "audio_chunk", "text": sentence_buffer, "audio": audio_b64}) + "\n"
            
        # End stream & Save memory
        chat_histories[session_id].append({"role": "user", "content": transcribed_text})
        chat_histories[session_id].append({"role": "assistant", "content": full_text})
        
    # Return as an NDJSON stream so the frontend can read chunks in real-time
    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

if __name__ == "__main__":
    import uvicorn
    # Run using Uvicorn ASGI server
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=False)