import os

os.add_dll_directory(r"C:\ffmpeg\bin")
os.environ["TORCH_AUDIO_USE_LEGACY_BACKEND"] = "1"  # Force legacy backend BEFORE any torchaudio imports
import json
import re
import time
import hashlib
import torch
import threading
import io
import base64
import torchaudio
import scipy.io.wavfile
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, Response, stream_with_context, render_template, session
from flask_cors import CORS
from werkzeug.utils import secure_filename
import nltk
import database
import secrets
import asyncio
import tempfile
import edge_tts

from conversation_router import conversation_router, ConversationState
from policy_metadata import (
    refresh_policies_catalog, 
    get_all_dynamic_policies_summary, 
    get_dynamic_policy_details,
    DYNAMIC_POLICIES_CATALOG
)

# Import the robust RAG Engine (GGUF Optimized)
from rag_engine import RagEngine

# Import LangChain Insurance Agent
from langchain_agent import InsuranceAgent, create_insurance_agent

app = Flask(__name__)
CORS(app)
app.secret_key = secrets.token_hex(32)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download("punkt")

UPLOAD_FOLDER = 'docs'
ALLOWED_EXTENSIONS = {'pdf'}
CLAIM_UPLOAD_FOLDER = 'claim_uploads'
ALLOWED_CLAIM_EXTENSIONS = {'pdf', 'jpg', 'jpeg', 'png'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['CLAIM_UPLOAD_FOLDER'] = CLAIM_UPLOAD_FOLDER

# Hardware Configuration
USE_CUDA = torch.cuda.is_available()
DEVICE_AUDIO = "cuda:0" if USE_CUDA else "cpu"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("kg", exist_ok=True)
os.makedirs(CLAIM_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'fir'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'photos'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'licenses'), exist_ok=True)

# Global State (Ultra-Lightweight)
state = {
    "rag_engine": None,
    "hybrid_asr": None,
    "insurance_agent": None  # LangChain-based agent
}

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

# --- ZERO-VRAM TTS HELPER ---
def generate_tts_base64(text: str) -> str:
    """Generates TTS using edge-tts (0MB VRAM) and returns base64 audio."""
    async def _generate():
        # en-IN-PrabhatNeural is a high-quality Indian English male voice. 
        # For female, you can use en-IN-NeerjaNeural
        voice = "en-IN-PrabhatNeural"
        communicate = edge_tts.Communicate(text, voice)
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        temp_path = temp_file.name
        temp_file.close()
        
        await communicate.save(temp_path)
        return temp_path
        
    try:
        temp_path = asyncio.run(_generate())
        with open(temp_path, "rb") as f:
            audio_bytes = f.read()
        os.remove(temp_path)
        return base64.b64encode(audio_bytes).decode('utf-8')
    except Exception as e:
        print(f"TTS Error: {e}")
        return ""

def load_models():
    print("⏳ Loading Models (Ultra-Lightweight Local Stack)...")
    
    # 1. Initialize RAG Engine (Loads Qwen GGUF to RTX 5050)
    state["rag_engine"] = RagEngine(metadata_weight=0.3, use_soft_routing=True, use_self_rag=True)
    
    # 2. Initialize LangChain Insurance Agent
    try:
        state["insurance_agent"] = create_insurance_agent(
            rag_engine=state["rag_engine"],
            model=state["rag_engine"].model,
            tokenizer=state["rag_engine"].tokenizer,
            database=database,
            device="cuda" if USE_CUDA else "cpu"
        )
        print("✅ LangChain Insurance Agent initialized")
    except Exception as e:
        print(f"❌ Insurance Agent error: {e}")
        state["insurance_agent"] = None
    
    # 3. Initialize Audio Models (Faster-Whisper)
    try:
        from hybrid_asr import HybridASR
        state["hybrid_asr"] = HybridASR(
            device=DEVICE_AUDIO,
            use_whisper=True,   
            use_m4t=False       # Forced off for lightweight stack
        )
        print("✅ Faster-Whisper ASR loaded")
    except Exception as e:
        print(f"❌ Audio model error: {e}")
        
    # Free VRAM
    if USE_CUDA:
        torch.cuda.empty_cache()
        
    print("✅ All Models loaded. System is optimized for low VRAM.")

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    user = database.authenticate_user(data.get('username'), data.get('password'))
    if user:
        session['user_id'] = user['id']
        session['username'] = user['username']
        session['full_name'] = user['full_name']
        policies = database.get_user_policies(user['id'])
        return jsonify({"success": True, "user": user, "policies": policies})
    return jsonify({"error": "Invalid credentials"}), 401

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({"success": True})

@app.route('/check_session', methods=['GET'])
def check_session():
    if 'user_id' in session:
        policies = database.get_user_policies(session['user_id'])
        return jsonify({"logged_in": True, "user": {"id": session['user_id'], "username": session['username'], "full_name": session['full_name']}, "policies": policies})
    return jsonify({"logged_in": False})

@app.route('/get_user_policies', methods=['GET'])
def get_user_policies_route():
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    return jsonify({"policies": database.get_user_policies(session['user_id'])})

@app.route('/submit_claim', methods=['POST'])
def submit_claim():
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    policy_id = request.form.get('policy_id')
    incident_date = request.form.get('incident_date')
    incident_time = request.form.get('incident_time')
    incident_type = request.form.get('incident_type')
    description = request.form.get('description')
    if not all([policy_id, incident_date, incident_time, incident_type, description]):
        return jsonify({"error": "All fields required"}), 400
    try:
        claim_ref_id, claim_id = database.create_claim(session['user_id'], int(policy_id), incident_date, incident_time, incident_type, description)
        file_mapping = {'fir': ('fir', 'FIR'), 'license': ('licenses', 'LICENSE'), 'photos': ('photos', 'PHOTO')}
        for form_key, (folder, file_type) in file_mapping.items():
            if form_key in request.files:
                files = request.files.getlist(form_key)
                for file in files:
                    if file and allowed_file(file.filename, ALLOWED_CLAIM_EXTENSIONS):
                        filename = secure_filename(file.filename)
                        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
                        unique_filename = f"{claim_ref_id}_{timestamp}_{filename}"
                        file_path = os.path.join(CLAIM_UPLOAD_FOLDER, folder, unique_filename)
                        file.save(file_path)
                        database.add_claim_attachment(claim_id, file_type, unique_filename, file_path)
        return jsonify({"success": True, "claim_reference_id": claim_ref_id, "message": f"Claim submitted! Reference: {claim_ref_id}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_claims', methods=['GET'])
def get_claims():
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    return jsonify({"claims": database.get_user_claims(session['user_id'])})

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"})

# === POLICY CATALOG ENDPOINTS ===

@app.route('/policies_catalog', methods=['GET'])
def policies_catalog():
    """Get all available policies from indexed PDFs"""
    catalog = refresh_policies_catalog()
    policies_list = []
    for policy_id, policy in catalog.items():
        policies_list.append({
            "id": policy_id,
            "name": policy["name"],
            "type": policy["type"],
            "ideal_for": policy["ideal_for"],
            "min_age": policy["min_age"],
            "max_age": policy["max_age"],
            "features": policy["features"][:3],
            "source_file": policy["source_file"]
        })
    return jsonify({"policies": policies_list})

@app.route('/policy_details/<policy_id>', methods=['GET'])
def policy_details(policy_id):
    """Get detailed information about a specific policy"""
    catalog = refresh_policies_catalog()
    details = get_dynamic_policy_details(policy_id)
    if details:
        return jsonify({"details": details, "policy": catalog.get(policy_id)})
    return jsonify({"error": "Policy not found"}), 404

# === LANGCHAIN AGENT ASK ENDPOINT ===

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.json
    query = data.get('query')
    if not query:
        return jsonify({"error": "No query"}), 400
    
    if 'session_id' not in session:
        session['session_id'] = secrets.token_hex(16)
    session_id = session['session_id']
    
    user_id = session.get('user_id')
    user_policies = database.get_user_policies(user_id) if user_id else []
    
    menu_result = conversation_router.handle_menu_response(session_id, query)
    if menu_result and menu_result.get("message"):
        return Response(menu_result["message"], content_type='text/plain')
    
    if menu_result and menu_result.get("rag_query"):
        query = menu_result["rag_query"]
    
    if state["insurance_agent"]:
        def generate_stream():
            for token in state["insurance_agent"].process_stream(
                query=query,
                session_id=session_id,
                user_id=user_id,
                user_policies=user_policies
            ):
                yield token
        return Response(stream_with_context(generate_stream()), content_type='text/plain')
        
    elif state["rag_engine"]:
        user_context = ""
        if user_id:
            policy_list = ", ".join([f"{p['policy_name']}" for p in user_policies])
            user_context = f"\n\nUser Policies: {policy_list}\n"
        enhanced_query = f"{user_context}\n{query}" if user_context else query
        
        return Response(
            stream_with_context(state["rag_engine"].chat_stream_validated(enhanced_query, "", [])), 
            content_type='text/plain'
        )
    else:
        return jsonify({"error": "Agent not initialized"}), 500

@app.route('/ask_with_files', methods=['POST'])
def ask_with_files():
    query = request.form.get('query', '')
    files = request.files.getlist('files') if 'files' in request.files else []
    
    if not query:
        return jsonify({"error": "No query"}), 400
    
    if 'session_id' not in session:
        session['session_id'] = secrets.token_hex(16)
    session_id = session['session_id']
    
    user_id = session.get('user_id')
    user_policies = database.get_user_policies(user_id) if user_id else []
    
    if state["insurance_agent"]:
        response = state["insurance_agent"].process(
            query=query, session_id=session_id, user_id=user_id,
            user_policies=user_policies, is_voice=False, files=files
        )
        return jsonify({
            "response": response.text, "tool_used": response.tool_used,
            "source": response.source, "classification": response.classification,
            "confidence": response.confidence
        })
    else:
        return jsonify({"error": "Agent not initialized"}), 500

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return jsonify({"error": "No file part"}), 400
    files = request.files.getlist('files')
    
    processed_count = 0
    for file in files:
        if file and file.filename.endswith('.pdf'):
            filename = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)
            
            if state["rag_engine"]:
                state["rag_engine"].process_file(path, filename)
                processed_count += 1
    
    if state["rag_engine"] and processed_count > 0:
        state["rag_engine"].reload_index(force_reembed=True)
        
    return jsonify({"message": "Files uploaded successfully", "files_processed": processed_count})

@app.route('/initiate_call', methods=['POST'])
def initiate_call():
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    user = {"full_name": session['full_name'], "id": session['user_id']}
    if 'call_session_id' not in session:
        session['call_session_id'] = secrets.token_hex(16)
    
    call_id = f"CALL-{int(time.time())}"
    user_policies = database.get_user_policies(user['id'])
    
    return jsonify({
        "call_id": call_id,
        "call_session_id": session['call_session_id'],
        "status": "ready",
        "message": f"Voice agent ready for {user['full_name']}. Use /voice_call_interact to start conversation.",
        "user_policies_count": len(user_policies)
    })

@app.route('/voice_call_interact', methods=['POST'])
def voice_call_interact():
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    if state["hybrid_asr"] is None:
        return jsonify({"error": "ASR model not loaded"}), 500
    
    is_init = request.form.get('init', 'false') == 'true'
    temp_path = None
    
    try:
        if is_init:
            from voice_agent import create_voice_agent
            user_policies = database.get_user_policies(session['user_id'])
            
            def rag_retriever(query):
                if state["rag_engine"]:
                    context_str = state["rag_engine"].retrieve(query)
                    return [{"text": context_str, "score": 1.0}]
                return []
            
            agent = create_voice_agent(
                user_name=session['full_name'],
                user_policies=user_policies,
                rag_retriever_func=rag_retriever
            )
            session['voice_agent_active'] = True
            greeting_text = agent.generate_greeting()
            
            # --- 0 VRAM TTS Generation ---
            audio_base64 = generate_tts_base64(greeting_text)
            
            return jsonify({
                "agent_text": greeting_text,
                "audio_base64": audio_base64,
                "status": "active"
            })
        
        if 'audio' not in request.files:
            return jsonify({"error": "No audio provided"}), 400
        
        audio_file = request.files['audio']
        temp_filename = f"call_in_{int(time.time())}.wav"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
        
        audio_file.save(temp_path)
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
        
        waveform = waveform * 1.2
        waveform = torch.clamp(waveform, -1.0, 1.0)
        waveform = waveform.unsqueeze(0)
        
        # --- Faster-Whisper ASR ---
        asr_result = state["hybrid_asr"].transcribe_hybrid(
            waveform=waveform,
            sample_rate=16000
        )
        user_text_corrected = asr_result.get("text", "")
        print(f"🗣️ User said (call): {user_text_corrected}")
        
        from voice_agent import create_voice_agent
        user_policies = database.get_user_policies(session['user_id'])
        
        def rag_retriever(query):
            if state["rag_engine"]:
                context_str = state["rag_engine"].retrieve(query)
                return [{"text": context_str, "score": 1.0}]
            return []
        
        agent = create_voice_agent(
            user_name=session['full_name'], user_policies=user_policies, rag_retriever_func=rag_retriever
        )
        
        agent_text = agent.process_message(user_text_corrected)
        print(f"🤖 Agent responds: {agent_text}")
        
        # --- 0 VRAM TTS Generation ---
        audio_base64 = generate_tts_base64(agent_text)
        
        return jsonify({
            "user_transcription": user_text_corrected, 
            "agent_text": agent_text,
            "audio_base64": audio_base64,
            "status": "active"
        })
        
    except Exception as e:
        print(f"Voice call error: {e}")
        return jsonify({"error": str(e)}), 500
        
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/voice_ask', methods=['POST'])
def voice_ask():
    if state["hybrid_asr"] is None:
        return jsonify({"error": "ASR model not loaded."}), 500

    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files['audio']
    try:
        peek = audio_file.read(4)
        audio_file.seek(0)
        if len(peek) == 0:
            return jsonify({"error": "Empty audio file"}), 400
    except:
        return jsonify({"error": "File read error"}), 400

    temp_filename = f"temp_in_{int(time.time())}_{secrets.token_hex(8)}.dat"
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
    wav_path = temp_path + ".wav"

    try:
        audio_file.save(temp_path)
        file_size = os.path.getsize(temp_path)

        if file_size < 100:
            return jsonify({"error": f"Audio too small ({file_size} bytes)"}), 400

        # === Convert to WAV using ffmpeg.exe ===
        try:
            import subprocess
            ffmpeg_path = r"C:\ffmpeg\bin\ffmpeg.exe"
            subprocess.run([
                ffmpeg_path, '-y', '-i', temp_path,
                '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
                wav_path
            ], check=True, capture_output=True, timeout=10)
        except subprocess.CalledProcessError as e:
            return jsonify({"error": "Audio conversion failed"}), 400
        except FileNotFoundError:
            return jsonify({"error": "FFmpeg not found", "solution": "Install ffmpeg to C:\\ffmpeg\\bin"}), 400

        # === LOAD WITH SCIPY ===
        try:
            sample_rate, audio_data = scipy.io.wavfile.read(wav_path)
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(np.float32) / 32768.0
            elif audio_data.dtype == np.int32:
                audio_data = audio_data.astype(np.float32) / 2147483648.0
            
            if len(audio_data.shape) == 1:
                waveform = torch.tensor(audio_data, dtype=torch.float32).unsqueeze(0)
            else:
                waveform = torch.tensor(audio_data[:, 0], dtype=torch.float32).unsqueeze(0)
        except Exception as load_err:
            return jsonify({"error": "Failed to load WAV file", "details": str(load_err)}), 500

        waveform = waveform / (torch.max(torch.abs(waveform)) + 1e-6)
        waveform = torch.clamp(waveform * 1.2, -1.0, 1.0)

        # --- Faster-Whisper ASR ---
        print("🗣️ Starting Faster-Whisper ASR...")
        asr_result = state["hybrid_asr"].transcribe_hybrid(
            waveform=waveform,
            sample_rate=16000
        )
        transcribed_text = asr_result.get("text", "").strip()
        print(f"✅ ASR: '{transcribed_text}'")

        if not transcribed_text or len(transcribed_text) < 2:
            return jsonify({"error": "No speech detected"}), 400

        if 'session_id' not in session:
            session['session_id'] = secrets.token_hex(16)
        
        user_id = session.get('user_id')
        user_policies = database.get_user_policies(user_id) if user_id else []

        if state["insurance_agent"]:
            response = state["insurance_agent"].process(
                query=transcribed_text, session_id=session['session_id'],
                user_id=user_id, user_policies=user_policies, is_voice=True
            )
            response_text = response.text
        else:
            user_context = ""
            if user_id:
                policy_list = ", ".join([f"{p['policy_name']}" for p in user_policies])
                user_context = f"\n\nUser Policies: {policy_list}\n"
            enhanced_query = f"{user_context}\n{transcribed_text}" if user_context else transcribed_text
            result = state["rag_engine"].chat_with_validation(enhanced_query)
            response_text = result.get("answer", "I couldn't generate a response.") if isinstance(result, dict) else getattr(result, "answer", "I couldn't generate a response.")

        # --- 0 VRAM TTS Generation ---
        audio_base64 = generate_tts_base64(response_text)

        return jsonify({
            "user_transcription": transcribed_text,
            "bot_response": response_text,
            "audio_base64": audio_base64,
            "asr_source": asr_result.get("source", "unknown"),
            "confidence": asr_result.get("confidence", 0.0)
        })

    except Exception as e:
        import traceback
        print(f"❌ FATAL ERROR: {e}")
        traceback.print_exc()
        return jsonify({"error": "Audio processing failed", "details": str(e)}), 500

    finally:
        for path in [temp_path, wav_path]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as cleanup_err:
                    pass

@app.route('/clear', methods=['POST'])
def clear_data():
    if state["rag_engine"]:
        INDEX_PATH = "index.json"
        KG_PATH = "kg/lic_kg_triples.json"
        EMBEDDINGS_CACHE_PATH = "embeddings_cache.pt"
        FAISS_INDEX_PATH = "faiss_index.bin"
        
        for f in [INDEX_PATH, KG_PATH, EMBEDDINGS_CACHE_PATH, FAISS_INDEX_PATH]:
            if os.path.exists(f):
                os.remove(f)
        
        state["rag_engine"].docs = []
        state["rag_engine"].doc_embeddings = None
        state["rag_engine"].faiss_index = None
        state["rag_engine"].kg_facts = []
        
    return jsonify({"message": "Cleared"})

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    database.init_db()
    database.insert_dummy_data()
    load_models()
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)