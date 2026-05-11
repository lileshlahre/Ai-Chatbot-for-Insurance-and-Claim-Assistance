import os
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
from sentence_transformers import SentenceTransformer, util, CrossEncoder
import fitz
import faiss
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer, AutoProcessor, SeamlessM4TModel
import nltk
import database
import secrets
from conversation_router import conversation_router, ConversationState
from policy_metadata import (
    refresh_policies_catalog, 
    get_all_dynamic_policies_summary, 
    get_dynamic_policy_details,
    DYNAMIC_POLICIES_CATALOG
)

app = Flask(__name__)
CORS(app)
app.secret_key = secrets.token_hex(32)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download("punkt_tab")

UPLOAD_FOLDER = 'docs'
ALLOWED_EXTENSIONS = {'pdf'}
CLAIM_UPLOAD_FOLDER = 'claim_uploads'
ALLOWED_CLAIM_EXTENSIONS = {'pdf', 'jpg', 'jpeg', 'png'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['CLAIM_UPLOAD_FOLDER'] = CLAIM_UPLOAD_FOLDER
INDEX_PATH = "index.json"
KG_PATH = "kg/lic_kg_triples.json"
EMBEDDINGS_CACHE_PATH = "embeddings_cache.pt"
FAISS_INDEX_PATH = "faiss_index.bin"

USE_CUDA = torch.cuda.is_available()
if USE_CUDA and torch.cuda.device_count() >= 2:
    DEVICE_LLM = "cuda:0"
    DEVICE_RERANKER = "cuda:1"
    DEVICE_AUDIO = "cuda:1"
    DEVICE_EMBEDDER = "cpu"
elif USE_CUDA:
    DEVICE_LLM = "cuda"
    DEVICE_RERANKER = "cuda"
    DEVICE_AUDIO = "cuda"
    DEVICE_EMBEDDER = "cpu"
else:
    DEVICE_LLM = DEVICE_RERANKER = DEVICE_EMBEDDER = DEVICE_AUDIO = "cpu"

GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
AUDIO_MODEL = "facebook/hf-seamless-m4t-medium"

RAG_TOP_K = 12
HYBRID_ALPHA = 0.6
RETRIEVAL_SCORE_THRESHOLD = 0.40
MAX_TOTAL_TOKENS = 4096
GEN_MAX_NEW_TOKENS = 512
CHUNK_SIZE = 768

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("kg", exist_ok=True)
os.makedirs(CLAIM_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'fir'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'photos'), exist_ok=True)
os.makedirs(os.path.join(CLAIM_UPLOAD_FOLDER, 'licenses'), exist_ok=True)

state = {
    "embedder": None, "reranker":  None, "model": None, "tokenizer": None,
    "audio_processor": None, "audio_model": None, "docs": [],
    "doc_embeddings": None, "faiss_index": None, "kg_facts": [], "kg_embeddings": None,
    "hybrid_asr": None  # NEW: Hybrid ASR system
}

def hash_text(text):
    return hashlib.sha256(text.encode('utf-8', errors='ignore')).hexdigest()[:16]

def clean_text(s):
    s = re.sub(r"<\|.*?\|>", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

def clean_for_bm25(text):
    text = re.sub(r"Life Insurance Corporation.*?India", "", text, flags=re.I)
    text = re.sub(r"[^\w\s\.\,\:\;\-\(\)\%₹]", " ", text)
    return clean_text(text)

def get_plan_name(filename):
    PLAN_MAP = {"amritbaal": "Amritbaal", "bima jyoti": "Bima Jyoti", "jeevan azad": "Jeevan Azad",
        "jeevan labh": "Jeevan Labh", "jeevan lakshya": "Jeevan Lakshya",
        "new endowment": "New Endowment", "new jeevan anand": "New Jeevan Anand",
        "jeevan umang": "Jeevan Umang", "jeevan utsav": "Jeevan Utsav"}
    name = filename.lower()
    for key, plan in PLAN_MAP.items():
        if key in name: return plan
    return "Unknown Plan"

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def load_models():
    print("⏳ Loading Models...")
    state["embedder"] = SentenceTransformer(EMBED_MODEL, device=DEVICE_EMBEDDER)
    state["reranker"] = CrossEncoder(RERANK_MODEL, max_length=512, device=DEVICE_RERANKER)
    state["tokenizer"] = AutoTokenizer.from_pretrained(GEN_MODEL, trust_remote_code=True)
    state["model"] = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype=torch.float16 if "cuda" in DEVICE_LLM else torch.float32, device_map=DEVICE_LLM, trust_remote_code=True)
    state["model"].eval()
    try:
        state["audio_processor"] = AutoProcessor.from_pretrained(AUDIO_MODEL)
        state["audio_model"] = SeamlessM4TModel.from_pretrained(AUDIO_MODEL, torch_dtype=torch.float16 if "cuda" in DEVICE_AUDIO else torch.float32).to(DEVICE_AUDIO)
        state["audio_model"].eval()
        
        # Initialize Hybrid ASR System
        from hybrid_asr import HybridASR
        state["hybrid_asr"] = HybridASR(
            device=DEVICE_AUDIO if "cuda" in DEVICE_AUDIO else "cuda" if USE_CUDA else "cpu",
            use_whisper=True,   # Use Whisper Medium v3
            use_m4t=True        # Use M4T as fallback
        )
    except Exception as e:
        print(f"Audio model error: {e}")
    print("✅ Models loaded")

def load_data():
    index_data = []
    if os.path.exists(INDEX_PATH):
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            index_data = json.load(f)
    state["docs"] = []
    texts = []
    for item in index_data:
        path = os.path.join(UPLOAD_FOLDER, item["chunk_file"])
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            state["docs"].append({**item, "text": text})
            texts.append(text)
    if not texts:
        return
    current_hashes = [hash_text(t) for t in texts]
    loaded_cache = False
    if os.path.exists(EMBEDDINGS_CACHE_PATH):
        try:
            cache = torch.load(EMBEDDINGS_CACHE_PATH)
            if cache.get("chunk_hashes") == current_hashes:
                state["doc_embeddings"] = cache["embeddings"]
                if os.path.exists(FAISS_INDEX_PATH):
                    state["faiss_index"] = faiss.read_index(FAISS_INDEX_PATH)
                loaded_cache = True
        except: pass
    if not loaded_cache:
        embeddings = state["embedder"].encode(texts, convert_to_tensor=True, normalize_embeddings=True)
        if embeddings.is_cuda: embeddings = embeddings.cpu()
        state["doc_embeddings"] = embeddings
        embeddings_np = embeddings.numpy()
        dim = embeddings_np.shape[1]
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 80
        index.add(embeddings_np)
        state["faiss_index"] = index
        faiss.write_index(index, FAISS_INDEX_PATH)
        torch.save({"embeddings": embeddings, "chunk_hashes": current_hashes}, EMBEDDINGS_CACHE_PATH)
    if os.path.exists(KG_PATH):
        with open(KG_PATH, "r") as f:
            state["kg_facts"] = json.load(f).get("facts", [])
        kg_texts = [f"{f['subject']}: {f['object']}" for f in state["kg_facts"]]
        if kg_texts:
            state["kg_embeddings"] = state["embedder"].encode(kg_texts, convert_to_tensor=True, normalize_embeddings=True)
            if state["kg_embeddings"].is_cuda: state["kg_embeddings"] = state["kg_embeddings"].cpu()

def hybrid_retrieve(query):
    if not state["docs"] or state["faiss_index"] is None:
        return []
    q_emb = state["embedder"].encode(query, convert_to_tensor=True, normalize_embeddings=True)
    if q_emb.is_cuda: q_emb = q_emb.cpu()
    D, I = state["faiss_index"].search(q_emb.numpy().reshape(1, -1), RAG_TOP_K * 2)
    faiss_hits = {int(i): float(d) for i, d in zip(I[0], D[0]) if d > 0.3}
    tokenized_corpus = [nltk.word_tokenize(clean_for_bm25(d["text"]).lower()) for d in state["docs"]]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(nltk.word_tokenize(clean_for_bm25(query).lower()))
    combined_scores = {}
    for i in faiss_hits:
        norm_bm25 = (bm25_scores[i] - min(bm25_scores)) / (max(bm25_scores) - min(bm25_scores) + 1e-6)
        combined_scores[i] = HYBRID_ALPHA * faiss_hits[i] + (1 - HYBRID_ALPHA) * norm_bm25
    top_ids = sorted(combined_scores, key=combined_scores.get, reverse=True)[:RAG_TOP_K]
    if state["reranker"]:
        passages = [state["docs"][i]["text"] for i in top_ids]
        pairs = [[query, p] for p in passages]
        scores = state["reranker"].predict(pairs)
        reranked = sorted(zip(top_ids, scores), key=lambda x: x[1], reverse=True)
        return [{"corpus_id": i, "score": float(s)} for i, s in reranked]
    return [{"corpus_id": i, "score": combined_scores[i]} for i in top_ids]

def query_kg_search(query):
    if not state["kg_facts"] or state["kg_embeddings"] is None:
        return "No structured fact found."
    q_emb = state["embedder"].encode(query, convert_to_tensor=True, normalize_embeddings=True)
    if q_emb.is_cuda: q_emb = q_emb.cpu()
    hits = util.semantic_search(q_emb, state["kg_embeddings"], top_k=3)[0]
    matches = []
    for hit in hits:
        if hit["score"] > 0.65:
            f = state["kg_facts"][hit["corpus_id"]]
            matches.append(f"[{get_plan_name(f['source'])}] {f['subject']}: {f['object']}")
    return "\n".join(matches) if matches else "No structured fact found."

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
    # Refresh catalog from indexed files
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

# === CONVERSATION-ENHANCED ASK ENDPOINT ===

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.json
    query = data.get('query')
    if not query:
        return jsonify({"error": "No query"}), 400
    
    # Get or create session ID for conversation state
    if 'session_id' not in session:
        session['session_id'] = secrets.token_hex(16)
    session_id = session['session_id']
    
    # Check if this is first message (greeting)
    state = conversation_router.state_manager.get_state(session_id)
    is_first_message = len(state.get("history", [])) == 0
    
    # Add user message to history
    conversation_router.state_manager.add_to_history(session_id, "user", query)
    
    # If first message, send greeting
    if is_first_message:
        user_id = session.get('user_id')
        greeting = conversation_router.handle_greeting(session_id, user_id)
        conversation_router.state_manager.add_to_history(session_id, "assistant", greeting)
        return Response(greeting, content_type='text/plain')
    
    # Classify intent and route conversation
    current_state_name = state.get("current_state", ConversationState.INQUIRY)
    intent = conversation_router.classify_intent(query, current_state_name)
    
    # Handle based on intent and state
    router_response = None
    
    if current_state_name == ConversationState.PURCHASE_COLLECTING:
        router_response = conversation_router.handle_purchase_collecting(session_id, query)
    elif intent == "purchase" or current_state_name == ConversationState.PURCHASE_INIT:
        router_response = conversation_router.handle_purchase_init(session_id, query)
    elif intent == "claim":
        router_response = conversation_router.handle_claim_flow(session_id, 'user_id' in session)
    elif intent == "call_request":
        router_response = conversation_router.handle_call_request(session_id, 'user_id' in session)
    elif intent == "inquiry":
        router_response = conversation_router.handle_inquiry(session_id, query, "")
    
    # If router provided response, use it
    if router_response:
        conversation_router.state_manager.add_to_history(session_id, "assistant", router_response)
        return Response(router_response, content_type='text/plain')
    
    # Otherwise use RAG for detailed inquiry
    user_context = ""
    if 'user_id' in session:
        policies = database.get_user_policies(session['user_id'])
        policy_list = ", ".join([f"{p['policy_name']} ({p['policy_number']})" for p in policies])
        user_context = f"\n\nUser: {session['full_name']}\nPolicies: {policy_list}\n"
    
    kg_context = query_kg_search(query)
    rag_hits = hybrid_retrieve(query)
    rag_context = ""
    for hit in rag_hits:
        if hit["score"] > RETRIEVAL_SCORE_THRESHOLD:
            doc = state["docs"][hit["corpus_id"]]
            rag_context += f"[{doc.get('source', '')}] {doc.get('text', '')[:800]}\n\n"
    system_prompt = "You are LIC Assistant. Use ONLY context.\n" + user_context + "\nContext:\n" + rag_context[:2500] + "\n\nKG:\n" + kg_context[:1000]
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]
    input_text = state["tokenizer"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = state["tokenizer"](input_text, return_tensors="pt").to(DEVICE_LLM)
    def generate():
        streamer = TextIteratorStreamer(state["tokenizer"], skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = dict(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, max_new_tokens=GEN_MAX_NEW_TOKENS, temperature=0.3, do_sample=True, streamer=streamer)
        thread = threading.Thread(target=state["model"].generate, kwargs=generation_kwargs)
        thread.start()
        for new_text in streamer:
            yield new_text
    return Response(stream_with_context(generate()), content_type='text/plain')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files:
        return jsonify({"error": "No file part"}), 400
    files = request.files.getlist('files')
    new_index_entries = []
    current_index = []
    if os.path.exists(INDEX_PATH):
        with open(INDEX_PATH, 'r') as f:
            current_index = json.load(f)
    for file in files:
        if file and file.filename.endswith('.pdf'):
            filename = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)
            with fitz.open(path) as doc:
                text = "\n".join([page.get_text() for page in doc])
            chunks = [text[i:i+CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
            current_index = [x for x in current_index if x['original_file'] != filename]
            for i, chunk in enumerate(chunks):
                c_filename = f"{os.path.splitext(filename)[0]}_c{i:04d}.txt"
                c_path = os.path.join(UPLOAD_FOLDER, c_filename)
                with open(c_path, "w", encoding="utf-8") as f:
                    f.write(chunk)
                new_index_entries.append({"original_file": filename, "chunk_file": c_filename, "source": filename, "text_hash": hash_text(chunk)})
    current_index.extend(new_index_entries)
    with open(INDEX_PATH, 'w') as f:
        json.dump(current_index, f)
    load_data()
    return jsonify({"message": "Files uploaded successfully", "chunks_added": len(new_index_entries)})

@app.route('/initiate_call', methods=['POST'])
def initiate_call():
    """Initialize voice call with AI agent"""
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    user = {
        "full_name": session['full_name'], 
        "id": session['user_id']
    }
    
    # Create unique call session
    if 'call_session_id' not in session:
        session['call_session_id'] = secrets.token_hex(16)
    
    call_id = f"CALL-{int(time.time())}"
    
    # Get user policies for agent context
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
    """
    Handle voice interaction during call.
    Receives audio, transcribes, processes with agent, and returns TTS response.
    """
    if 'user_id' not in session:
        return jsonify({"error": "Not authenticated"}), 401
    
    if state["audio_model"] is None:
        return jsonify({"error": "Audio model not loaded"}), 500
    
    # Check if this is initialization or continuation
    is_init = request.form.get('init', 'false') == 'true'
    
    if is_init:
        # Initialize voice agent
        from voice_agent import create_voice_agent
        
        user_policies = database.get_user_policies(session['user_id'])
        
        # Create RAG retriever function
        def rag_retriever(query):
            hits = hybrid_retrieve(query)
            results = []
            for hit in hits[:3]:
                if hit["score"] > RETRIEVAL_SCORE_THRESHOLD:
                    doc = state["docs"][hit["corpus_id"]]
                    results.append({"text": doc.get('text', ''), "score": hit["score"]})
            return results
        
        # Create agent
        agent = create_voice_agent(
            user_name=session['full_name'],
            user_policies=user_policies,
            rag_retriever_func=rag_retriever
        )
        
        # Store agent in session (in production, use Redis or similar)
        session['voice_agent_active'] = True
        
        # Generate greeting
        greeting_text = agent.generate_greeting()
        
        # Convert greeting to speech
        tts_inputs = state["audio_processor"](text=greeting_text, src_lang="eng", return_tensors="pt").to(DEVICE_AUDIO)
        audio_array_tensor = state["audio_model"].generate(**tts_inputs, tgt_lang="eng", generate_speech=True)[0]
        audio_array = audio_array_tensor.cpu().numpy().squeeze()
        sample_rate_out = state["audio_model"].config.sampling_rate or 16000
        
        wav_io = io.BytesIO()
        scipy.io.wavfile.write(wav_io, sample_rate_out, audio_array)
        wav_bytes = wav_io.getvalue()
        audio_base64 = base64.b64encode(wav_bytes).decode('utf-8')
        
        return jsonify({
            "agent_text": greeting_text,
            "audio_base64": audio_base64,
            "status": "active"
        })
    
    # Handle ongoing conversation
    if 'audio' not in request.files:
        return jsonify({"error": "No audio provided"}), 400
    
    audio_file = request.files['audio']
    temp_filename = f"call_in_{int(time.time())}.wav"
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
    
    try:
        # Save and process audio
        audio_file.save(temp_path)
        waveform, sample_rate = torchaudio.load(temp_path)
        
        # Ensure mono audio (M4T expects single channel)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Better resampling with higher quality
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, 
                new_freq=16000,
                resampling_method='sinc_interpolation'  # Higher quality
            )
            waveform = resampler(waveform)
        
        # Normalize audio to improve recognition
        waveform = waveform / torch.max(torch.abs(waveform))
        
        # Trim silence at beginning and end
        waveform = waveform.squeeze()
        if waveform.dim() == 0:
            waveform = waveform.unsqueeze(0)
        
        # Apply slight volume boost for quieter recordings
        waveform = waveform * 1.2
        waveform = torch.clamp(waveform, -1.0, 1.0)
        
        waveform = waveform.unsqueeze(0)  # Add batch dimension
        
        # ASR - Transcribe user speech with better parameters
        inputs = state["audio_processor"](
            audio=waveform, 
            return_tensors="pt", 
            sampling_rate=16000,
            padding=True
        ).to(DEVICE_AUDIO)
        
        # Generate with better beam search for accuracy
        output_tokens = state["audio_model"].generate(
            **inputs, 
            tgt_lang="eng", 
            generate_speech=False,
            num_beams=5,  # Beam search for better accuracy
            max_new_tokens=256
        )
        
        if hasattr(output_tokens, "sequences"):
            output_tokens = output_tokens.sequences
        
        def flatten_tokens(tokens):
            if isinstance(tokens, torch.Tensor):
                tokens = tokens.cpu().tolist()
            if isinstance(tokens, list):
                if not tokens:
                    return []
                if isinstance(tokens[0], list):
                    return flatten_tokens(tokens[0])
                return tokens
            return [tokens]
        
        final_ids = flatten_tokens(output_tokens)
        user_text = state["audio_processor"].tokenizer.decode(final_ids, skip_special_tokens=True)
        
        # Apply ASR correction for policy names
        from asr_correction import correct_asr_transcription
        user_text_corrected = correct_asr_transcription(user_text)
        
        print(f"🗣️ User said (call): {user_text_corrected}")
        
        # Process with voice agent
        from voice_agent import create_voice_agent
        
        user_policies = database.get_user_policies(session['user_id'])
        
        def rag_retriever(query):
            hits = hybrid_retrieve(query)
            results = []
            for hit in hits[:3]:
                if hit["score"] > RETRIEVAL_SCORE_THRESHOLD:
                    doc = state["docs"][hit["corpus_id"]]
                    results.append({"text": doc.get('text', ''), "score": hit["score"]})
            return results
        
        agent = create_voice_agent(
            user_name=session['full_name'],
            user_policies=user_policies,
            rag_retriever_func=rag_retriever
        )
        
        agent_text = agent.process_message(user_text_corrected)
        
        print(f"🤖 Agent responds: {agent_text}")
        
        # TTS - Convert response to speech
        tts_inputs = state["audio_processor"](text=agent_text, src_lang="eng", return_tensors="pt").to(DEVICE_AUDIO)
        audio_array_tensor = state["audio_model"].generate(**tts_inputs, tgt_lang="eng", generate_speech=True)[0]
        audio_array = audio_array_tensor.cpu().numpy().squeeze()
        sample_rate_out = state["audio_model"].config.sampling_rate or 16000
        
        wav_io = io.BytesIO()
        scipy.io.wavfile.write(wav_io, sample_rate_out, audio_array)
        wav_bytes = wav_io.getvalue()
        audio_base64 = base64.b64encode(wav_bytes).decode('utf-8')
        
        return jsonify({
            "user_transcription": user_text_corrected,  # Return corrected text
            "agent_text": agent_text,
            "audio_base64": audio_base64,
            "status": "active"
        })
        
    except Exception as e:
        print(f"Voice call error: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/voice_ask', methods=['POST'])
def voice_ask():
    if state["audio_model"] is None:
        return jsonify({"error": "Audio model not loaded."}), 500

    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files['audio']
    temp_filename = f"temp_in_{int(time.time())}.wav"
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
    
    try:
        audio_file.save(temp_path)
        waveform, sample_rate = torchaudio.load(temp_path)
        
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)

    except Exception as e:
        print(f"Error loading audio: {e}")
        return jsonify({"error": "Failed to process audio file"}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # ASR - Transcription
    inputs = state["audio_processor"](audio=waveform, return_tensors="pt", sampling_rate=16000).to(DEVICE_AUDIO)
    output_tokens = state["audio_model"].generate(**inputs, tgt_lang="eng", generate_speech=False)
    
    if hasattr(output_tokens, "sequences"):
        output_tokens = output_tokens.sequences

    def flatten_tokens(tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.cpu().tolist()
        if isinstance(tokens, list):
            if not tokens:
                return []
            if isinstance(tokens[0], list):
                return flatten_tokens(tokens[0])
            return tokens
        return [tokens]

    try:
        final_ids = flatten_tokens(output_tokens)
        transcribed_text = state["audio_processor"].tokenizer.decode(final_ids, skip_special_tokens=True)
        
        # Apply ASR correction for policy names
        from asr_correction import correct_asr_transcription
        transcribed_text = correct_asr_transcription(transcribed_text)
        
    except Exception as e:
        print(f"Decoding Error: {e}")
        return jsonify({"error": f"Transcription decoding failed: {str(e)}"}), 500
    
    print(f"🗣️ User said: {transcribed_text}")

    # RAG Retrieval
    kg_context = query_kg_search(transcribed_text)
    rag_hits = hybrid_retrieve(transcribed_text)
    
    rag_context = ""
    for hit in rag_hits:
        if hit["score"] > RETRIEVAL_SCORE_THRESHOLD:
            doc = state["docs"][hit["corpus_id"]]
            rag_context += f"[{doc.get('source', '')}] {doc.get('text', '')[:800]}\n\n"

    # Add user context if logged in
    user_context = ""
    if 'user_id' in session:
        policies = database.get_user_policies(session['user_id'])
        policy_list = ", ".join([f"{p['policy_name']}" for p in policies])
        user_context = f"\n\nUser: {session['full_name']}\nPolicies: {policy_list}\n"

    system_prompt = (
        "You are a helpful LIC Assistant. Keep answers concise for speech.\n"
        + user_context +
        "Context:\n" + rag_context[:2000] + "\n\nKG:\n" + kg_context[:800]
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": transcribed_text}
    ]
    
    input_text = state["tokenizer"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    llm_inputs = state["tokenizer"](input_text, return_tensors="pt").to(DEVICE_LLM)
    
    # Generate text response
    generated_ids = state["model"].generate(
        llm_inputs.input_ids,
        attention_mask=llm_inputs.attention_mask,
        max_new_tokens=256,
        temperature=0.3,
        do_sample=True
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(llm_inputs.input_ids, generated_ids)
    ]
    response_text = state["tokenizer"].batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"🤖 Bot replied: {response_text}")

    # TTS - Generate audio response
    tts_inputs = state["audio_processor"](text=response_text, src_lang="eng", return_tensors="pt").to(DEVICE_AUDIO)
    audio_array_tensor = state["audio_model"].generate(**tts_inputs, tgt_lang="eng", generate_speech=True)[0]
    
    audio_array = audio_array_tensor.cpu().numpy().squeeze()
    sample_rate_out = state["audio_model"].config.sampling_rate or 16000
    
    wav_io = io.BytesIO()
    scipy.io.wavfile.write(wav_io, sample_rate_out, audio_array)
    wav_bytes = wav_io.getvalue()
    audio_base64 = base64.b64encode(wav_bytes).decode('utf-8')

    return jsonify({
        "user_transcription": transcribed_text,
        "bot_response": response_text,
        "audio_base64": audio_base64
    })

@app.route('/clear', methods=['POST'])
def clear_data():
    for f in [INDEX_PATH, KG_PATH, EMBEDDINGS_CACHE_PATH, FAISS_INDEX_PATH]:
        if os.path.exists(f):
            os.remove(f)
    state["docs"] = []
    state["doc_embeddings"] = None
    state["faiss_index"] = None
    return jsonify({"message": "Cleared"})

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    database.init_db()
    database.insert_dummy_data()
    load_models()
    load_data()
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

