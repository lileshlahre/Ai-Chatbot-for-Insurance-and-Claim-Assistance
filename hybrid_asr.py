# Hybrid ASR System: Ultra-Lightweight Local Stack
# Uses Faster-Whisper to drastically reduce VRAM usage and increase speed on RTX 5050.
# Replaces the heavy transformers & M4T implementation.

import os
import numpy as np
from faster_whisper import WhisperModel
import torch

# --- IMPORT THE CORRECTION MODULE ---
from asr_correction import correct_asr_transcription

class HybridASR:
    """
    Streamlined ASR using Faster-Whisper for maximum speed and minimal VRAM usage.
    """
    
    def __init__(self, device="cuda", use_whisper=True, use_m4t=False):
        self.device = device
        print("🔄 Initializing Faster-Whisper ASR (Ultra-Lightweight Mode)...")
        
        # compute_type="float16" leverages RTX 5050 Tensor Cores for maximum speed
        compute_type = "float16" if "cuda" in self.device else "float32"
        
        try:
            # "small" model requires < 1GB VRAM and is highly accurate
            self.model = WhisperModel("small", device=self.device, compute_type=compute_type)
            print("✅ Faster-Whisper loaded successfully")
        except Exception as e:
            print(f"❌ Faster-Whisper load failed. Ensure it is installed (pip install faster-whisper). Error: {e}")
            self.model = None

    def transcribe_hybrid(self, audio_path=None, waveform=None, sample_rate=16000):
        try:
            # Check if the model exists (fixes the attribute error)
            if getattr(self, "model", None) is not None:
                
                # Faster-Whisper can take a file path OR a 1D numpy array
                audio_input = audio_path
                
                if audio_input is None and waveform is not None:
                    if isinstance(waveform, torch.Tensor):
                        # Convert PyTorch tensor to 1D numpy array
                        audio_input = waveform.squeeze().cpu().numpy()
                    else:
                        audio_input = waveform
                
                if audio_input is None:
                    print("ASR Error: No audio input provided.")
                    return {"text": "", "source": "error", "confidence": 0.0}

                # --- CRITICAL FIX: ENGLISH-ONLY CHEAT SHEET ---
                # This prevents Whisper from translating English voice into Hindi text.
                lic_cheat_sheet = "LIC, Life Insurance Corporation, Bima Ratna, Jeevan Anand, policy details, premium, claim, maturity."

                # Step 1: Attempt Auto-Detection (Without harsh repetition penalty)
                segments, info = self.model.transcribe(
                    audio_input, 
                    beam_size=5,          
                    task="transcribe",    
                    condition_on_previous_text=False, # Natural way to prevent stuttering loops
                    vad_filter=True,      
                    initial_prompt=lic_cheat_sheet 
                )
                
                # --- CRITICAL FIX: THE LANGUAGE GUARD ---
                # If Whisper hallucinates a random language on short audio clips, FORCE it to English fallback!
                if info.language not in ['en', 'hi']:
                    print(f"⚠️ ASR auto-detected '{info.language}'. Overriding and forcing fallback...")
                    segments, info = self.model.transcribe(
                        audio_input, 
                        beam_size=5,
                        language="en", # Default to English fallback to prevent gibberish translation
                        task="transcribe",    
                        condition_on_previous_text=False,
                        vad_filter=True,
                        initial_prompt=lic_cheat_sheet
                    )
                
                raw_text = " ".join([segment.text for segment in segments]).strip()
                
                # --- APPLY POST-ASR CORRECTION ---
                # Run the raw text through your custom correction script
                corrected_text = correct_asr_transcription(raw_text)
                
                return {"text": corrected_text, "source": "faster-whisper", "confidence": info.language_probability}
                
        except Exception as e:
            print(f"ASR Error: {e}")
            
        return {"text": "", "source": "error", "confidence": 0.0}


def cleanup_transcription_with_llm(transcribed_text: str, llm_model, llm_tokenizer, device: str = "cuda") -> str:
    """
    Pass-through function. 
    In the GGUF lightweight setup, offloading cleanup to the LLM is unnecessary 
    and slow because Faster-Whisper + asr_correction.py is already highly accurate.
    """
    return transcribed_text