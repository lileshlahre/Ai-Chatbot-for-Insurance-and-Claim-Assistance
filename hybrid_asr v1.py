# Hybrid ASR System: Whisper Medium v3 + SeamlessM4T Medium
# With confidence scoring, merging, and LLM cleanup

import torch
import torchaudio
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from typing import Dict, Tuple, Optional
import re

class HybridASR:
    """
    Hybrid ASR combining Whisper Medium v3 (primary) + SeamlessM4T (fallback)
    with intelligent confidence scoring and LLM cleanup.
    """
    
    def __init__(self, device="cuda", use_whisper=True, use_m4t=True):
        self.device = device
        self.use_whisper = use_whisper
        self.use_m4t = use_m4t
        
        self.whisper_pipeline = None
        self.m4t_processor = None
        self.m4t_model = None
        
        print("🔄 Initializing Hybrid ASR System...")
        
        if self.use_whisper:
            self._load_whisper()
        
        if self.use_m4t:
            self._load_m4t()
        
        print("✅ Hybrid ASR Ready")
    
    def _load_whisper(self):
        """Load Whisper Medium v3 with optimizations"""
        try:
            print("⏳ Loading Whisper Medium v3...")
            
            model_id = "openai/whisper-medium"
            
            # Use float16 for CUDA, float32 for CPU
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            model.to(self.device)
            
            processor = AutoProcessor.from_pretrained(model_id)
            
            self.whisper_pipeline = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                max_new_tokens=256,
                chunk_length_s=30,
                batch_size=16,
                return_timestamps=False,
                torch_dtype=torch_dtype,
                device=self.device,
            )
            
            print("✅ Whisper Medium v3 loaded")
        except Exception as e:
            print(f"❌ Whisper loading failed: {e}")
            self.use_whisper = False
    
    def _load_m4t(self):
        """Load SeamlessM4T Medium (already loaded in main app)"""
        # M4T is already loaded in global state, we'll use it from there
        print("✅ Using existing SeamlessM4T model")
    
    def transcribe_hybrid(
        self, 
        audio_path: str = None,
        waveform: torch.Tensor = None,
        sample_rate: int = 16000,
        m4t_processor = None,
        m4t_model = None,
        device_audio = "cuda"
    ) -> Dict:
        """
        Hybrid transcription using both models with confidence scoring.
        
        Args:
            audio_path: Path to audio file (if provided)
            waveform: Audio tensor (if provided)  
            sample_rate: Sample rate of audio
            m4t_processor: M4T processor from global state
            m4t_model: M4T model from global state
            device_audio: Device for M4T
        
        Returns:
            Dict with 'text', 'confidence', 'source', 'raw_outputs'
        """
        
        results = {}
        
        # === Step 1: Run Whisper (Primary) ===
        if self.use_whisper and self.whisper_pipeline:
            whisper_output = self._transcribe_whisper(audio_path, waveform, sample_rate)
            results['whisper'] = whisper_output
        else:
            results['whisper'] = None
        
        # === Step 2: Run M4T (Fallback/Merger) ===
        if self.use_m4t and m4t_processor and m4t_model:
            m4t_output = self._transcribe_m4t(
                waveform, sample_rate, m4t_processor, m4t_model, device_audio
            )
            results['m4t'] = m4t_output
        else:
            results['m4t'] = None
        
        # === Step 3: Select Best Output ===
        final_output = self._select_best_transcription(results)
        
        return final_output
        def _transcribe_whisper(
        self, 
        audio_path: str = None,
        waveform: torch.Tensor = None,
        sample_rate: int = 16000
    ) -> Dict:
        """Transcribe using Whisper with ASR correction"""
        try:
            if audio_path:
                result = self.whisper_pipeline(audio_path)
            elif waveform is not None:
                # Convert tensor to numpy
                if isinstance(waveform, torch.Tensor):
                    audio_np = waveform.squeeze().cpu().numpy()
                else:
                    audio_np = waveform
                
                result = self.whisper_pipeline({"sampling_rate": sample_rate, "raw": audio_np})
            else:
                return None
            
            text = result["text"].strip()
            
            # Apply ASR correction HERE as well
            from asr_correction import correct_asr_transcription
            corrected_text = correct_asr_transcription(text)
            
            # Calculate confidence score
            confidence = self._calculate_whisper_confidence(corrected_text)
            
            return {
                "text": corrected_text,
                "confidence": confidence,
                "language": "auto"  # Whisper auto-detects
            }
        except Exception as e:
            print(f"Whisper transcription error: {e}")
            return None
    
    def _transcribe_m4t(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        processor,
        model,
        device: str
    ) -> Dict:
        """Transcribe using SeamlessM4T - PRESERVES source language"""
        try:
            # Ensure mono
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample if needed
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=16000,
                    resampling_method='sinc_interp_hann'
                )
                waveform = resampler(waveform)
            
            # Prepare inputs
            inputs = processor(
                audio=waveform,
                return_tensors="pt",
                sampling_rate=16000,
                padding=True
            ).to(device)
            
            # CRITICAL FIX: Try multiple target languages to preserve policy names
            # First try Hindi (most common for LIC), then English
            text_candidates = []
            
            for tgt_lang in ["hin", "eng"]:
                try:
                    # Generate
                    output_tokens = model.generate(
                        **inputs,
                        tgt_lang=tgt_lang,
                        generate_speech=False,
                        num_beams=5,  # Higher beams for accuracy
                        max_new_tokens=256
                    )
                    
                    if hasattr(output_tokens, "sequences"):
                        output_tokens = output_tokens.sequences
                    
                    # Decode
                    text = processor.tokenizer.decode(
                        output_tokens[0] if len(output_tokens.shape) > 1 else output_tokens,
                        skip_special_tokens=True
                    ).strip()
                    
                    text_candidates.append((text, tgt_lang))
                except:
                    continue
            
            # Select best candidate based on policy name preservation
            best_text = ""
            best_lang = "eng"
            
            if text_candidates:
                # Prefer the one that contains policy-related keywords
                policy_keywords = ["bima", "jeevan", "ratna", "azad", "anand", "umang", "lakshya", "amrit"]
                
                for text, lang in text_candidates:
                    text_lower = text.lower()
                    if any(kw in text_lower for kw in policy_keywords):
                        best_text = text
                        best_lang = lang
                        print(f"✓ M4T preserved policy name with lang={lang}: {text}")
                        break
                
                # If no policy keywords found, use English version
                if not best_text:
                    best_text = text_candidates[-1][0]  # Use English
                    best_lang = text_candidates[-1][1]
            
            # Apply ASR correction HERE to fix misheard policy names
            from asr_correction import correct_asr_transcription
            corrected_text = correct_asr_transcription(best_text)
            
            # Calculate confidence
            confidence = self._calculate_m4t_confidence(corrected_text)
            
            return {
                "text": corrected_text,
                "confidence": confidence,
                "language": best_lang
            }
        except Exception as e:
            print(f"M4T transcription error: {e}")
            return None
    
    def _calculate_whisper_confidence(self, text: str) -> float:
        """
        Estimate Whisper confidence based on text quality heuristics.
        Returns score 0.0-1.0
        """
        if not text or len(text) < 3:
            return 0.1
        
        score = 0.7  # Base score for Whisper
        
        # Boost for well-formed sentences
        if text[0].isupper():
            score += 0.05
        if text.endswith('.') or text.endswith('?') or text.endswith('!'):
            score += 0.05
        
        # Boost for reasonable word count
        words = text.split()
        if 3 <= len(words) <= 50:
            score += 0.1
        
        # Penalize for excessive special characters
        special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text)
        if special_char_ratio > 0.3:
            score -= 0.2
        
        # Penalize for repeated characters (hallucination sign)
        if re.search(r'(\w)\1{3,}', text):
            score -= 0.3
        
        return max(0.0, min(1.0, score))
    
    def _calculate_m4t_confidence(self, text: str) -> float:
        """
        Estimate M4T confidence.
        M4T is generally less confident than Whisper for English/Hindi.
        """
        if not text or len(text) < 3:
            return 0.1
        
        score = 0.5  # Base score for M4T (lower than Whisper)
        
        # Similar heuristics but more conservative
        if text[0].isupper() and text[-1] in '.?!':
            score += 0.1
        
        words = text.split()
        if 3 <= len(words) <= 40:
            score += 0.15
        
        # M4T sometimes produces cleaner output for certain languages
        # Check for fluent structure
        if len(words) >= 4 and not re.search(r'[^\w\s\.\,\?\!]', text):
            score += 0.1
        
        return max(0.0, min(1.0, score))
    
    def _select_best_transcription(self, results: Dict) -> Dict:
        """
        Intelligently select the best transcription from Whisper and M4T.
        
        Selection logic:
        1. If Whisper confidence > 0.7 → Use Whisper
        2. If M4T confidence > Whisper confidence by 0.2 → Use M4T
        3. If both low confidence → Use Whisper (safer default)
        4. Merge if both similar confidence
        """
        whisper = results.get('whisper')
        m4t = results.get('m4t')
        
        # Only Whisper available
        if whisper and not m4t:
            return {
                "text": whisper['text'],
                "confidence": whisper['confidence'],
                "source": "whisper",
                "raw_outputs": results
            }
        
        # Only M4T available
        if m4t and not whisper:
            return {
                "text": m4t['text'],
                "confidence": m4t['confidence'],
                "source": "m4t",
                "raw_outputs": results
            }
        
        # Both available - intelligent selection
        if whisper and m4t:
            w_conf = whisper['confidence']
            m_conf = m4t['confidence']
            
            # Rule 1: Whisper is very confident
            if w_conf > 0.75:
                return {
                    "text": whisper['text'],
                    "confidence": w_conf,
                    "source": "whisper_high_conf",
                    "raw_outputs": results
                }
            
            # Rule 2: M4T significantly more confident
            if m_conf > w_conf + 0.2:
                return {
                    "text": m4t['text'],
                    "confidence": m_conf,
                    "source": "m4t_higher_conf",
                    "raw_outputs": results
                }
            
            # Rule 3: Similar confidence - prefer Whisper for English/Hindi
            if abs(w_conf - m_conf) < 0.15:
                # Use Whisper as default for Indian languages
                return {
                    "text": whisper['text'],
                    "confidence": w_conf,
                    "source": "whisper_default",
                    "raw_outputs": results
                }
            
            # Rule 4: Otherwise use higher confidence
            if w_conf >= m_conf:
                return {
                    "text": whisper['text'],
                    "confidence": w_conf,
                    "source": "whisper",
                    "raw_outputs": results
                }
            else:
                return {
                    "text": m4t['text'],
                    "confidence": m_conf,
                    "source": "m4t",
                    "raw_outputs": results
                }
        
        # Fallback
        return {
            "text": "",
            "confidence": 0.0,
            "source": "none",
            "raw_outputs": results
        }

def cleanup_transcription_with_llm(
    transcribed_text: str,
    llm_model,
    llm_tokenizer,
    device: str = "cuda"
) -> str:
    """
    Use LLM to clean up transcription errors.
    
    This is the final step in the hybrid pipeline - applies spelling,
    grammar, and domain-specific corrections.
    """
    if not transcribed_text or len(transcribed_text) < 3:
        return transcribed_text
    
    cleanup_prompt = f"""Fix only spelling, grammar, punctuation, and insurance terms in this transcription.
Do NOT change the meaning. Preserve all numbers exactly.
Keep the same language and tone.

Transcription: {transcribed_text}

Corrected:"""
    
    try:
        messages = [
            {"role": "system", "content": "You are a transcription cleanup assistant. Fix errors without changing meaning."},
            {"role": "user", "content": cleanup_prompt}
        ]
        
        input_text = llm_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = llm_tokenizer(input_text, return_tensors="pt").to(device)
        
        outputs = llm_model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=150,
            temperature=0.1,  # Low temperature for conservative corrections
            do_sample=True
        )
        
        # Extract only the new generated part
        generated_ids = outputs[0][len(inputs.input_ids[0]):]
        cleaned_text = llm_tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        # Safety check - if LLM output is too different, return original
        if len(cleaned_text) < len(transcribed_text) * 0.5:
            return transcribed_text
        
        print(f"🧹 LLM Cleanup: '{transcribed_text}' → '{cleaned_text}'")
        return cleaned_text
        
    except Exception as e:
        print(f"LLM cleanup error: {e}, using original")
        return transcribed_text
