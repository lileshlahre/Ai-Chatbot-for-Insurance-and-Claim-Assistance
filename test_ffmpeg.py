import os
os.add_dll_directory(r"C:\ffmpeg\bin")

import torchaudio
print("Available backends:", torchaudio.list_audio_backends())

# Try to set ffmpeg backend explicitly
try:
    torchaudio.set_audio_backend("ffmpeg")
    print("✅ ffmpeg backend ACTIVE:", torchaudio.get_audio_backend())
except Exception as e:
    print("⚠️ ffmpeg backend unavailable:", e)