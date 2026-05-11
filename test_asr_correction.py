from asr_correction import correct_asr_transcription

test_cases = [
    "life free",
    "tell me about life azad",
    "what is the premium for life happiness",
    "jeevan anan details",
    "bimah ratna policy",
    "life umang benefits",
    "random text about nothing"
]

print("Running ASR Correction Tests...\n")

for text in test_cases:
    corrected = correct_asr_transcription(text)
    print(f"Original: '{text}'")
    print(f"Corrected: '{corrected}'")
    print("-" * 30)
