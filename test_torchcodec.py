from torchcodec.decoders import AudioDecoder

decoder = AudioDecoder("test.wav")
audio = decoder.get_all_samples()
print(audio.shape)
