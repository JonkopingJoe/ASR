from faster_whisper import WhisperModel
import time

# Model options: "tiny", "tiny.en", "base", "base.en", "small", "small.en"
# Compute types: "int8", "float16", "float32"
# device: "cpu" (laptop default), "cuda" if you have an NVIDIA GPU

model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

audio_file = "test.wav"  # path to your test audio

start = time.time()
segments, info = model.transcribe(audio_file, beam_size=5)
elapsed = time.time() - start

print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")
print(f"Transcription time: {elapsed:.2f}s")
print()
for segment in segments:
    print(f"[{segment.start:.2f}s → {segment.end:.2f}s]  {segment.text}")