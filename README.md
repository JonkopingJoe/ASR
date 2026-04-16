# Edge ASR — Laptop Benchmark

Measures faster-whisper inference performance on your laptop and extrapolates
results to your target SoCs (ESP32-S3, RP2350, RP2350+Coral, MAX78000).

---

## Quick Start

```bash
# 1. Clone / copy this folder, then cd into it
cd edge_asr_benchmark

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the benchmark
python benchmark.py --quick        # fast: tiny.en INT8 only
python benchmark.py                # full: 3 model/compute configurations
```

Results are printed to the terminal and saved to `benchmark_results.json`.

---

## Flags

| Flag | Description |
|---|---|
| `--quick` | Run only tiny.en INT8 (1–2 min) |
| `--audio path/to/file.wav` | Use your own speech audio file |
| `--record` | Record 15s from microphone as test audio |
| `--live` | Run live mic transcription demo after benchmark |
| `--no-power` | Skip power measurement attempt |

### Example: benchmark with your own audio

```bash
python benchmark.py --audio ~/my_speech.wav
```

Supplying real speech audio is strongly recommended — the synthetic test signal
(sine sweep) produces no meaningful transcript and cannot be used for WER testing.

### Example: record audio then benchmark

```bash
python benchmark.py --record        # records 15s from mic, then benchmarks
```

### Example: quick check + live demo

```bash
python benchmark.py --quick --live
```

---

## Interpreting Results

### RTF (Real-Time Factor)

RTF = inference_time / audio_duration

- **RTF < 1.0** — model runs faster than real-time ✓
- **RTF > 1.0** — model is too slow for live transcription ✗

Target for edge deployment: RTF < 0.5 on laptop (leaves margin for slower SoC).

### SoC Extrapolation Table

The extrapolation applies a compute scaling factor based on INT8 GOPS ratios.
Treat results as **optimistic lower bounds** — add a 1.5–2× safety margin for:
- Memory bandwidth bottlenecks (embedded SoCs stall on RAM access more than
  laptop CPUs with large L2/L3 caches)
- Thermal throttling under sustained inference
- Model ops that don't map to the hardware accelerator (especially Coral Edge TPU)

### RAM Column

Peak RAM during inference is compared against each SoC's available PSRAM.
- ESP32-S3: 8 MB PSRAM (hard limit)
- RP2350 + Coral: ~8 MB (depends on external PSRAM chip on your PCB)
- MAX78000: 512 KB SRAM — Whisper will not fit; use for VAD/KWS front-end only

### Hardware Decision Guide

| Laptop RTF (tiny.en INT8) | Recommendation |
|---|---|
| < 0.05 | ESP32-S3 is viable |
| 0.05 – 0.15 | ESP32-S3 borderline; RP2350+Coral is safer |
| > 0.15 | RP2350+Coral strongly recommended |

---

## Power Measurement

The script attempts automatic power reading. If it reports "unavailable":

### Linux (Intel CPU)
```bash
# Grant read access to RAPL energy counters
sudo chmod -R a+r /sys/class/powercap/intel-rapl
python benchmark.py
```

Or use an external tool alongside the benchmark:
```bash
# Terminal 1: run benchmark
python benchmark.py

# Terminal 2: watch power
sudo powerstat -d 0 -R 1 60
# or
sudo turbostat --interval 1
```

### Linux (AMD CPU)
```bash
# Install and run alongside benchmark
sudo apt install s-tui
s-tui                # shows power, temperature, frequency in real-time
```

### macOS
```bash
# Run in parallel with benchmark
sudo powermetrics --samplers cpu_power -i 1000 -n 30
```
Look for "Package Power" in the output.

### Windows
Download **HWiNFO64** (free): https://www.hwinfo.com/download/
- Run in Sensors-only mode
- Look for "CPU Package Power" row
- Record the value during benchmark run

---

## WER Testing (Optional but Recommended)

For a proper Word Error Rate benchmark, you need ground-truth transcripts.

### Using LibriSpeech test-clean (standard benchmark corpus)
```bash
# Download a small subset (requires ~1 GB free)
pip install datasets
python - <<'EOF'
from datasets import load_dataset
ds = load_dataset("librispeech_asr", "clean", split="test[:20]", trust_remote_code=True)
ds.save_to_disk("librispeech_sample")
print("Downloaded 20 samples.")
EOF
```

Then modify the benchmark to iterate over the dataset and compute WER:
```bash
pip install jiwer
python - <<'EOF'
from faster_whisper import WhisperModel
from datasets import load_from_disk
from jiwer import wer

ds = load_from_disk("librispeech_sample")
model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

hypotheses, references = [], []
for sample in ds:
    audio = sample["audio"]["array"].astype("float32")
    segs, _ = model.transcribe(audio, beam_size=5)
    hypotheses.append(" ".join(s.text for s in segs).strip().lower())
    references.append(sample["text"].lower())

print(f"WER: {wer(references, hypotheses)*100:.1f}%")
# Whisper Tiny.en target: ~5–8% on LibriSpeech test-clean
EOF
```

---

## Troubleshooting

**`No module named 'faster_whisper'`**
```bash
pip install faster-whisper
```

**`PortAudio not found` / sounddevice install fails (Linux)**
```bash
sudo apt install portaudio19-dev
pip install sounddevice
```

**`PortAudio not found` / sounddevice install fails (macOS)**
```bash
brew install portaudio
pip install sounddevice
```

**Model download is slow / fails**
faster-whisper downloads models from HuggingFace on first run.
To pre-download manually:
```bash
pip install huggingface-hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-tiny.en')"
```

**RAPL permission denied (Linux)**
```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl
```
This resets on reboot. To make permanent:
```bash
echo 'SUBSYSTEM=="powercap", ACTION=="add", RUN+="/bin/chmod -R a+r /sys/class/powercap"' \
    | sudo tee /etc/udev/rules.d/51-rapl.rules
```

---

## Output Files

| File | Contents |
|---|---|
| `benchmark_results.json` | Full results in machine-readable format |
| `audio/test_synthetic.wav` | Auto-generated test audio (sine sweep) |
| `audio/mic_recording.wav` | Mic recording if `--record` was used |
