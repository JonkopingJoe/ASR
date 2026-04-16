#!/bin/bash
set -e

echo "=== Edge ASR — Raspberry Pi Setup ==="

# System dependencies
echo ">> Installing system packages..."
sudo apt update -qq
sudo apt install -y libportaudio2 python3-venv python3-pip

# Virtual environment
echo ">> Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Python dependencies
echo ">> Installing Python packages..."
pip install --upgrade pip -q
pip install -r requirements.txt

# Pre-download Whisper models (avoids delay on first benchmark run)
echo ">> Pre-downloading Whisper models..."
python3 - <<'EOF'
from huggingface_hub import snapshot_download
for model in ["Systran/faster-whisper-tiny.en", "Systran/faster-whisper-base.en"]:
    print(f"  Downloading {model}...")
    snapshot_download(model)
    print(f"  Done.")
EOF

echo ""
echo "=== Setup complete ==="
echo "Activate environment:  source .venv/bin/activate"
echo "Quick benchmark:       python benchmark.py --quick"
echo "Live transcription:    python benchmark.py --quick --live"
