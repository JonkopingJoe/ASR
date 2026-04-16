"""
Edge ASR — Laptop Performance Benchmark
========================================
Measures inference latency, RAM, CPU load, and power draw for faster-whisper
across multiple model/compute configurations, then extrapolates to target SoCs.

Usage:
    python benchmark.py                    # full benchmark suite
    python benchmark.py --quick            # tiny.en INT8 only
    python benchmark.py --audio my.wav     # use your own audio file
    python benchmark.py --live             # live mic transcription test
"""

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
import scipy.io.wavfile as wav

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

# Whisper Tiny requires approximately this many GOPS per second of audio
# (used to back-calculate effective laptop throughput)
WHISPER_TINY_GOPS_PER_AUDIO_SEC = 1.0

# Target SoC reference specs for extrapolation
SOC_SPECS = {
    "ESP32-S3": {
        "int8_gops":       0.032,
        "ram_mb":          8.0,
        "tdp_w":           0.045,
        "notes":           "LX7 @ 240 MHz, 8 MB PSRAM, no dedicated ML accel"
    },
    "RP2350 (CPU only)": {
        "int8_gops":       0.005,
        "ram_mb":          8.0,
        "tdp_w":           0.030,
        "notes":           "Cortex-M33 @ 150 MHz, needs external PSRAM"
    },
    "RP2350 + Coral": {
        "int8_gops":       4.0,
        "ram_mb":          8.0,
        "tdp_w":           0.650,
        "notes":           "Edge TPU path only; ops not on TPU fall back to M33"
    },
    "MAX78000 (CNN)": {
        "int8_gops":       0.442,
        "ram_mb":          0.512,
        "tdp_w":           0.005,
        "notes":           "CNN accelerator only — Whisper attention does NOT map"
    },
}

# Benchmark configurations: (model_name, compute_type)
FULL_CONFIGS = [
    ("tiny.en",  "int8"),
    ("tiny.en",  "float32"),
    ("base.en",  "int8"),
]

QUICK_CONFIGS = [
    ("tiny.en",  "int8"),
]

RESULTS_FILE = Path("benchmark_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InferenceResult:
    model:             str
    compute_type:      str
    audio_duration_s:  float
    inference_time_s:  float
    rtf:               float
    peak_ram_mb:       float
    avg_ram_mb:        float
    avg_cpu_pct:       float
    peak_cpu_pct:      float
    tracemalloc_peak_mb: float
    transcript:        str
    laptop_gops:       float  # back-calculated effective throughput

@dataclass
class SystemInfo:
    platform:       str
    processor:      str
    cpu_physical:   int
    cpu_logical:    int
    total_ram_gb:   float
    python_version: str
    package_versions: dict = field(default_factory=dict)

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def banner(text: str):
    width = 62
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)

def section(text: str):
    print(f"\n── {text} {'─' * max(0, 56 - len(text))}")

def check_import(name: str) -> Optional[str]:
    try:
        import importlib
        m = importlib.import_module(name)
        return getattr(m, "__version__", "installed")
    except ImportError:
        return None

def get_system_info() -> SystemInfo:
    versions = {}
    for pkg in ["faster_whisper", "psutil", "numpy", "scipy", "sounddevice"]:
        v = check_import(pkg)
        versions[pkg] = v if v else "NOT INSTALLED"

    return SystemInfo(
        platform=f"{platform.system()} {platform.release()}",
        processor=platform.processor() or platform.machine(),
        cpu_physical=psutil.cpu_count(logical=False),
        cpu_logical=psutil.cpu_count(logical=True),
        total_ram_gb=psutil.virtual_memory().total / 1024**3,
        python_version=platform.python_version(),
        package_versions=versions,
    )

def generate_test_audio(path: Path, duration_s: int = 15) -> Path:
    """Generate a sine-wave sweep as a stand-in test signal if no audio file exists."""
    if path.exists():
        return path
    print(f"  Generating synthetic test audio ({duration_s}s) → {path}")
    sr = 16000
    t = np.linspace(0, duration_s, sr * duration_s)
    # Frequency sweep 200 Hz → 3000 Hz — exercises more of the audio range than a pure tone
    freq = np.linspace(200, 3000, len(t))
    audio = (np.sin(2 * np.pi * np.cumsum(freq) / sr) * 32767 * 0.6).astype(np.int16)
    wav.write(str(path), sr, audio)
    print("  ⚠  Synthetic audio produces no meaningful transcript — WER cannot be assessed.")
    print("     Supply a real speech file with --audio for accurate WER testing.\n")
    return path

def record_from_mic(path: Path, duration_s: int = 15) -> Path:
    try:
        import sounddevice as sd
    except ImportError:
        print("  sounddevice not installed — skipping mic recording.")
        return path
    print(f"  Recording {duration_s}s from microphone → {path}")
    print("  Speak clearly. Recording starts NOW.")
    sr = 16000
    audio = sd.rec(int(duration_s * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    wav.write(str(path), sr, audio)
    print("  Recording complete.\n")
    return path

def get_audio_duration(path: Path) -> float:
    sr, data = wav.read(str(path))
    return len(data) / sr

# ─────────────────────────────────────────────────────────────────────────────
# Power measurement
# ─────────────────────────────────────────────────────────────────────────────

def measure_power_watts() -> Optional[float]:
    """
    Best-effort platform power reading.
    Returns package power in watts, or None if unavailable.
    """
    system = platform.system()

    # ── Linux: Intel RAPL via sysfs ──────────────────────────────────────────
    if system == "Linux":
        rapl_base = Path("/sys/class/powercap/intel-rapl")
        package_path = rapl_base / "intel-rapl:0" / "energy_uj"
        if package_path.exists():
            try:
                e1 = int(package_path.read_text())
                time.sleep(1.0)
                e2 = int(package_path.read_text())
                return (e2 - e1) / 1_000_000  # µJ → W over 1 second
            except PermissionError:
                print("  ⚠  RAPL readable but permission denied.")
                print("     Run: sudo chmod -R a+r /sys/class/powercap/intel-rapl")

        # AMD: try hwmon
        hwmon_base = Path("/sys/class/hwmon")
        if hwmon_base.exists():
            for dev in hwmon_base.iterdir():
                name_file = dev / "name"
                if name_file.exists() and "k10temp" in name_file.read_text():
                    power_file = dev / "power1_input"
                    if power_file.exists():
                        try:
                            return int(power_file.read_text()) / 1_000_000  # µW → W
                        except Exception:
                            pass

    # ── macOS: powermetrics ──────────────────────────────────────────────────
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["sudo", "powermetrics", "--samplers", "cpu_power",
                 "-i", "1000", "-n", "2", "--format", "plist"],
                timeout=8, stderr=subprocess.DEVNULL
            )
            # crude parse — look for "Package Power" value in plist output
            for line in out.decode().split("\n"):
                if "Package Power" in line:
                    val = float("".join(c for c in line if c.isdigit() or c == "."))
                    return val
        except Exception:
            pass

    # ── Windows: psutil battery discharge rate (estimate only) ───────────────
    elif system == "Windows":
        battery = psutil.sensors_battery()
        if battery and not battery.power_plugged:
            # discharge rate is not directly available via psutil on Windows
            # but we can note that the machine is on battery
            pass

    return None

# ─────────────────────────────────────────────────────────────────────────────
# Monitor thread
# ─────────────────────────────────────────────────────────────────────────────

class ResourceMonitor:
    def __init__(self):
        self.cpu_samples  = []
        self.ram_samples  = []
        self._stop        = threading.Event()
        self._proc        = psutil.Process()
        self._thread      = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    def _run(self):
        while not self._stop.is_set():
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
            self.ram_samples.append(self._proc.memory_info().rss / 1024**2)
            time.sleep(0.1)

    @property
    def avg_cpu(self):  return float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0
    @property
    def peak_cpu(self): return float(np.max(self.cpu_samples))  if self.cpu_samples else 0.0
    @property
    def avg_ram(self):  return float(np.mean(self.ram_samples)) if self.ram_samples else 0.0
    @property
    def peak_ram(self): return float(np.max(self.ram_samples))  if self.ram_samples else 0.0

# ─────────────────────────────────────────────────────────────────────────────
# Core benchmark
# ─────────────────────────────────────────────────────────────────────────────

def run_single_benchmark(
    model_name: str,
    compute_type: str,
    audio_path: Path,
    audio_duration: float,
) -> InferenceResult:
    from faster_whisper import WhisperModel

    print(f"  Loading {model_name} [{compute_type}] ...", end=" ", flush=True)
    model = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    print("done")

    # Warm-up — loads model weights into memory, avoids cold-start in timing
    print("  Warming up ...", end=" ", flush=True)
    list(model.transcribe(str(audio_path), beam_size=1))
    print("done")

    # Timed + monitored run
    print("  Profiling ...", end=" ", flush=True)
    monitor = ResourceMonitor()
    tracemalloc.start()

    monitor.start()
    t0 = time.perf_counter()

    segments, _ = model.transcribe(str(audio_path), beam_size=5)
    transcript = " ".join(s.text for s in segments).strip()

    elapsed = time.perf_counter() - t0
    _, tracemem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    monitor.stop()
    print("done")

    rtf = elapsed / audio_duration
    laptop_gops = (audio_duration * WHISPER_TINY_GOPS_PER_AUDIO_SEC) / elapsed

    return InferenceResult(
        model=model_name,
        compute_type=compute_type,
        audio_duration_s=round(audio_duration, 2),
        inference_time_s=round(elapsed, 3),
        rtf=round(rtf, 4),
        peak_ram_mb=round(monitor.peak_ram, 1),
        avg_ram_mb=round(monitor.avg_ram, 1),
        avg_cpu_pct=round(monitor.avg_cpu, 1),
        peak_cpu_pct=round(monitor.peak_cpu, 1),
        tracemalloc_peak_mb=round(tracemem_peak / 1024**2, 2),
        transcript=transcript[:120],
        laptop_gops=round(laptop_gops, 4),
    )

# ─────────────────────────────────────────────────────────────────────────────
# SoC extrapolation
# ─────────────────────────────────────────────────────────────────────────────

def extrapolate_to_socs(result: InferenceResult, power_w: Optional[float]) -> dict:
    rows = {}
    for soc_name, spec in SOC_SPECS.items():
        slowdown  = result.laptop_gops / spec["int8_gops"]
        est_rtf   = result.rtf * slowdown
        est_time  = result.inference_time_s * slowdown
        fits_ram  = result.peak_ram_mb <= spec["ram_mb"]

        energy_laptop = (power_w * result.inference_time_s) if power_w else None
        energy_soc    = spec["tdp_w"] * est_time

        rows[soc_name] = {
            "slowdown_factor": round(slowdown, 1),
            "estimated_rtf":   round(est_rtf, 2),
            "estimated_time_s": round(est_time, 1),
            "fits_ram":        fits_ram,
            "ram_headroom_mb": round(spec["ram_mb"] - result.peak_ram_mb, 1),
            "energy_soc_j":    round(energy_soc, 3),
            "energy_laptop_j": round(energy_laptop, 3) if energy_laptop else "N/A",
            "realtime_capable": est_rtf < 1.0,
            "notes":           spec["notes"],
        }
    return rows

# ─────────────────────────────────────────────────────────────────────────────
# Live mic test
# ─────────────────────────────────────────────────────────────────────────────

def run_live_test():
    try:
        import sounddevice as sd
        from faster_whisper import WhisperModel
    except ImportError as e:
        print(f"  Missing dependency: {e}")
        return

    banner("Live Microphone Test — tiny.en INT8")
    print("  Speak after each prompt. Press Ctrl+C to stop.\n")

    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    SAMPLE_RATE  = 16000
    CHUNK_S      = 4
    audio_queue  = queue.Queue()

    def callback(indata, frames, t, status):
        if status:
            print(f"  [audio] {status}")
        audio_queue.put(indata.copy())

    def transcribe_loop():
        buf = np.array([], dtype=np.float32)
        chunk_len = SAMPLE_RATE * CHUNK_S
        while True:
            chunk = audio_queue.get()
            buf = np.append(buf, chunk.flatten())
            if len(buf) >= chunk_len:
                audio = buf[:chunk_len]
                buf   = buf[chunk_len:]
                t0 = time.perf_counter()
                segs, _ = model.transcribe(audio, beam_size=1)
                text = " ".join(s.text for s in segs).strip()
                dt = time.perf_counter() - t0
                rtf = dt / CHUNK_S
                if text:
                    status_char = "✓" if rtf < 1.0 else "✗"
                    print(f"  {status_char} [{rtf:.2f}× RT] {text}")

    t = threading.Thread(target=transcribe_loop, daemon=True)
    t.start()

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", callback=callback):
            print("  Listening... (Ctrl+C to exit)\n")
            while True:
                sd.sleep(200)
    except KeyboardInterrupt:
        print("\n  Stopped.")

# ─────────────────────────────────────────────────────────────────────────────
# Report generation
# ─────────────────────────────────────────────────────────────────────────────

def print_results(
    sys_info: SystemInfo,
    results: list[InferenceResult],
    power_w: Optional[float],
    extrapolations: dict,
):
    banner("System Information")
    print(f"  OS:         {sys_info.platform}")
    print(f"  CPU:        {sys_info.processor}")
    print(f"  Cores:      {sys_info.cpu_physical} physical / {sys_info.cpu_logical} logical")
    print(f"  RAM:        {sys_info.total_ram_gb:.1f} GB")
    print(f"  Python:     {sys_info.python_version}")
    print()
    for pkg, ver in sys_info.package_versions.items():
        status = "✓" if ver != "NOT INSTALLED" else "✗"
        print(f"  {status} {pkg:<20} {ver}")

    if power_w:
        print(f"\n  Package power (idle→inference): {power_w:.1f} W")
    else:
        print("\n  ⚠  Package power: not measurable on this platform/config")
        print("     See README section 'Power Measurement' for manual instructions.")

    banner("Inference Benchmark Results")
    col = "{:<12} {:<10} {:<10} {:<10} {:<12} {:<12} {:<10}"
    print(col.format("Model", "Compute", "Time(s)", "RTF", "Peak RAM MB",
                     "TraceMem MB", "Avg CPU%"))
    print("─" * 78)
    for r in results:
        rt_flag = "✓" if r.rtf < 1.0 else "✗"
        print(col.format(
            r.model, r.compute_type,
            f"{r.inference_time_s:.3f}",
            f"{rt_flag} {r.rtf:.3f}",
            f"{r.peak_ram_mb:.1f}",
            f"{r.tracemalloc_peak_mb:.1f}",
            f"{r.avg_cpu_pct:.1f}",
        ))

    print(f"\n  ✓ = RTF < 1.0 (faster than real-time)  ✗ = RTF ≥ 1.0")
    print(f"  Audio duration used: {results[0].audio_duration_s:.1f}s")

    banner("SoC Extrapolation — tiny.en INT8")
    ref = next((r for r in results
                if r.model == "tiny.en" and r.compute_type == "int8"), results[0])
    print(f"  Reference: {ref.model} [{ref.compute_type}]  "
          f"Laptop GOPS: {ref.laptop_gops:.3f}  RTF: {ref.rtf:.4f}\n")

    col2 = "{:<22} {:<12} {:<10} {:<12} {:<10} {:<14}"
    print(col2.format("SoC", "Est. RTF", "RT?", "Est. Time(s)", "RAM OK?", "Energy(J)"))
    print("─" * 82)
    for soc, data in extrapolations.items():
        rt     = "✓ Yes" if data["realtime_capable"] else "✗ No"
        ram_ok = "✓ fits" if data["fits_ram"] else f"✗ -{abs(data['ram_headroom_mb']):.0f}MB"
        print(col2.format(
            soc,
            f"{data['estimated_rtf']:.2f}",
            rt,
            f"{data['estimated_time_s']:.1f}",
            ram_ok,
            f"{data['energy_soc_j']:.3f}",
        ))

    print("\n  ⚠  These are optimistic estimates. Real hardware is typically 1.5–2× slower")
    print("     due to memory bandwidth bottlenecks and cache size differences.")
    print("     MAX78000 extrapolation is invalid — Whisper attention won't run on its CNN engine.")

    banner("Hardware Decision Guide")
    ref_rtf = ref.rtf
    if ref_rtf < 0.05:
        print("  Laptop RTF < 0.05 → ESP32-S3 is a viable primary ASR chip.")
    elif ref_rtf < 0.15:
        print("  Laptop RTF 0.05–0.15 → ESP32-S3 borderline; RP2350+Coral is safer.")
    else:
        print("  Laptop RTF > 0.15 → RP2350+Coral strongly recommended.")

    ram_ok_esp = ref.peak_ram_mb <= SOC_SPECS["ESP32-S3"]["ram_mb"]
    if not ram_ok_esp:
        overage = ref.peak_ram_mb - SOC_SPECS["ESP32-S3"]["ram_mb"]
        print(f"\n  ⚠  Peak RAM ({ref.peak_ram_mb:.1f} MB) exceeds ESP32-S3 limit (8 MB) by {overage:.1f} MB.")
        print("     Consider: further INT8 quantisation, pruning, or moving to base.en → tiny.")

def save_results(sys_info, results, power_w, extrapolations, path: Path):
    data = {
        "timestamp":      time.strftime("%Y-%m-%dT%H:%M:%S"),
        "system":         asdict(sys_info),
        "power_w":        power_w,
        "benchmarks":     [asdict(r) for r in results],
        "extrapolations": extrapolations,
    }
    path.write_text(json.dumps(data, indent=2))
    print(f"\n  Results saved → {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Edge ASR Laptop Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--quick",  action="store_true",
                        help="Run only tiny.en INT8 (faster)")
    parser.add_argument("--audio",  type=Path, default=None,
                        help="Path to a .wav audio file to use")
    parser.add_argument("--record", action="store_true",
                        help="Record a 15s clip from microphone as test audio")
    parser.add_argument("--live",   action="store_true",
                        help="Run live mic transcription demo after benchmark")
    parser.add_argument("--no-power", action="store_true",
                        help="Skip power measurement attempt")
    args = parser.parse_args()

    banner("Edge ASR — Laptop Benchmark Suite")

    # ── Dependency check ─────────────────────────────────────────────────────
    section("Checking dependencies")
    missing = []
    for pkg in ["faster_whisper", "psutil", "numpy", "scipy"]:
        if check_import(pkg) is None:
            missing.append(pkg.replace("_", "-"))
    if missing:
        print(f"  ✗ Missing packages: {', '.join(missing)}")
        print(f"  Run: pip install {' '.join(missing)}")
        sys.exit(1)
    print("  All required packages present.")

    # ── System info ──────────────────────────────────────────────────────────
    section("Collecting system info")
    sys_info = get_system_info()

    # ── Audio file ───────────────────────────────────────────────────────────
    section("Preparing test audio")
    audio_dir = Path("audio")
    audio_dir.mkdir(exist_ok=True)

    if args.audio:
        audio_path = args.audio
        if not audio_path.exists():
            print(f"  ✗ File not found: {audio_path}")
            sys.exit(1)
        print(f"  Using supplied file: {audio_path}")
    elif args.record:
        audio_path = audio_dir / "mic_recording.wav"
        record_from_mic(audio_path, duration_s=15)
    else:
        audio_path = audio_dir / "test_synthetic.wav"
        generate_test_audio(audio_path, duration_s=15)

    audio_duration = get_audio_duration(audio_path)
    print(f"  Audio duration: {audio_duration:.2f}s")

    # ── Power baseline ───────────────────────────────────────────────────────
    power_w = None
    if not args.no_power:
        section("Measuring package power")
        print("  Attempting platform power read (1s sample) ...", end=" ", flush=True)
        power_w = measure_power_watts()
        if power_w:
            print(f"{power_w:.1f} W")
        else:
            print("unavailable")

    # ── Inference benchmarks ─────────────────────────────────────────────────
    configs = QUICK_CONFIGS if args.quick else FULL_CONFIGS
    results = []

    for model_name, compute_type in configs:
        section(f"Benchmarking {model_name} [{compute_type}]")
        try:
            result = run_single_benchmark(
                model_name, compute_type, audio_path, audio_duration
            )
            results.append(result)
            print(f"  RTF: {result.rtf:.4f}  Peak RAM: {result.peak_ram_mb:.1f} MB  "
                  f"GOPS: {result.laptop_gops:.3f}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    if not results:
        print("\n  No benchmarks completed successfully.")
        sys.exit(1)

    # ── Extrapolation ────────────────────────────────────────────────────────
    ref = next((r for r in results
                if r.model == "tiny.en" and r.compute_type == "int8"), results[0])
    extrapolations = extrapolate_to_socs(ref, power_w)

    # ── Report ───────────────────────────────────────────────────────────────
    print_results(sys_info, results, power_w, extrapolations)
    save_results(sys_info, results, power_w, extrapolations, RESULTS_FILE)

    # ── Optional live test ───────────────────────────────────────────────────
    if args.live:
        run_live_test()

if __name__ == "__main__":
    main()