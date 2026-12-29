import os
import uuid
import shutil
import subprocess
import threading
import tempfile
from pathlib import Path

import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="Boyardz Stem Separation API")

origins = [
    item.strip()
    for item in os.getenv("CORS_ORIGINS", "*").split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/files", StaticFiles(directory=OUTPUTS), name="files")

MODEL = "htdemucs"
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
PROCESS_TIMEOUT_SECONDS = 60 * 60

# Only one Demucs inference at a time. Do not let simultaneous jobs
# consume the small server's memory together.
BUSY = threading.Lock()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "Demucs",
        "stems": ["vocals", "drums", "bass", "other"],
        "audio_analysis": ["/analyze-beats"],
    }


def log_tail(path, limit=2500):
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except Exception:
        return ""



def _audio_onset_envelope(audio_path, sample_rate=11025, hop=256):
    """Decode mono audio and calculate a lightweight spectral-flux onset envelope."""
    command = [
        "ffmpeg", "-v", "error", "-i", str(audio_path), "-vn",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"
    ]
    try:
        decoded = subprocess.run(command, check=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=180)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Audio decoding timed out.")
    except subprocess.CalledProcessError as error:
        raise HTTPException(400, "Could not decode audio: " + error.stderr.decode(errors="replace")[-500:])

    audio = np.frombuffer(decoded.stdout, dtype=np.float32)
    if audio.size < sample_rate * 5:
        raise HTTPException(400, "Audio must be at least 5 seconds long.")

    # Windowed FFT frames. This is intentionally lightweight and does not load a
    # neural model, so it can run alongside the existing service on small RAM.
    frame = 2048
    if audio.size < frame:
        raise HTTPException(400, "Audio is too short for beat analysis.")
    starts = np.arange(0, audio.size - frame, hop, dtype=np.int64)
    window = np.hanning(frame).astype(np.float32)
    spectra = np.empty((frame // 2 + 1, starts.size), dtype=np.float32)
    for i, start in enumerate(starts):
        spectra[:, i] = np.abs(np.fft.rfft(audio[start:start + frame] * window))
    # Positive spectral changes emphasize attacks rather than sustained notes.
    diff = np.diff(spectra, axis=1)
    diff[diff < 0] = 0
    onset = np.sqrt(np.mean(diff * diff, axis=0)).astype(np.float64)
    if onset.size < 20 or not np.any(onset):
        raise HTTPException(422, "No reliable rhythmic attacks were detected.")
    onset -= np.mean(onset)
    onset /= (np.std(onset) + 1e-9)
    return onset, hop / sample_rate, audio.size / sample_rate


def _track_beats(onset, frame_seconds, duration):
    """Estimate a global tempo and locally refine beat locations from onsets."""
    # Search 60-200 BPM; autocorrelation is computed only over the onset envelope.
    min_lag = max(1, int(round(60.0 / 200.0 / frame_seconds)))
    max_lag = min(len(onset) - 2, int(round(60.0 / 60.0 / frame_seconds)))
    if max_lag <= min_lag:
        raise HTTPException(422, "Not enough audio for tempo estimation.")
    fft_size = 1 << (2 * len(onset) - 1).bit_length()
    spectrum = np.fft.rfft(onset, n=fft_size)
    corr = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[:len(onset)]
    region = corr[min_lag:max_lag + 1]
    # Prefer a stable pulse; octave alternatives remain possible and are returned
    # with a confidence score for the app to let the musician correct.
    peak_lag = min_lag + int(np.argmax(region))
    beat_period = peak_lag * frame_seconds
    bpm = 60.0 / beat_period

    # Find the phase that best places beats on the onset envelope.
    phases = np.arange(peak_lag)
    phase_scores = np.array([np.sum(onset[p::peak_lag]) for p in phases])
    phase = int(np.argmax(phase_scores))
    expected = np.arange(phase, len(onset), peak_lag, dtype=np.int64)
    radius = max(1, int(round(0.10 / frame_seconds)))
    refined = []
    for idx in expected:
        lo, hi = max(0, idx-radius), min(len(onset), idx+radius+1)
        refined.append(lo + int(np.argmax(onset[lo:hi])))
    # Remove duplicate peaks introduced by adjacent search windows.
    beat_times = []
    min_gap = int(0.55 * peak_lag)
    for idx in refined:
        t = idx * frame_seconds
        if t >= duration:
            continue
        if not beat_times or t - beat_times[-1] >= min_gap * frame_seconds:
            beat_times.append(round(t, 4))
    if len(beat_times) < 4:
        raise HTTPException(422, "Could not find enough stable beats. Try a clearer recording.")
    strength = float(np.clip((np.std(onset) / (np.mean(np.abs(onset)) + 1e-6)) / 3, 0, 1))
    return bpm, beat_times, strength


@app.post("/analyze-beats")
def analyze_beats(
    file: UploadFile = File(...),
    time_signature: str = Form("4/4"),
    downbeat_offset: float = Form(0.0),
):
    """Return estimated beat timestamps. Meter and bar-1 offset are musician inputs."""
    suffix = Path(file.filename or "audio.mp3").suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        raise HTTPException(400, "Unsupported audio format")
    if time_signature not in {"2/4", "3/4", "4/4", "5/4", "6/8", "7/8", "9/8", "12/8"}:
        raise HTTPException(400, "Unsupported time signature")
    if not -10 <= downbeat_offset <= 10:
        raise HTTPException(400, "downbeat_offset must be between -10 and 10 seconds")

    with tempfile.TemporaryDirectory(prefix="boyardz-beats-") as temp_dir:
        audio_path = Path(temp_dir) / ("source" + suffix)
        total = 0
        with audio_path.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Audio file exceeds the 150 MB limit.")
                target.write(chunk)
        if total == 0:
            raise HTTPException(400, "The uploaded audio file is empty.")
        onset, frame_seconds, duration = _audio_onset_envelope(audio_path)
        bpm, beat_times, confidence = _track_beats(onset, frame_seconds, duration)

    numerator, denominator = map(int, time_signature.split("/"))
    # For compound meters such as 6/8, count eighth-note pulses, not dotted beats.
    beats_per_bar = numerator if denominator == 8 else numerator
    offset = float(downbeat_offset)
    bars = []
    for i, beat_time in enumerate(beat_times):
        shifted = beat_time - offset
        if shifted < 0:
            continue
        bar_number = (i // beats_per_bar) + 1
        beat_number = (i % beats_per_bar) + 1
        bars.append({"time": beat_time, "bar": bar_number, "beat": beat_number})

    return {
        "bpm": round(bpm, 2),
        "time_signature": time_signature,
        "meter_source": "user_selected",
        "downbeat_offset": offset,
        "duration": round(duration, 3),
        "confidence": round(confidence, 3),
        "beat_times": beat_times,
        "bars": bars,
        "notes": [
            "BPM and beat positions are audio estimates; confirm against the recording.",
            "Time signature is selected by the musician, not automatically inferred.",
            "Set the correct Bar 1 offset before using bar numbers for live performance.",
            "This lightweight tracker estimates a mostly steady tempo; tempo changes need a future variable-tempo tracker."
        ]
    }


@app.post("/separate")
def separate(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.mp3").suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        raise HTTPException(400, "Unsupported audio format")

    if not BUSY.acquire(blocking=False):
        raise HTTPException(
            503,
            "The stem server is processing another song. Please try again shortly.",
        )

    job = uuid.uuid4().hex
    src = UPLOADS / f"{job}{suffix}"
    dest = OUTPUTS / job
    log_path = UPLOADS / f"{job}.log"
    completed = False

    try:
        dest.mkdir(parents=True, exist_ok=True)

        # Stream upload to disk in small chunks instead of holding the
        # complete audio file in RAM.
        total = 0
        with src.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413, "Audio file is larger than the 150 MB upload limit."
                    )
                target.write(chunk)

        if total == 0:
            raise HTTPException(400, "The uploaded audio file is empty.")

        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
            "PYTHONUNBUFFERED": "1",
        })

        # Shorter segments reduce peak working memory on CPU.
        # Keep the four-stem model and the existing response format.
        command = [
            "python", "-m", "demucs",
            "-n", MODEL,
            "--device", "cpu",
            "--segment", "1.5",
            "--overlap", "0.1",
            "--shifts", "1",
            "-j", "1",
            "--out", str(dest),
            str(src),
        ]

        # Keep subprocess output on disk rather than buffering it in RAM.
        with log_path.open("wb") as log_file:
            try:
                result = subprocess.run(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=PROCESS_TIMEOUT_SECONDS,
                    check=False,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(
                    504, "Audio processing timed out. Try a shorter song."
                )

        if result.returncode != 0:
            detail = log_tail(log_path)
            raise HTTPException(
                500,
                "Demucs could not finish this audio. The server may not have "
                "enough memory for this model. " + detail[-1200:],
            )

        # Preserve Demucs's actual output layout:
        # outputs/<job>/htdemucs/<uploaded-file-stem>/<stem>.wav
        track_dir = dest / MODEL / src.stem
        if not track_dir.exists():
            candidates = list(dest.glob("**/vocals.wav"))
            if not candidates:
                raise HTTPException(
                    500, "Demucs completed but output stems were not found."
                )
            track_dir = candidates[0].parent

        stems = {}
        for name in ("vocals", "drums", "bass", "other"):
            stem_path = track_dir / f"{name}.wav"
            if stem_path.is_file():
                relative = stem_path.relative_to(OUTPUTS).as_posix()
                stems[name] = f"/files/{relative}"

        if len(stems) != 4:
            raise HTTPException(500, "Not all four expected stems were produced.")

        completed = True
        return {
            "job_id": job,
            "stems": stems,
            "format": "wav",
            "model": MODEL,
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(500, str(error)[:1500])
    finally:
        try:
            src.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)
            file.file.close()
        except Exception:
            pass

        # Keep successful output files available for the browser to download.
        if not completed:
            shutil.rmtree(dest, ignore_errors=True)

        BUSY.release()


import importlib.metadata
from pathlib import Path

@app.get("/diagnostics")
def diagnostics():
    def read_value(path):
        try:
            return Path(path).read_text().strip()
        except Exception:
            return "unavailable"

    packages = {}
    for package in ("torch", "demucs", "numpy", "fastapi"):
        try:
            packages[package] = importlib.metadata.version(package)
        except Exception:
            packages[package] = "unknown"

    return {
        "packages": packages,
        "memory_current_bytes": read_value(
            "/sys/fs/cgroup/memory.current"
        ),
        "memory_peak_bytes": read_value(
            "/sys/fs/cgroup/memory.peak"
        ),
        "memory_limit_bytes": read_value(
            "/sys/fs/cgroup/memory.max"
        )
    }

