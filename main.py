import os
import uuid
import shutil
import subprocess
import threading
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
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
            "--segment", "2",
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
