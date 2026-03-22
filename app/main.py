import os
import json
import uuid
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.pipeline import AudioPipeline

app = FastAPI(title="Audio Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
STATIC_DIR = Path("app/static")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory job store (use Redis in production)
jobs: dict[str, dict] = {}

pipeline = AudioPipeline()


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("app/templates/index.html") as f:
        return f.read()


@app.post("/upload")
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    allowed = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    job_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{job_id}{ext}"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "queued",
        "stage": "Queued",
        "filename": file.filename,
        "file_path": str(file_path),
        "result": None,
        "error": None,
    }

    background_tasks.add_task(run_pipeline, job_id, str(file_path))
    return {"job_id": job_id}


async def run_pipeline(job_id: str, file_path: str):
    jobs[job_id]["status"] = "processing"
    jobs[job_id]["stage"] = "Uploading to diarization service…"
    try:
        result = await pipeline.run(
            audio_path=file_path,
            job_id=job_id,
            stage_cb=lambda s: jobs[job_id].update({"stage": s}),
        )
        output_path = OUTPUT_DIR / f"{job_id}.json"
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        jobs[job_id]["status"] = "done"
        jobs[job_id]["result"] = result
        # Keep the file on disk so /audio/{job_id} can serve it for replay.
        # It will be cleaned up when the job is garbage-collected from memory.
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)
        # Clean up on error — no point keeping it
        try:
            os.remove(file_path)
            jobs[job_id]["file_path"] = None
        except Exception:
            pass


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "stage": job.get("stage", ""),
        "filename": job["filename"],
        "error": job.get("error"),
    }


@app.get("/result/{job_id}")
async def get_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(400, f"Job status: {job['status']}")
    return job["result"]


@app.get("/audio/{job_id}")
async def get_audio(job_id: str):
    """Serve the original uploaded audio file back to the client for replay."""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    file_path = jobs[job_id].get("file_path")
    if not file_path or not Path(file_path).exists():
        raise HTTPException(404, "Audio file not available")
    ext = Path(file_path).suffix.lower()
    mime_map = {
        ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
        ".flac": "audio/flac", ".ogg": "audio/ogg", ".webm": "audio/webm",
    }
    media_type = mime_map.get(ext, "audio/mpeg")
    return FileResponse(file_path, media_type=media_type)


@app.get("/download/{job_id}")
async def download_result(job_id: str):
    output_path = OUTPUT_DIR / f"{job_id}.json"
    if not output_path.exists():
        raise HTTPException(404, "Result not found")
    return FileResponse(output_path, media_type="application/json", filename=f"result_{job_id}.json")


@app.get("/health")
async def health():
    return {"status": "ok"}
