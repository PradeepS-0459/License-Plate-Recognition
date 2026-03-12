# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APPLICATION — License Plate Detection REST API
# ─────────────────────────────────────────────────────────────────────────────

import os
import uuid
import shutil
import logging
import traceback
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from celery.result import AsyncResult

# NOTE: Do NOT import ml_pipeline here — it loads YOLO/EasyOCR into the
# FastAPI process which is wasteful. The Celery worker handles ML loading.
from celery_worker import celery_app
from tasks import process_video_task

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Directory Setup ─────────────────────────────────────────────────────────

UPLOADS_DIR = Path("uploads")
OUTPUTS_DIR = Path("outputs")
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="License Plate Detection API",
    description="REST API for detecting and reading license plates using YOLOv8 + EasyOCR",
    version="1.0.0",
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════


@app.get("/")
async def root():
    """Health check endpoint."""
    return {"message": "License Plate Detection API is running", "version": "1.0.0"}


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/process-image/  (Synchronous)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/process-image/")
async def process_image(file: UploadFile = File(...)):
    """
    Upload an image → run YOLO + EasyOCR → return JSON detections.

    Accepts: multipart/form-data with a 'file' field.
    Returns: {"filename": "...", "detections": [{bbox, text, confidence}, ...]}
    """
    # Validate file type
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: {', '.join(allowed_extensions)}",
        )

    # Save temporarily
    temp_filename = f"{uuid.uuid4()}{ext}"
    temp_path = UPLOADS_DIR / temp_filename

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Lazy import — load ML models only in the request that needs them.
        # This keeps YOLO/EasyOCR out of the FastAPI process at startup.
        from ml_pipeline import process_image_frame  # noqa: PLC0415

        # Run ML pipeline
        detections = process_image_frame(str(temp_path))

        return JSONResponse(content={
            "filename": file.filename,
            "detections": detections,
        })

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        # Always clean up the temporary file
        if temp_path.exists():
            os.remove(temp_path)


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/process-video/  (Asynchronous — Celery)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/process-video/")
async def process_video(file: UploadFile = File(...)):
    """
    Upload a video → queue Celery task → return task ID immediately.

    Accepts: multipart/form-data with a 'file' field (.mp4).
    Returns: {"task_id": "uuid-string", "status": "queued"}
    """
    # Validate file type
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(allowed_extensions)}",
        )

    # Save with UUID filename to avoid collisions
    unique_filename = f"{uuid.uuid4()}{ext}"
    save_path = UPLOADS_DIR / unique_filename

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Dispatch Celery task — wrapped in try so Redis errors are surfaced
        task = process_video_task.delay(str(save_path))
        logger.info(f"Video task queued: {task.id} for file {save_path}")

        return JSONResponse(content={
            "task_id": task.id,
            "status": "queued",
        })

    except Exception as e:
        logger.error(f"Video dispatch error: {traceback.format_exc()}")
        # Clean up saved file if dispatch failed
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=500, detail=f"Failed to queue video task: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/task-status/{task_id}
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/task-status/{task_id}")
async def get_task_status(task_id: str):
    """
    Poll the status of a Celery video-processing task.

    Returns: {"task_id", "status", "progress" (if processing),
              "result_url" (if completed), "error" (if failed)}
    """
    result = AsyncResult(task_id, app=celery_app)

    response = {"task_id": task_id}

    if result.state == "PENDING":
        response["status"] = "Pending"

    elif result.state == "PROCESSING":
        response["status"] = "Processing"
        meta = result.info or {}
        response["progress"] = meta.get("progress", 0)

    elif result.state == "SUCCESS":
        response["status"] = "Completed"
        task_result = result.result or {}
        output_filename = task_result.get("output_filename", "")
        response["result_url"] = f"/api/media/{output_filename}"
        response["total_frames"] = task_result.get("total_frames")
        response["detections_count"] = task_result.get("detections_count")

    elif result.state == "FAILURE":
        response["status"] = "Failed"
        response["error"] = str(result.info)

    else:
        response["status"] = result.state

    return JSONResponse(content=response)


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/media/{filename}
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/media/{filename}")
async def serve_media(filename: str):
    """
    Serve a processed output video file for the frontend player.

    Returns: FileResponse (video/mp4) from the outputs/ directory.
    """
    file_path = OUTPUTS_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    # Determine media type from extension
    ext = file_path.suffix.lower()
    media_types = {
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
    }
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
    )


# ═════════════════════════════════════════════════════════════════════════════
# RUN (for development — use `uvicorn main:app --reload` in production)
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
