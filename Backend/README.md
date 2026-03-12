# License Plate Detection — Backend API

REST API for detecting and reading license plates from images and videos using **YOLOv8** + **EasyOCR**, powered by **FastAPI** + **Celery** + **Redis**.

## Prerequisites

- **Python 3.10+**
- **Redis** (running on `localhost:6379`)
- A trained YOLOv8 model file (`best.pt`) located at `Training files/best.pt` in the project root _(already present — loaded automatically)_

## Setup

```bash
cd Backend

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Running

You need **three things running concurrently**: Redis, the FastAPI server, and the Celery worker.

### 1. Start Redis

```bash
# If installed via apt/brew:
redis-server

# Or via Docker:
docker run -d -p 6379:6379 redis:alpine
```

### 2. Start the FastAPI Server

```bash
cd Backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### 3. Start the Celery Worker

Open a **second terminal**:

```bash
cd Backend
celery -A celery_worker.celery_app worker --loglevel=info
```

## API Endpoints

| Method | Endpoint                     | Description                        |
| ------ | ---------------------------- | ---------------------------------- |
| `POST` | `/api/process-image/`        | Upload image → get JSON detections |
| `POST` | `/api/process-video/`        | Upload video → get task ID (async) |
| `GET`  | `/api/task-status/{task_id}` | Poll video processing task status  |
| `GET`  | `/api/media/{filename}`      | Serve processed output video       |

## Quick Test

```bash
# Test image processing
curl -X POST -F "file=@../test_plate.png" http://localhost:8000/api/process-image/

# Test video processing (async)
curl -X POST -F "file=@video.mp4" http://localhost:8000/api/process-video/
# Returns: {"task_id": "abc-123", "status": "queued"}

# Check task status
curl http://localhost:8000/api/task-status/abc-123

# Download processed video (once completed)
curl -O http://localhost:8000/api/media/abc-123.mp4
```

## Environment Variables

| Variable          | Default                    | Description          |
| ----------------- | -------------------------- | -------------------- |
| `YOLO_MODEL_PATH` | `best.pt`                  | Path to YOLO weights |
| `REDIS_URL`       | `redis://localhost:6379/0` | Redis connection URL |

## Project Structure

```
Backend/
├── main.py              # FastAPI app + API endpoints
├── celery_worker.py     # Celery app + Redis config
├── tasks.py             # Celery background tasks
├── ml_pipeline.py       # YOLO + EasyOCR ML functions
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── uploads/             # Temporary video uploads (auto-created)
└── outputs/             # Processed output videos (auto-created)
```
