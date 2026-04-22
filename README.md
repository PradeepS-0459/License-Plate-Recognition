# 🚗 License Plate Recognition System

A full-stack application for detecting and reading license plates from images and videos using deep learning and OCR. This system combines YOLOv8 for object detection with EasyOCR for text recognition, wrapped in a modern web interface.

## 📋 Table of Contents

- [Features](#features)
- [Project Architecture](#project-architecture)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [File Structure](#file-structure)
- [Model Information](#model-information)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **License Plate Detection**: YOLOv8-based deep learning model for accurate plate detection
- **Optical Character Recognition (OCR)**: EasyOCR for multi-language text extraction from plates
- **Image & Video Processing**: Support for both static images and video file analysis
- **Asynchronous Processing**: Celery task queue with Redis for non-blocking operations
- **REST API**: FastAPI backend for scalable and modern API design
- **Web Interface**: Next.js frontend with intuitive drag-and-drop file upload
- **Multi-language Support**: Handles Chinese and English license plates
- **Real-time Results**: CSV and JSON export of detected plates
- **CORS Enabled**: Ready for cross-origin requests

## 🏗️ Project Architecture

```
License-Plate-Recognition/
├── Backend/                  # FastAPI REST API server
│   ├── main.py              # FastAPI application entry point
│   ├── ml_pipeline.py       # YOLO + EasyOCR integration
│   ├── celery_worker.py     # Celery worker for async tasks
│   ├── tasks.py             # Task definitions (video processing)
│   ├── requirements.txt      # Python dependencies
│   ├── uploads/             # Uploaded files storage
│   └── outputs/             # Processing results (CSV, JSON)
├── Frontend/                # Next.js web application
│   ├── src/
│   │   ├── app/             # Next.js app directory
│   │   └── components/      # React components
│   ├── package.json         # Node.js dependencies
│   └── next.config.mjs      # Next.js configuration
├── Training files/          # Pre-trained model weights
│   ├── best.pt              # Optimized YOLO model
│   └── last.pt              # Last checkpoint
├── detect_and_read_plate.py # Standalone image processing script
├── detect_plate_video.py    # Standalone video processing script
├── finetune_uk_plates.py    # Model fine-tuning script
└── code.ipynb               # Jupyter notebooks for experimentation
```

## 🛠️ Tech Stack

### Backend
- **Framework**: FastAPI (modern async Python web framework)
- **Task Queue**: Celery with Redis backend (for async processing)
- **ML/CV Libraries**:
  - **YOLOv8** (via Ultralytics) - State-of-the-art object detection
  - **EasyOCR** - Multi-language OCR for text extraction
  - **OpenCV** - Image processing and manipulation
  - **NumPy** - Numerical operations
- **Server**: Uvicorn (ASGI server)
- **Database**: Redis (task queue & caching)

### Frontend
- **Framework**: Next.js 16.1.6 (React 19.2.3)
- **Styling**: TailwindCSS 4 with PostCSS
- **HTTP Client**: Axios
- **Animations**: Framer Motion
- **Icons**: Lucide React
- **Linting**: ESLint

### ML Models
- **Plate Detection**: YOLOv8 (nano/small variant from `Training files/best.pt`)
- **Text Recognition**: EasyOCR (supports Chinese Simplified + English)

## 📦 Prerequisites

- **Python 3.9+** (for backend)
- **Node.js 18+** (for frontend)
- **Redis Server** (for Celery task queue)
- **GPU Support** (NVIDIA with CUDA for faster processing) - optional but recommended

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/License-Plate-Recognition.git
cd License-Plate-Recognition
```

### 2. Backend Setup

#### Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

#### Install Dependencies
```bash
cd Backend
pip install -r requirements.txt
```

**Dependencies Summary**:
```
fastapi>=0.104.0              # Web framework
uvicorn[standard]>=0.24.0     # ASGI server
celery[redis]>=5.3.0          # Task queue
redis>=5.0.0                  # Cache/message broker
ultralytics>=8.0.0            # YOLOv8
easyocr>=1.7.0                # OCR engine
opencv-python-headless>=4.8.0 # Computer vision
numpy>=1.24.0                 # Numerical computing
```

### 3. Frontend Setup

```bash
cd ../Frontend
npm install
```

### 4. Start Redis Server

```bash
redis-server
```

Or using Docker:
```bash
docker run -d -p 6379:6379 redis:latest
```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the `Backend/` directory:

```env
# Redis Configuration
REDIS_URL=redis://localhost:6379/0

# YOLO Model Path (defaults to Training files/best.pt)
YOLO_MODEL_PATH=../Training files/best.pt

# FastAPI
FASTAPI_ENV=development
```

### Model Configuration

The system automatically loads:
- **Plate Detector**: `Training files/best.pt` (YOLOv8 trained model)
- **OCR Readers**:
  - General: Chinese (Simplified) + English
  - Latin: English-only with character allowlist for higher accuracy

Models are cached in memory after first load for performance optimization.

## 📖 Usage

### Start the Application

#### 1. Start Redis
```bash
redis-server
```

#### 2. Start Celery Worker
```bash
cd Backend
celery -A celery_worker worker --loglevel=info
```

#### 3. Start FastAPI Server
```bash
cd Backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### 4. Start Frontend Development Server
```bash
cd Frontend
npm run dev
```

Access the application at `http://localhost:3000`

### Using Standalone Scripts

#### Process Single Image
```bash
python detect_and_read_plate.py --image path/to/image.jpg
```

#### Process Video
```bash
python detect_plate_video.py --video path/to/video.mp4
```

## 🔌 API Documentation

### Interactive API Documentation
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Key Endpoints

#### Upload & Process Image
```http
POST /api/upload-image
Content-Type: multipart/form-data

file: <binary-image-data>
```

**Response**:
```json
{
  "task_id": "uuid-string",
  "status": "processing",
  "message": "Image uploaded and queued for processing"
}
```

#### Get Processing Results
```http
GET /api/results/{task_id}
```

**Response**:
```json
{
  "task_id": "uuid-string",
  "status": "completed",
  "detected_plates": [
    {
      "plate_number": "ABC123",
      "confidence": 0.95,
      "bbox": [x1, y1, x2, y2]
    }
  ],
  "processed_image_url": "/outputs/image-uuid.jpg",
  "csv_url": "/outputs/image-uuid.csv",
  "json_url": "/outputs/image-uuid.json"
}
```

#### Upload & Process Video
```http
POST /api/upload-video
Content-Type: multipart/form-data

file: <binary-video-data>
```

#### Poll Video Results
```http
GET /api/video-results/{task_id}
```

## 📂 File Structure Explained

### Backend Components

| File | Purpose |
|------|---------|
| `main.py` | FastAPI application, route definitions, file handling |
| `ml_pipeline.py` | ML inference code (YOLO detection + EasyOCR) |
| `celery_worker.py` | Celery worker configuration and initialization |
| `tasks.py` | Async task definitions (video processing) |
| `test_ocr.py` | OCR testing and validation utilities |

### Frontend Components

| File | Purpose |
|------|---------|
| `Dropzone.jsx` | File upload component with drag-and-drop |
| `ImageCanvas.jsx` | Image display with bounding box overlay |
| `ResultsPanel.jsx` | Display detected plates and metadata |
| `VideoPoller.jsx` | Poll API for video processing updates |
| `Toast.jsx` | User notifications and alerts |

### Output Files

Results are saved in `Backend/outputs/` with pattern `{uuid}.{ext}`:
- `{uuid}.json` - Plate detection results in JSON format
- `{uuid}.csv` - Plate detection results in CSV format
- `{uuid}.jpg` - Processed image with bounding boxes drawn

## 🤖 Model Information

### YOLOv8 Detector
- **Architecture**: YOLOv8 (You Only Look Once v8)
- **Input Size**: 640×640 pixels
- **Output**: License plate bounding boxes with confidence scores
- **Training Data**: Chinese license plate dataset (LSVLP)
- **Model File**: `Training files/best.pt` (~7-50MB depending on variant)

### EasyOCR Readers
- **General Reader**: Supports Chinese (Simplified) + English
  - Best for mixed-language plates
- **Latin Reader**: English-only with character allowlist
  - Higher accuracy for standard Latin-character plates
  - Allowlist: A-Z, 0-9

### Model Loading Strategy
- Models are loaded **globally** at module import time
- Shared across both FastAPI and Celery processes
- Cached in GPU memory (CUDA) if available, otherwise CPU
- Subsequent requests reuse loaded models (no reload overhead)

## 🔧 Fine-tuning the Model

To fine-tune the YOLO model on your custom dataset:

```bash
python finetune_uk_plates.py \
    --data path/to/dataset.yaml \
    --epochs 100 \
    --imgsz 640
```

## 📊 Performance Considerations

- **GPU Acceleration**: Enabled by default for CUDA-capable GPUs
- **Image Processing**: Typically 50-200ms per image (GPU dependent)
- **Video Processing**: Runs asynchronously via Celery to prevent blocking
- **Model Caching**: Models loaded once, reused across requests
- **Memory Usage**: ~2-4GB for both YOLO + EasyOCR models
- **Concurrency**: Supports parallel video processing via Celery workers

## 🐛 Troubleshooting

### Models Not Loading
```bash
# Check model path
echo $YOLO_MODEL_PATH
# Verify file exists
ls -lh Training\ files/best.pt
```

### Redis Connection Error
```bash
# Ensure Redis is running
redis-cli ping
# Should return: PONG
```

### GPU Not Detected
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"
# Install GPU dependencies if needed
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### OCR Accuracy Issues
- Ensure plate images are at least 100×30 pixels
- System auto-upscales smaller crops to 300px width
- Consider using Latin-only reader for better English plate accuracy

## 📈 Future Enhancements

- [ ] Support for additional license plate formats (US, EU, etc.)
- [ ] Vehicle detection and tracking
- [ ] Historical analytics dashboard
- [ ] Database persistence for results
- [ ] Batch processing API
- [ ] Docker containerization
- [ ] WebSocket real-time processing
- [ ] Mobile app integration

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.


## 🙏 Acknowledgments

- **Ultralytics** - YOLOv8 framework
- **JaidedAI** - EasyOCR library
- **FastAPI** - Modern web framework
- **Next.js** - React framework for production

---
