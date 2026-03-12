# ─────────────────────────────────────────────────────────────────────────────
# CELERY WORKER — App initialization + Redis configuration
# ─────────────────────────────────────────────────────────────────────────────

import os
import multiprocessing

# CUDA cannot be re-initialized in a forked subprocess.
# Using 'spawn' as the multiprocessing start method is the safest option.
# (The 'solo' pool below also avoids forking entirely.)
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    pass  # Already set — safe to ignore

from celery import Celery

# Redis connection URL (override via environment variable if needed)
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "license_plate_worker",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["tasks"],  # Auto-discover tasks from tasks.py
)

# ── Celery Configuration ────────────────────────────────────────────────────
celery_app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",

    # Timezone
    timezone="UTC",
    enable_utc=True,

    # Result expiration (24 hours)
    result_expires=86400,

    # Prefetch — process one task at a time (ML tasks are heavy)
    worker_prefetch_multiplier=1,
    worker_concurrency=1,

    # ── CUDA FIX ─────────────────────────────────────────────────────────────
    # 'solo' pool runs tasks in the main process (no forking).
    # This is essential when CUDA/GPU models are loaded at module level —
    # forked subprocesses cannot re-initialize the CUDA context.
    worker_pool="solo",

    # Track task state transitions (PENDING → STARTED → SUCCESS/FAILURE)
    task_track_started=True,
)

