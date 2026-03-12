# ─────────────────────────────────────────────────────────────────────────────
# CELERY TASKS — Background video processing
# ─────────────────────────────────────────────────────────────────────────────

import os
from pathlib import Path
from celery_worker import celery_app
from ml_pipeline import process_video_file

# Ensure the outputs directory exists
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)


@celery_app.task(bind=True, name="tasks.process_video_task")
def process_video_task(self, filepath: str) -> dict:
    """
    Celery task: process a video file through the ML pipeline.

    Args:
        filepath: Path to the uploaded video in the uploads/ directory.

    Returns:
        {"status": "Completed", "output_filename": "uuid.mp4", "details": {...}}
    """
    input_path = Path(filepath)

    if not input_path.exists():
        raise FileNotFoundError(f"Video file not found: {filepath}")

    # Output file goes into the outputs/ directory with the same name
    output_filename = input_path.name
    output_path = str(OUTPUTS_DIR / output_filename)

    # Update Celery task state to PROCESSING
    self.update_state(state="PROCESSING", meta={"progress": 0})

    def on_progress(current_frame: int, total_frames: int):
        """Callback to update Celery task progress."""
        if total_frames > 0:
            pct = int((current_frame / total_frames) * 100)
            self.update_state(state="PROCESSING", meta={"progress": pct})

    try:
        result = process_video_file(
            input_path=filepath,
            output_path=output_path,
            conf_threshold=0.25,
            skip_frames=2,
            progress_callback=on_progress,
        )

        return {
            "status": "Completed",
            "output_filename": output_filename,
            "total_frames": result["total_frames"],
            "detections_count": result["detections_count"],
        }

    except Exception as exc:
        self.update_state(state="FAILED", meta={"error": str(exc)})
        raise
    finally:
        # Clean up the uploaded input file after processing
        if input_path.exists():
            try:
                os.remove(filepath)
            except OSError:
                pass
