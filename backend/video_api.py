import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel

# Ensure matplotlib does not attempt to create unwriteable directories
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from demo.adapters.video_adapter import VideoStressAdapter

router = APIRouter(prefix="/api/video", tags=["video"])

_adapter: Optional[VideoStressAdapter] = None

# ============================================================================
# Server-side Video Result Storage (1-hour TTL, process-bound)
# ============================================================================

_VIDEO_RESULT_STORE: Dict[str, Dict[str, Any]] = {}
_VIDEO_STORE_LOCK = threading.Lock()
VIDEO_STORE_TTL_SECONDS = 3600.0


def _prune_expired_video_results(ttl_seconds: float = VIDEO_STORE_TTL_SECONDS) -> None:
    """Prune stored video results older than ttl_seconds. Must be called under lock or thread-safely."""
    now = time.time()
    expired = [
        vid_id
        for vid_id, data in _VIDEO_RESULT_STORE.items()
        if now - data.get("created_at", now) > ttl_seconds
    ]
    for vid_id in expired:
        _VIDEO_RESULT_STORE.pop(vid_id, None)


def get_video_result_or_404(video_result_id: str) -> Dict[str, Any]:
    """Retrieve an active stored video result or raise 404 HTTPException."""
    with _VIDEO_STORE_LOCK:
        _prune_expired_video_results()
        result = _VIDEO_RESULT_STORE.get(video_result_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Video result '{video_result_id}' not found. "
                "It may have expired (1-hour TTL) or the backend server was restarted."
            ),
        )
    return result


def normalize_task_id(value: Optional[str]) -> Optional[str]:
    """Normalize and validate an optional task identifier ('T2' or 'T3')."""
    if value is None:
        return None
    normalized = value.strip().upper()
    if not normalized:
        return None
    if normalized not in {"T2", "T3"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported task_id '{value}'. Allowed values: 'T2', 'T3'.",
        )
    return normalized


def get_video_adapter() -> VideoStressAdapter:
    """Lazily load and cache the VideoStressAdapter instance."""
    global _adapter
    if _adapter is None:
        model_path = Path("models/video_distress_upperface.joblib")
        landmarker_path = Path("models/face_landmarker.task")

        if not model_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Video model bundle not found: {model_path}",
            )
        if not landmarker_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"MediaPipe face landmarker model not found: {landmarker_path}",
            )

        try:
            _adapter = VideoStressAdapter(
                model_path=str(model_path),
                landmarker_path=str(landmarker_path),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to initialize VideoStressAdapter: {str(exc)}",
            )
    return _adapter


def _validate_video_file(file_path: str, filename: str) -> Dict[str, float]:
    """Validate video integrity, frame rate, frame count, and duration using OpenCV."""
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not decode video '{filename}'. File may be corrupt or encoded in an unsupported codec.",
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or nframes <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted video '{filename}': zero or invalid frame count ({nframes}) or FPS ({fps}).",
        )

    duration = nframes / fps
    if duration < 10.0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Video duration ({duration:.2f}s) is too short. "
                "A minimum of 10.0 seconds is required for at least one temporal analysis window."
            ),
        )

    return {"fps": fps, "nframes": float(nframes), "duration": duration}


@router.get("/health")
def video_health():
    """Health check endpoint for the video inference service."""
    adapter = get_video_adapter()
    return {
        "status": "healthy",
        "service": "video_distress_upperface_analysis",
        "model_file": "models/video_distress_upperface.joblib",
        "feature_count": len(adapter.feature_cols),
        "target_fps": adapter.extractor.target_fps,
        "window_duration_s": adapter.extractor.window_duration,
        "min_detection_fraction": adapter.extractor.min_detection_fraction,
        "disclaimer": (
            "Research prototype, not a clinical diagnostic system. Multimodal fusion is experimental research work. "
            "Historical benchmark p-values (fixed blend p = 0.625, nested stacking p = 0.701, N = 18) evaluated "
            "an offline TCN-LSTM physiological model and do not apply to or validate this live upper-face Random Forest pipeline."
        ),
    }


@router.post("/analyze")
async def analyze_video(
    video: UploadFile = File(..., description="Target MP4/MOV video recording"),
    rest_start_s: Optional[float] = Form(None, description="T1 rest segment start time in seconds"),
    rest_end_s: Optional[float] = Form(None, description="T1 rest segment end time in seconds"),
    rest_video: Optional[UploadFile] = File(None, description="Optional separate T1 resting baseline video"),
    participant_id: Optional[str] = Form("runtime_user", description="Identifier for session/user"),
    task_id: Optional[str] = Form(None, description="Optional task identifier ('T2' or 'T3')"),
):
    """
    Accept an MP4/MOV video upload, extract 19 upper-face MediaPipe features at 5 FPS / 10s windows,
    and predict Distress Scores with strict quality gating (face fraction >= 0.80).
    """
    normalized_task_id = normalize_task_id(task_id)

    if (rest_start_s is None) != (rest_end_s is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Both rest_start_s and rest_end_s must be provided together for T1 resting segment selection.",
        )

    allowed_extensions = {".mp4", ".mov", ".m4v"}
    filename = video.filename or "uploaded_video.mp4"
    ext = Path(filename).suffix.lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported format '{ext}'. Allowed video formats: .mp4, .mov, .m4v",
        )

    adapter = get_video_adapter()
    temp_files_to_clean: List[str] = []

    try:
        # Save primary video to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            shutil.copyfileobj(video.file, tmp)
            main_temp_path = tmp.name
            temp_files_to_clean.append(main_temp_path)

        meta = _validate_video_file(main_temp_path, filename)
        duration = meta["duration"]

        # Validate resting T1 time bounds if supplied
        if rest_start_s is not None or rest_end_s is not None:
            if rest_start_s is None or rest_end_s is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Both rest_start_s and rest_end_s must be provided together for T1 resting segment selection.",
                )
            if rest_start_s < 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"rest_start_s ({rest_start_s}s) cannot be negative.",
                )
            if rest_end_s <= rest_start_s:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"rest_end_s ({rest_end_s}s) must be strictly greater than rest_start_s ({rest_start_s}s).",
                )
            if rest_start_s >= duration:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"rest_start_s ({rest_start_s}s) exceeds video duration ({duration:.2f}s).",
                )

        # Handle separate resting baseline video if supplied
        baseline_from_separate_file = False
        baseline_score_separate: Optional[float] = None
        baseline_reliable_windows_separate = 0

        if rest_video is not None and rest_video.filename:
            rest_ext = Path(rest_video.filename).suffix.lower()
            if rest_ext not in allowed_extensions:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported format '{rest_ext}' for baseline video. Allowed: .mp4, .mov, .m4v",
                )
            with tempfile.NamedTemporaryFile(delete=False, suffix=rest_ext) as rest_tmp:
                shutil.copyfileobj(rest_video.file, rest_tmp)
                rest_temp_path = rest_tmp.name
                temp_files_to_clean.append(rest_temp_path)

            _validate_video_file(rest_temp_path, rest_video.filename)
            rest_run = adapter.process_video(rest_temp_path, participant_id=f"{participant_id}_baseline")
            baseline_from_separate_file = True

            rel_scores = [
                w["stress_probability_score"]
                for w in rest_run.get("window_predictions", [])
                if w.get("reliable") and w.get("stress_probability_score") is not None
            ]
            if rel_scores:
                baseline_score_separate = float(sum(rel_scores) / len(rel_scores))
                baseline_reliable_windows_separate = len(rel_scores)

        # Execute video adapter on the primary video
        result = adapter.process_video(main_temp_path, participant_id=participant_id)

        raw_windows = result.get("window_predictions", [])
        if not raw_windows:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No analysis windows could be extracted from video.",
            )

        # Check if face was detected in any frame
        max_detection = max((w.get("detection_fraction", 0.0) for w in raw_windows), default=0.0)
        if max_detection <= 0.0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No face detected in video: MediaPipe landmark detector found 0 face occurrences.",
            )

        # Process per-window outputs
        processed_windows: List[Dict[str, Any]] = []
        baseline_window_scores: List[float] = []
        task_window_scores: List[float] = []

        for w in raw_windows:
            start_s = float(w["start_s"])
            end_s = float(w["end_s"])
            midpoint_s = (start_s + end_s) / 2.0
            is_reliable = bool(w.get("reliable", False))
            det_frac = float(w.get("detection_fraction", 0.0))

            # Mark baseline window
            is_baseline = False
            if rest_start_s is not None and rest_end_s is not None:
                is_baseline = rest_start_s <= midpoint_s <= rest_end_s

            # Crucial: Unreliable windows have NULL scores (never 0 or neutral)
            raw_score = w.get("stress_probability_score")
            raw_smooth = w.get("smoothed_probability_score")
            pred = w.get("prediction")

            if is_reliable and raw_score is not None:
                distress_score = float(raw_score)
                smoothed_score = float(raw_smooth) if raw_smooth is not None else distress_score
                pred_class = int(pred) if pred is not None else (1 if distress_score >= 0.5 else 0)
                pred_state = "STRESS" if pred_class == 1 else "REST"

                if is_baseline:
                    baseline_window_scores.append(distress_score)
                else:
                    task_window_scores.append(distress_score)
            else:
                distress_score = None
                smoothed_score = None
                pred_class = None
                pred_state = None

            processed_windows.append({
                "window_index": int(w["window_index"]),
                "start_s": start_s,
                "end_s": end_s,
                "detection_fraction": round(det_frac, 4),
                "reliable": is_reliable,
                "distress_score": round(distress_score, 4) if distress_score is not None else None,
                "smoothed_score": round(smoothed_score, 4) if smoothed_score is not None else None,
                "predicted_class": pred_class,
                "predicted_state": pred_state,
                "is_baseline_window": is_baseline,
            })

        # Calculate baseline metrics
        if baseline_from_separate_file:
            baseline_distress = baseline_score_separate
            baseline_reliable_count = baseline_reliable_windows_separate
        elif baseline_window_scores:
            baseline_distress = sum(baseline_window_scores) / len(baseline_window_scores)
            baseline_reliable_count = len(baseline_window_scores)
        else:
            baseline_distress = None
            baseline_reliable_count = 0

        # Session summary metrics
        reliable_scores = [w["distress_score"] for w in processed_windows if w["distress_score"] is not None]
        mean_score = sum(reliable_scores) / len(reliable_scores) if reliable_scores else None
        task_mean_score = sum(task_window_scores) / len(task_window_scores) if task_window_scores else None
        task_total_windows = sum(1 for w in processed_windows if not w["is_baseline_window"])
        task_reliable_windows = len(task_window_scores)

        stress_count = sum(1 for w in processed_windows if w["predicted_class"] == 1)
        rest_count = sum(1 for w in processed_windows if w["predicted_class"] == 0)
        unreliable_count = sum(1 for w in processed_windows if not w["reliable"])

        # Generate server-side video result storage
        video_result_id = f"vid_{uuid.uuid4().hex[:12]}"
        stored_payload = {
            "video_result_id": video_result_id,
            "created_at": time.time(),
            "participant_id": participant_id,
            "task_id": normalized_task_id,
            "total_windows": len(processed_windows),
            "reliable_windows": len(reliable_scores),
            "unreliable_windows": unreliable_count,
            "task_total_windows": task_total_windows,
            "task_reliable_windows": task_reliable_windows,
            "mean_distress_score": round(mean_score, 4) if mean_score is not None else None,
            "task_mean_distress_score": round(task_mean_score, 4) if task_mean_score is not None else None,
            "score_type_video": "uncalibrated_random_forest_probability",
            "paired_task": None,
        }

        with _VIDEO_STORE_LOCK:
            _prune_expired_video_results()
            _VIDEO_RESULT_STORE[video_result_id] = stored_payload

        return {
            "status": "success" if reliable_scores else "warning",
            "message": (
                "Video distress analysis completed successfully."
                if reliable_scores
                else "No windows met the >=80% face landmark reliability threshold."
            ),
            "video_result_id": video_result_id,
            "storage_note": "Stored in server memory with 1-hour TTL (single-process bound).",
            "filename": filename,
            "participant_id": participant_id,
            "task_id": normalized_task_id,
            "video_duration_s": round(duration, 2),
            "target_fps": adapter.extractor.target_fps,
            "window_duration_s": adapter.extractor.window_duration,
            "total_windows": len(processed_windows),
            "reliable_windows": len(reliable_scores),
            "unreliable_windows": unreliable_count,
            "task_total_windows": task_total_windows,
            "task_reliable_windows": task_reliable_windows,
            "baseline_summary": {
                "rest_start_s": rest_start_s,
                "rest_end_s": rest_end_s,
                "baseline_distress_score": round(baseline_distress, 4) if baseline_distress is not None else None,
                "baseline_reliable_windows": baseline_reliable_count,
                "used_separate_file": baseline_from_separate_file,
            },
            "session_summary": {
                "mean_distress_score": round(mean_score, 4) if mean_score is not None else None,
                "task_mean_distress_score": round(task_mean_score, 4) if task_mean_score is not None else None,
                "stress_windows": stress_count,
                "rest_windows": rest_count,
                "unreliable_windows": unreliable_count,
            },
            "windows": processed_windows,
            "disclaimer": (
                "Research prototype, not a clinical diagnostic system. Multimodal fusion is experimental research work. "
                "Historical benchmark p-values (fixed blend p = 0.625, nested stacking p = 0.701, N = 18) evaluated "
                "an offline TCN-LSTM physiological model and do not apply to or validate this live upper-face Random Forest pipeline."
            ),
        }

    finally:
        for temp_path in temp_files_to_clean:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
