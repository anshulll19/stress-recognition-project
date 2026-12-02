"""
fusion_api.py
=============

FastAPI router for server-side multimodal fusion inference.
Combines server-stored physiology sessions (V3 BVP+EDA Random Forest) with server-stored
video analysis results (19 upper-face MediaPipe Random Forest) using PhysiologyFirstFusionEngine.
Enforces strict score bounds, score-type whitelisting, user pairing assertion, and thread-safe cross-task checks.
"""

import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, HTTPException, status

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from multimodal_fusion import PhysiologyFirstFusionEngine
except ImportError as err:
    PhysiologyFirstFusionEngine = None
    _IMPORT_ERROR = str(err)
else:
    _IMPORT_ERROR = None

from backend.physiology_api import get_session_or_404
from backend.video_api import get_video_result_or_404, normalize_task_id, _VIDEO_STORE_LOCK
from backend.schemas.fusion import FusionRequest, FusionResponse
from backend.diagnostic_engine import StressDiagnosticEngine

router = APIRouter(prefix="/api/fusion", tags=["fusion"])

_FUSION_ENGINE: Optional[Any] = None
_ENGINE_LOCK = threading.Lock()
_DEFAULT_PARTICIPANT_ID = "runtime_user"

SCIENTIFIC_DISCLAIMER = (
    "Research prototype — not a clinical diagnostic system. "
    "Weighted blend (video 70% / physiology 30%) is a heuristic integration. "
    "Historical multimodal benchmarks (e.g. p=0.625, N=18) were evaluated using a TCN-LSTM "
    "physiological architecture; they do not apply to or validate this live Random Forest pipeline. "
    "Predictions are uncalibrated experimental estimates."
)


def get_fusion_engine() -> Any:
    """Lazily instantiate the PhysiologyFirstFusionEngine singleton in a thread-safe manner."""
    global _FUSION_ENGINE
    if _IMPORT_ERROR is not None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Fusion engine unavailable: {_IMPORT_ERROR}. Check src/ directory path.",
        )
    if _FUSION_ENGINE is None:
        with _ENGINE_LOCK:
            if _FUSION_ENGINE is None:
                _FUSION_ENGINE = PhysiologyFirstFusionEngine(
                    physio_weight=0.30,
                    video_weight=0.70,
                    video_feature_set="upper_face_19",
                )
    return _FUSION_ENGINE


def _validate_score_bounds(score: Optional[float], field_name: str) -> Optional[float]:
    """Validate that non-None scores are finite real numbers strictly within [0.0, 1.0]."""
    if score is None:
        return None
    if not isinstance(score, (int, float)) or np.isnan(score) or np.isinf(score):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Data integrity error: {field_name} is corrupted (NaN or Inf).",
        )
    val = float(score)
    if val < 0.0 or val > 1.0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Data integrity error: {field_name} = {val} is outside [0.0, 1.0].",
        )
    return val


def _map_engine_modality(engine_modality: str) -> str:
    """Map internal engine modality name to public API schema."""
    if engine_modality == "BOTH_DEGRADED":
        return "INCONCLUSIVE"
    return engine_modality


@router.post(
    "/analyze",
    response_model=FusionResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute server-side multimodal stress fusion",
)
def analyze_multimodal(request: FusionRequest) -> FusionResponse:
    """
    Perform server-side multimodal fusion between a completed physiology task and a stored video result.
    Enforces user-asserted pairing, strict score-type whitelisting, and quality-aware fallback.
    """
    t0 = time.perf_counter()

    # 1. Enforce user assertion
    if not request.pairing_user_asserted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Multimodal fusion requires user assertion that physiology and video recordings belong to the same session.",
        )

    # 2. Retrieve and validate physiology session
    sess = get_session_or_404(request.physiology_session_id)
    if not sess.is_calibrated:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Physiology session '{sess.session_id}' is not calibrated. Complete baseline calibration first.",
        )

    task_id = normalize_task_id(request.physiology_task_id)
    if task_id is None or task_id not in sess.task_summaries:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Task '{request.physiology_task_id}' has not been completed for physiology session '{sess.session_id}'.",
        )

    phys_summary = sess.task_summaries[task_id]

    # 3. Score-type whitelist enforcement: ONLY uncalibrated_random_forest_probability
    if phys_summary.score_type != "uncalibrated_random_forest_probability":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Physiology score type '{phys_summary.score_type}' cannot be fused. "
                "Only 'uncalibrated_random_forest_probability' (V3 BVP+EDA RF) is supported."
            ),
        )

    # 4. Retrieve stored video result
    stored_video = get_video_result_or_404(request.video_result_id)

    # 5. Validate video task_id presence and exact match with physiology_task_id
    video_task_id = normalize_task_id(stored_video.get("task_id"))
    if video_task_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Video result '{request.video_result_id}' has no task_id. "
                "Task-aware multimodal fusion requires video upload to specify task_id ('T2' or 'T3')."
            ),
        )
    if video_task_id != task_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Task ID mismatch: physiology task is '{task_id}', "
                f"but video result '{request.video_result_id}' belongs to task '{video_task_id}'."
            ),
        )

    # 6. Validate participant matching if provided
    phys_pid = (sess.participant_id or "").strip()
    video_pid = (stored_video.get("participant_id") or "").strip()
    warnings: List[str] = [
        "RF distress scores are uncalibrated experimental estimates. Do not interpret as calibrated probabilities.",
        "Fusion is a fixed heuristic (video 70% / physiology 30%), not validated on clinical populations.",
    ]

    participant_match: Optional[bool] = None
    if phys_pid and video_pid and phys_pid != _DEFAULT_PARTICIPANT_ID and video_pid != _DEFAULT_PARTICIPANT_ID:
        if phys_pid != video_pid:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Participant ID mismatch: physiology session belongs to '{phys_pid}', but video result belongs to '{video_pid}'.",
            )
        participant_match = True
    else:
        participant_match = None
        warnings.append("Participant identity could not be verified from recording metadata.")

    # 7. Extract, validate, and quality-annotate scores (task_mean_distress_score ONLY, no fallback)
    phys_score = _validate_score_bounds(phys_summary.mean_decision_score, "mean_decision_score (physiology)")
    video_score = _validate_score_bounds(stored_video.get("task_mean_distress_score"), "task_mean_distress_score (video)")

    reliable_phys_windows = int(phys_summary.reliable_windows)
    reliable_vid_windows = int(stored_video.get("reliable_windows", 0))
    total_vid_windows = int(stored_video.get("total_windows", 0))
    task_reliable_vid_windows = int(stored_video.get("task_reliable_windows", 0))
    task_total_vid_windows = int(stored_video.get("task_total_windows", 0))

    phys_quality = "OK" if (phys_score is not None and reliable_phys_windows > 0) else "UNAVAILABLE"

    if task_reliable_vid_windows > 0 and video_score is not None:
        vid_quality = "OK"
    elif task_total_vid_windows > 0 and task_reliable_vid_windows == 0:
        vid_quality = "NO_FACE"
    else:
        vid_quality = "UNAVAILABLE"

    # 8. Compute fusion via PhysiologyFirstFusionEngine
    engine = get_fusion_engine()
    engine_result = engine.predict_from_oof(
        physio_prob=phys_score,
        video_prob=video_score,
        physio_quality=phys_quality,
        video_quality=vid_quality,
    )

    public_modality = _map_engine_modality(engine_result.modality)
    blend_weights = [float(engine_result.blend_weights[0]), float(engine_result.blend_weights[1])]

    if public_modality == "INCONCLUSIVE":
        blend_score = None
        experimental_state = "inconclusive"
    else:
        blend_score = round(float(engine_result.probability), 4)
        experimental_state = "distress" if blend_score >= 0.5 else "rest"

    # 9. Thread-safe single-task pairing lock (after engine call succeeds)
    with _VIDEO_STORE_LOCK:
        prior_task = stored_video.get("paired_task")
        if prior_task is None:
            stored_video["paired_task"] = task_id
        elif prior_task != task_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Cross-task pairing conflict: video_result_id '{request.video_result_id}' "
                    f"was already paired with task '{prior_task}' and cannot be re-paired with '{task_id}'."
                ),
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    diagnostic_report = StressDiagnosticEngine.evaluate(
        fusion_score=blend_score,
        physio_prob=phys_score,
        video_prob=video_score,
    )

    return FusionResponse(
        physiology_session_id=sess.session_id,
        physiology_task_id=task_id,
        video_result_id=request.video_result_id,
        physio_score=phys_score,
        physio_quality=phys_quality,
        reliable_physio_windows=reliable_phys_windows,
        score_type_physio=phys_summary.score_type,
        video_score=video_score,
        video_quality=vid_quality,
        reliable_video_windows=reliable_vid_windows,
        total_video_windows=total_vid_windows,
        task_id_video=video_task_id,
        task_reliable_windows=task_reliable_vid_windows,
        task_total_windows=task_total_vid_windows,
        score_type_video=stored_video.get("score_type_video", "uncalibrated_random_forest_probability"),
        blend_weights=blend_weights,
        blend_score=blend_score,
        modality=public_modality,
        experimental_state=experimental_state,
        is_calibrated=False,
        is_clinically_validated=False,
        participant_id_physio=phys_pid,
        participant_id_video=video_pid,
        participant_match=participant_match,
        pairing_user_asserted=True,
        task_pairing_note=(
            f"User asserts that video task '{video_task_id}' corresponds to physiology task '{task_id}'. "
            "Video distress score represents the task-only segment (excluding any resting baseline windows)."
        ),
        latency_ms=latency_ms,
        warnings=warnings,
        scientific_disclaimer=SCIENTIFIC_DISCLAIMER,
        diagnostic=diagnostic_report,
    )
