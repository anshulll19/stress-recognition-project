"""
test_fusion_api.py
==================

Integration tests for server-side multimodal fusion endpoint, task-aware video endpoint, and schemas.
Validates:
- Group A: Both modalities reliable (FUSED [0.30, 0.70]) for T2/T2 and T3/T3
- Group B: Quality-aware fallback (PHYSIO_ONLY, VIDEO_ONLY, INCONCLUSIVE)
- Group C: V5 and unknown score-type rejection (HTTP 422)
- Group D: User pairing assertion enforcement (HTTP 400)
- Group E: Participant mismatch enforcement (HTTP 422)
- Group F: Data integrity & corrupted score validation (HTTP 500)
- Group G: Missing session and video IDs (HTTP 404)
- Group H: Task-aware pairing, idempotency, 409 conflict, baseline exclusion, and validation (HTTP 422/409)
"""

import asyncio
import io
import time
import pytest
from fastapi import HTTPException, UploadFile

from backend.schemas.fusion import FusionRequest, FusionResponse
from backend.fusion_api import analyze_multimodal, get_fusion_engine
from backend.physiology_api import SessionState, _SESSION_STORE, _STORE_LOCK
from backend.video_api import (
    _VIDEO_RESULT_STORE,
    _VIDEO_STORE_LOCK,
    analyze_video,
    normalize_task_id,
)
from backend.schemas.physiology import TaskSummaryMetrics


_UNSET = object()


@pytest.fixture(autouse=True)
def clean_stores():
    """Ensure clean stores before and after each test."""
    with _STORE_LOCK:
        _SESSION_STORE.clear()
    with _VIDEO_STORE_LOCK:
        _VIDEO_RESULT_STORE.clear()
    yield
    with _STORE_LOCK:
        _SESSION_STORE.clear()
    with _VIDEO_STORE_LOCK:
        _VIDEO_RESULT_STORE.clear()


def create_test_physiology_session(
    session_id="sess_test_01",
    participant_id="s10",
    task_id="T2",
    score=0.45,
    score_type="uncalibrated_random_forest_probability",
    reliable_windows=31,
    calibrated=True,
):
    """Helper to inject a calibrated physiology session into store."""
    sess = SessionState(session_id=session_id, participant_id=participant_id, model_version="v3")
    sess.is_calibrated = calibrated
    if calibrated and score is not None:
        is_nan = isinstance(score, float) and score != score
        stress_count = 0 if is_nan else int(reliable_windows * score)
        summary = TaskSummaryMetrics(
            task_id=task_id,
            task_name="Speech task" if task_id == "T2" else "Arithmetic task",
            participant_id=participant_id,
            total_windows=reliable_windows,
            reliable_windows=reliable_windows,
            unreliable_windows=0,
            stress_windows=stress_count,
            non_stress_windows=reliable_windows - stress_count,
            stress_percentage=0.0 if is_nan else (score * 100.0),
            mean_decision_score=score,
            score_type=score_type,
            probability_calibrated=False,
        )
        sess.task_summaries[task_id] = summary
    with _STORE_LOCK:
        _SESSION_STORE[session_id] = sess
    return sess


def create_test_video_result(
    video_id="vid_test_01",
    participant_id="s10",
    task_id="T2",
    score=0.60,
    task_score=_UNSET,
    reliable_windows=8,
    total_windows=10,
    task_reliable_windows=None,
    task_total_windows=None,
    paired_task=None,
):
    """Helper to inject a stored video result into store."""
    resolved_task_score = score if task_score is _UNSET else task_score
    resolved_task_rel = reliable_windows if task_reliable_windows is None else task_reliable_windows
    resolved_task_tot = total_windows if task_total_windows is None else task_total_windows
    payload = {
        "video_result_id": video_id,
        "created_at": time.time(),
        "participant_id": participant_id,
        "task_id": task_id,
        "total_windows": total_windows,
        "reliable_windows": reliable_windows,
        "unreliable_windows": total_windows - reliable_windows,
        "task_total_windows": resolved_task_tot,
        "task_reliable_windows": resolved_task_rel,
        "mean_distress_score": score,
        "task_mean_distress_score": resolved_task_score,
        "score_type_video": "uncalibrated_random_forest_probability",
        "paired_task": paired_task,
    }
    with _VIDEO_STORE_LOCK:
        _VIDEO_RESULT_STORE[video_id] = payload
    return payload


# ============================================================================
# Group A: Both Modalities Reliable -> FUSED [0.30, 0.70]
# ============================================================================

def test_fusion_both_modalities_reliable_t2():
    create_test_physiology_session(task_id="T2", score=0.40)
    create_test_video_result(task_id="T2", score=0.90, task_score=0.80, task_reliable_windows=6, task_total_windows=8)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert isinstance(res, FusionResponse)
    assert res.modality == "FUSED"
    assert res.blend_weights == [0.30, 0.70]
    # Uses task_score (0.80), not whole-video mean (0.90)
    expected_blend = round(0.30 * 0.40 + 0.70 * 0.80, 4)
    assert res.video_score == 0.80
    assert res.blend_score == expected_blend
    assert res.experimental_state == "distress"
    assert res.task_id_video == "T2"
    assert res.task_reliable_windows == 6
    assert res.task_total_windows == 8
    assert res.is_calibrated is False
    assert res.is_clinically_validated is False
    assert res.participant_match is True
    assert res.pairing_user_asserted is True


def test_fusion_both_modalities_reliable_t3():
    create_test_physiology_session(task_id="T3", score=0.20)
    create_test_video_result(task_id="T3", score=0.30, task_score=0.50, task_reliable_windows=7, task_total_windows=7)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T3",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert res.modality == "FUSED"
    assert res.blend_weights == [0.30, 0.70]
    assert res.video_score == 0.50
    assert res.blend_score == round(0.30 * 0.20 + 0.70 * 0.50, 4)
    assert res.task_id_video == "T3"


# ============================================================================
# Group B: Fallback Branches
# ============================================================================

def test_fallback_physio_only_when_video_no_face():
    create_test_physiology_session(score=0.35)
    create_test_video_result(score=None, task_score=None, reliable_windows=0, total_windows=10, task_reliable_windows=0, task_total_windows=10)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert res.modality == "PHYSIO_ONLY"
    assert res.blend_weights == [1.0, 0.0]
    assert res.blend_score == 0.35
    assert res.experimental_state == "rest"
    assert res.video_quality == "NO_FACE"


def test_fallback_physio_only_when_task_score_missing_no_fallback_to_mean():
    create_test_physiology_session(score=0.35)
    # mean_distress_score is 0.85, but task_mean_distress_score is None -> must NOT fallback to 0.85
    create_test_video_result(
        score=0.85,
        task_score=None,
        reliable_windows=5,
        total_windows=10,
        task_reliable_windows=5,
        task_total_windows=5,
    )

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert res.modality == "PHYSIO_ONLY"
    assert res.blend_weights == [1.0, 0.0]
    assert res.video_quality == "UNAVAILABLE"
    assert res.video_score is None
    assert res.blend_score == 0.35


def test_fallback_video_only_when_physio_unavailable():
    sess = SessionState(session_id="sess_test_01", participant_id="s10", model_version="v3")
    sess.is_calibrated = True
    summary = TaskSummaryMetrics(
        task_id="T2",
        task_name="Speech task",
        participant_id="s10",
        total_windows=0,
        reliable_windows=0,
        unreliable_windows=0,
        mean_decision_score=None,
        score_type="uncalibrated_random_forest_probability",
    )
    sess.task_summaries["T2"] = summary
    with _STORE_LOCK:
        _SESSION_STORE["sess_test_01"] = sess

    create_test_video_result(score=0.72, reliable_windows=5, total_windows=6)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert res.modality == "VIDEO_ONLY"
    assert res.blend_weights == [0.0, 1.0]
    assert res.blend_score == 0.72
    assert res.experimental_state == "distress"
    assert res.physio_quality == "UNAVAILABLE"


def test_fallback_inconclusive_when_both_degraded():
    sess = SessionState(session_id="sess_test_01", participant_id="s10", model_version="v3")
    sess.is_calibrated = True
    summary = TaskSummaryMetrics(
        task_id="T2",
        task_name="Speech task",
        participant_id="s10",
        total_windows=0,
        reliable_windows=0,
        unreliable_windows=0,
        mean_decision_score=None,
        score_type="uncalibrated_random_forest_probability",
    )
    sess.task_summaries["T2"] = summary
    with _STORE_LOCK:
        _SESSION_STORE["sess_test_01"] = sess

    create_test_video_result(score=None, task_score=None, reliable_windows=0, total_windows=10, task_reliable_windows=0, task_total_windows=10)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)

    assert res.modality == "INCONCLUSIVE"
    assert res.blend_weights == [0.0, 0.0]
    assert res.blend_score is None
    assert res.experimental_state == "inconclusive"


# ============================================================================
# Group C: Whitelist Enforcement (Reject V5 and Unknown Score Types)
# ============================================================================

def test_reject_v5_score_type():
    create_test_physiology_session(score_type="raw_svm_decision_function", score=5.2)
    create_test_video_result()

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 422
    assert "Only 'uncalibrated_random_forest_probability'" in exc_info.value.detail


def test_reject_unknown_score_type():
    create_test_physiology_session(score_type="unknown_neural_network_margin", score=0.88)
    create_test_video_result()

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 422


# ============================================================================
# Group D: User Pairing Assertion Enforcement
# ============================================================================

def test_reject_unasserted_pairing():
    create_test_physiology_session()
    create_test_video_result()

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=False,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 400
    assert "requires user assertion" in exc_info.value.detail


# ============================================================================
# Group E: Participant Mismatch Enforcement
# ============================================================================

def test_reject_participant_mismatch():
    create_test_physiology_session(participant_id="s10")
    create_test_video_result(participant_id="s11")

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 422
    assert "Participant ID mismatch" in exc_info.value.detail


def test_allow_default_runtime_user_with_warning():
    create_test_physiology_session(participant_id="s10")
    create_test_video_result(participant_id="runtime_user")

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res = analyze_multimodal(req)
    assert res.participant_match is None
    assert any("Participant identity could not be verified" in w for w in res.warnings)


# ============================================================================
# Group F: Corrupted Scores Trigger HTTP 500 Data Integrity Error
# ============================================================================

def test_corrupted_nan_score_raises_500():
    create_test_physiology_session(score=float("nan"))
    create_test_video_result(score=0.5)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 500
    assert "Data integrity error" in exc_info.value.detail


def test_corrupted_video_task_score_raises_500_and_does_not_record_pairing():
    create_test_physiology_session(score=0.45)
    create_test_video_result(task_score=float("inf"))

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 500
    assert _VIDEO_RESULT_STORE["vid_test_01"]["paired_task"] is None


def test_corrupted_out_of_bounds_score_raises_500():
    create_test_physiology_session(score=1.05)
    create_test_video_result(score=0.5)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 500
    assert "outside [0.0, 1.0]" in exc_info.value.detail


# ============================================================================
# Group G: Missing Session or Video Result ID (HTTP 404)
# ============================================================================

def test_nonexistent_session_raises_404():
    create_test_video_result()
    req = FusionRequest(
        physiology_session_id="nonexistent_sess",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 404


def test_nonexistent_video_result_raises_404():
    create_test_physiology_session()
    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="nonexistent_vid",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 404


# ============================================================================
# Group H: Task-Aware Pairing, Idempotency, 409 Conflict, and Video Validation
# ============================================================================

@pytest.mark.parametrize("phys_task,vid_task", [("T2", "T3"), ("T3", "T2")])
def test_task_mismatch_rejected_422(phys_task, vid_task):
    create_test_physiology_session(task_id=phys_task)
    create_test_video_result(task_id=vid_task)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id=phys_task,
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 422
    assert "Task ID mismatch" in exc_info.value.detail


def test_missing_video_task_id_rejected_422():
    create_test_physiology_session(task_id="T2")
    create_test_video_result(task_id=None)

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req)
    assert exc_info.value.status_code == 422
    assert "has no task_id" in exc_info.value.detail


def test_same_video_same_task_is_idempotent():
    create_test_physiology_session(task_id="T2")
    create_test_video_result(task_id="T2")

    req = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res1 = analyze_multimodal(req)
    res2 = analyze_multimodal(req)
    assert res1.blend_score == res2.blend_score
    assert _VIDEO_RESULT_STORE["vid_test_01"]["paired_task"] == "T2"


def test_cross_task_reuse_rejected_409():
    create_test_physiology_session(task_id="T2")
    # Simulate a video record already paired with T3
    create_test_video_result(task_id="T2", paired_task="T3")

    req_t2 = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    with pytest.raises(HTTPException) as exc_info:
        analyze_multimodal(req_t2)
    assert exc_info.value.status_code == 409
    assert "Cross-task pairing conflict" in exc_info.value.detail
    assert _VIDEO_RESULT_STORE["vid_test_01"]["paired_task"] == "T3"


def test_normalize_task_id_unsupported_raises_422():
    assert normalize_task_id(None) is None
    assert normalize_task_id("  ") is None
    assert normalize_task_id("t2") == "T2"
    assert normalize_task_id(" T3 ") == "T3"

    with pytest.raises(HTTPException) as exc_info:
        normalize_task_id("T4")
    assert exc_info.value.status_code == 422


def test_partial_baseline_inputs_raise_422():
    dummy_upload = UploadFile(filename="sample.mp4", file=io.BytesIO(b"dummy"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            analyze_video(
                video=dummy_upload,
                rest_start_s=0.0,
                rest_end_s=None,
                task_id="T2",
            )
        )
    assert exc_info.value.status_code == 422


def test_analyze_video_baseline_exclusion_computes_task_only_score(monkeypatch):
    class _DummyExtractor:
        target_fps = 5.0
        window_duration = 10.0

    class _DummyAdapter:
        extractor = _DummyExtractor()

        def process_video(self, path, participant_id=None):
            return {
                "window_predictions": [
                    {
                        "window_index": 0,
                        "start_s": 0.0,
                        "end_s": 10.0,
                        "detection_fraction": 1.0,
                        "reliable": True,
                        "stress_probability_score": 0.10,
                        "smoothed_probability_score": 0.10,
                        "prediction": 0,
                    },
                    {
                        "window_index": 1,
                        "start_s": 10.0,
                        "end_s": 20.0,
                        "detection_fraction": 1.0,
                        "reliable": True,
                        "stress_probability_score": 0.70,
                        "smoothed_probability_score": 0.70,
                        "prediction": 1,
                    },
                    {
                        "window_index": 2,
                        "start_s": 20.0,
                        "end_s": 30.0,
                        "detection_fraction": 1.0,
                        "reliable": True,
                        "stress_probability_score": 0.90,
                        "smoothed_probability_score": 0.90,
                        "prediction": 1,
                    },
                ]
            }

    monkeypatch.setattr("backend.video_api.get_video_adapter", lambda: _DummyAdapter())
    monkeypatch.setattr(
        "backend.video_api._validate_video_file",
        lambda file_path, filename: {"fps": 30.0, "nframes": 900.0, "duration": 30.0},
    )

    dummy_upload = UploadFile(filename="sample.mp4", file=io.BytesIO(b"fake-video-bytes"))
    res = asyncio.run(
        analyze_video(
            video=dummy_upload,
            rest_start_s=0.0,
            rest_end_s=10.0,
            rest_video=None,
            participant_id="s10",
            task_id="t2",
        )
    )

    assert res["task_id"] == "T2"
    assert res["total_windows"] == 3
    assert res["reliable_windows"] == 3
    assert res["task_total_windows"] == 2
    assert res["task_reliable_windows"] == 2
    # Whole-video mean = (0.1 + 0.7 + 0.9)/3 = 0.5667; task-only mean = (0.7 + 0.9)/2 = 0.80
    assert res["session_summary"]["mean_distress_score"] == 0.5667
    assert res["session_summary"]["task_mean_distress_score"] == 0.8
    stored = _VIDEO_RESULT_STORE[res["video_result_id"]]
    assert stored["task_id"] == "T2"
    assert stored["task_mean_distress_score"] == 0.8
    assert stored["task_reliable_windows"] == 2
    assert stored["task_total_windows"] == 2
    assert stored["paired_task"] is None
