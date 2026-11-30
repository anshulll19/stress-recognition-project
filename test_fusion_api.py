"""
test_fusion_api.py
==================

Integration tests for server-side multimodal fusion endpoint and schemas.
Validates:
- Group A: Both modalities reliable (FUSED [0.30, 0.70])
- Group B: Quality-aware fallback (PHYSIO_ONLY, VIDEO_ONLY, INCONCLUSIVE)
- Group C: V5 and unknown score-type rejection (HTTP 422)
- Group D: User pairing assertion enforcement (HTTP 400)
- Group E: Participant mismatch enforcement (HTTP 422)
- Group F: Data integrity & corrupted score validation (HTTP 500)
- Group G: Missing session and video IDs (HTTP 404)
- Group H: Cross-task reuse warning tracking
"""

import time
import pytest
from fastapi import HTTPException

from backend.schemas.fusion import FusionRequest, FusionResponse
from backend.fusion_api import analyze_multimodal, get_fusion_engine
from backend.physiology_api import SessionState, _SESSION_STORE, _STORE_LOCK
from backend.video_api import _VIDEO_RESULT_STORE, _VIDEO_STORE_LOCK
from backend.schemas.physiology import TaskSummaryMetrics


@pytest.fixture(autouse=True)
def clean_stores():
    """Ensure clean stores before each test."""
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
        is_nan = score is not None and (isinstance(score, float) and score != score)
        stress_count = 0 if is_nan else int(reliable_windows * score)
        summary = TaskSummaryMetrics(
            task_id=task_id,
            task_name="Speech task",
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
    score=0.60,
    reliable_windows=8,
    total_windows=10,
):
    """Helper to inject a stored video result into store."""
    payload = {
        "video_result_id": video_id,
        "created_at": time.time(),
        "participant_id": participant_id,
        "total_windows": total_windows,
        "reliable_windows": reliable_windows,
        "unreliable_windows": total_windows - reliable_windows,
        "mean_distress_score": score,
        "task_mean_distress_score": score,
        "score_type_video": "uncalibrated_random_forest_probability",
        "paired_tasks": set(),
    }
    with _VIDEO_STORE_LOCK:
        _VIDEO_RESULT_STORE[video_id] = payload
    return payload


# ============================================================================
# Group A: Both Modalities Reliable -> FUSED [0.30, 0.70]
# ============================================================================

def test_fusion_both_modalities_reliable():
    create_test_physiology_session(score=0.40)
    create_test_video_result(score=0.80)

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
    expected_blend = round(0.30 * 0.40 + 0.70 * 0.80, 4)  # 0.12 + 0.56 = 0.68
    assert res.blend_score == expected_blend
    assert res.experimental_state == "distress"
    assert res.is_calibrated is False
    assert res.is_clinically_validated is False
    assert res.participant_match is True
    assert res.pairing_user_asserted is True


# ============================================================================
# Group B: Fallback Branches
# ============================================================================

def test_fallback_physio_only_when_video_no_face():
    create_test_physiology_session(score=0.35)
    create_test_video_result(score=None, reliable_windows=0, total_windows=10)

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


def test_fallback_video_only_when_physio_unavailable():
    # Session where task abstained (mean_decision_score is None)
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
    # Both degraded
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

    create_test_video_result(score=None, reliable_windows=0, total_windows=10)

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
# Group H: Cross-Task Reuse Warning
# ============================================================================

def test_cross_task_reuse_warning():
    create_test_physiology_session(task_id="T2")
    # Also add T3 to the same session
    with _STORE_LOCK:
        sess = _SESSION_STORE["sess_test_01"]
        sess.task_summaries["T3"] = TaskSummaryMetrics(
            task_id="T3",
            task_name="Arithmetic task",
            participant_id="s10",
            total_windows=31,
            reliable_windows=31,
            unreliable_windows=0,
            mean_decision_score=0.65,
            score_type="uncalibrated_random_forest_probability",
        )
    create_test_video_result()

    req_t2 = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T2",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res_t2 = analyze_multimodal(req_t2)
    assert not any("Cross-task pairing alert" in w for w in res_t2.warnings)

    # Now pair the SAME video result with T3
    req_t3 = FusionRequest(
        physiology_session_id="sess_test_01",
        physiology_task_id="T3",
        video_result_id="vid_test_01",
        pairing_user_asserted=True,
    )
    res_t3 = analyze_multimodal(req_t3)
    assert any("Cross-task pairing alert" in w for w in res_t3.warnings)
