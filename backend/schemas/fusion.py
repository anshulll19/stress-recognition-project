"""
fusion.py
=========

Pydantic schemas for multimodal stress recognition fusion.
Validates session-backed physiology results with server-stored video results.
Enforces that user pairing is explicitly asserted.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class BreathingProtocolSchema(BaseModel):
    """Paced breathing protocol recommended for a diagnostic tier."""
    name: str
    pattern: str
    inhale_sec: float
    hold_in_sec: float
    exhale_sec: float
    hold_out_sec: float
    cycles: int
    duration_sec: int
    mechanism: str


class DiagnosticSchema(BaseModel):
    """Structured diagnostic tier and regulation guidance derived from fusion output."""
    score_normalized: float
    score_percent: float
    tier_id: int
    level: str
    severity_code: str
    hex_color: str
    summary: str
    physiological_indicators: List[str]
    recommended_breathing: BreathingProtocolSchema
    secondary_actions: List[str]


class FusionRequest(BaseModel):
    """Payload to fuse a calibrated physiology task with a stored video result."""
    physiology_session_id: str = Field(..., min_length=1, description="Active physiology session identifier")
    physiology_task_id: str = Field(..., description="Target task to fuse: 'T2' or 'T3'")
    video_result_id: str = Field(..., min_length=1, description="Server-side stored video result ID")
    pairing_user_asserted: bool = Field(..., description="User explicit assertion that physiology and video are from the same recording session")

    @field_validator("physiology_task_id")
    @classmethod
    def validate_task_id(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in {"T2", "T3"}:
            raise ValueError("physiology_task_id must be 'T2' or 'T3'")
        return v


class FusionResponse(BaseModel):
    """Standardized response from the multimodal fusion engine."""
    physiology_session_id: str
    physiology_task_id: str
    video_result_id: str

    physio_score: Optional[float] = Field(None, description="Mean uncalibrated RF distress score in [0, 1]")
    physio_quality: str = Field(..., description="'OK' or 'UNAVAILABLE'")
    reliable_physio_windows: int
    score_type_physio: str = "uncalibrated_random_forest_probability"

    video_score: Optional[float] = Field(None, description="Mean upper-face RF distress score in [0, 1]")
    video_quality: str = Field(..., description="'OK', 'NO_FACE', or 'UNAVAILABLE'")
    reliable_video_windows: int
    total_video_windows: int
    task_id_video: str = Field(..., description="Task identifier stored with the video result ('T2' or 'T3')")
    task_reliable_windows: int = Field(..., description="Reliable non-baseline windows in the video task segment")
    task_total_windows: int = Field(..., description="Total non-baseline windows in the video task segment")
    score_type_video: str = "uncalibrated_random_forest_probability"

    blend_weights: List[float] = Field(..., description="[w_physio, w_video] actually applied")
    blend_score: Optional[float] = Field(None, description="Heuristic fused score; null if INCONCLUSIVE")
    modality: str = Field(..., description="'FUSED', 'PHYSIO_ONLY', 'VIDEO_ONLY', or 'INCONCLUSIVE'")

    experimental_state: str = Field(..., description="'distress', 'rest', or 'inconclusive'")
    is_calibrated: bool = False
    is_clinically_validated: bool = False

    participant_id_physio: str
    participant_id_video: str
    participant_match: Optional[bool] = None
    pairing_user_asserted: bool = True
    task_pairing_note: str

    latency_ms: float
    warnings: List[str] = Field(default_factory=list)
    scientific_disclaimer: str
    diagnostic: Optional[DiagnosticSchema] = None
