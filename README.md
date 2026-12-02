# StressSense AI: Multimodal Physiological and Upper-Face Video Stress Recognition System

> **Research Prototype & Safety Disclaimer:** StressSense AI is an experimental research prototype. All scores, classifications, and multimodal fusion outputs are uncalibrated experimental research estimates (`is_calibrated: false`, `is_clinically_validated: false`) and are **not** intended for clinical diagnosis, medical decision-making, or real-time continuous webcam monitoring.

**Repository:** `https://github.com/anshulll19/stress-recognition-project.git` (commit `0bdd1dc`)

---

## Table of Contents

- [1. Overview & Motivation](#1-overview--motivation)
- [2. Key Design Principles & Failure Modes Addressed](#2-key-design-principles--failure-modes-addressed)
- [3. System Architecture](#3-system-architecture)
- [4. Core Pipelines & Models](#4-core-pipelines--models)
- [5. End-to-End Workflow & Pairing Guardrails](#5-end-to-end-workflow--pairing-guardrails)
- [6. Frontend Application & Routes](#6-frontend-application--routes)
- [7. Backend REST API Reference](#7-backend-rest-api-reference)
- [8. Security, Error Handling & Privacy](#8-security-error-handling--privacy)
- [9. Installation & Local Setup](#9-installation--local-setup)
- [10. Model Benchmarks & Evaluation](#10-model-benchmarks--evaluation)
- [11. Testing & Quality Assurance](#11-testing--quality-assurance)
- [12. Deployment, Git Workflow & Limitations](#12-deployment-git-workflow--limitations)
- [13. Contributors](#13-contributors)

---

## 1. Overview & Motivation

**StressSense AI** is a multimodal stress recognition web application that pairs wearable physiological time series—**Blood Volume Pulse (BVP at 64 Hz)** and **Electrodermal Activity (EDA at 4 Hz)**—with **upper-face facial landmark video analysis** (19 MediaPipe Face Landmarker features sampled at 5 FPS across 10-second windows).

Psychological stress affects both autonomic nervous system activity (cardiovascular dynamics and sympathetic sweat-gland arousal) and observable facial behavior (brow tension, eye aperture/blink patterns, and head movement). Relying on a single modality often breaks down when sensors lose contact, motion artifacts corrupt signals, or camera framing becomes partially occluded. StressSense AI addresses these practical challenges through individualized resting-baseline calibration, strict quality gating, quality-aware fallback fusion, and explicit experimental disclaimers.

---

## 2. Key Design Principles & Failure Modes Addressed

Naive stress detection prototypes frequently suffer from four structural flaws that StressSense AI explicitly guards against:

1. **Inter-Individual Baseline Variance:** Resting heart rate and tonic skin conductance vary substantially across individuals; a calm baseline for one person can resemble an elevated state for another. StressSense AI enforces **participant-specific T1 resting baseline calibration** (180 seconds, 31 overlapping 30-second windows) prior to evaluating stressor tasks (`T2` Speech and `T3` Arithmetic).
2. **Silent Failure & Imputation Bias on Poor Quality:** Sensor dropouts (`NaN`, flat-line EDA) or occluded/missing faces in video are often imputed as `0.0` and mislabeled as `"non-stress"` or `REST`. StressSense AI enforces **strict quality gating** ($\ge 80\%$ face detection in 10-second video windows; finite, non-flat BVP/EDA signals) so low-quality windows or modalities abstain (`null` / `INCONCLUSIVE`) instead of fabricating confident predictions.
3. **Incompatible Score Spaces:** Mixing uncalibrated raw SVM decision margins with Random Forest probability-like outputs distorts fusion behavior. Fusion enforces strict score-type whitelisting (`uncalibrated_random_forest_probability`) and `[0, 1]` bounds checks.
4. **Task-Misaligned Multimodal Pairing:** Averaging an entire video (including rest segments) or reusing one video across different physiological tasks (`T2` vs. `T3`) breaks temporal and task alignment. StressSense AI supports baseline window exclusion, requires task tagging (`task_id`), enforces matching tasks during fusion, and locks video reuse across conflicting tasks.

---

## 3. System Architecture

StressSense AI is structured as a decoupled client-server research platform:

- **Frontend SPA (`React 19` + `Vite 8`):** Provides interactive pages for session creation, T1 calibration, T2/T3 physiological inference, video analysis with baseline exclusion, task-aware multimodal fusion, and trend inspection.
- **Unified Backend (`FastAPI` + `Pydantic` + `Uvicorn`):** `backend/main.py` assembles the application by importing `app` from `backend/physiology_api.py` (which mounts `video_router`) and attaching `fusion_router` from `backend/fusion_api.py`, avoiding circular imports while keeping router responsibilities cleanly separated.
- **Core ML & Signal Engines:**
  - `BVPEDARFV3Inference` (22 BVP+EDA features for live fusion-ready physiological inference)
  - `DefensiveInference` (19 EDA features with T1 median/IQR normalization for standalone V5 evaluation)
  - `VideoStressAdapter` (19 upper-face features extracted via MediaPipe Face Landmarker)
  - `PhysiologyFirstFusionEngine` (heuristic `0.30` physiology / `0.70` video blend with quality-aware fallback)
- **Ephemeral In-Memory Stores:** `_SESSION_STORE` (`backend/physiology_api.py`) and `_VIDEO_RESULT_STORE` (`backend/video_api.py`, `VIDEO_STORE_TTL_SECONDS = 3600.0`) manage session and video states in memory under `threading.Lock` guards (`_STORE_LOCK`, `_VIDEO_STORE_LOCK`, `_ENGINE_LOCK`).

---

## 4. Core Pipelines & Models

### 4.1 Physiological Pipeline (`backend/physiology_api.py`)
- **Default Fusion Model — V3 BVP+EDA Random Forest (`models/ubfc_deployment/ubfc_phys_bvp_eda_rf_v3.joblib`):**
  - Uses **22 features** (12 BVP features + 10 EDA features) computed over **30-second windows with a 5-second stride**.
  - Z-scores features per participant against T1 baseline windows (`end_s <= 85s`), requiring a `>= 180s` T1 baseline for calibration and `>= 40s` task windows for `T2` (Speech) and `T3` (Arithmetic) evaluation.
- **Standalone Alternative — V5 EDA-Only RBF-SVM (`models/ubfc_deployment/ubfc_phys_eda_svm_v5.joblib`):**
  - Uses **19 EDA features** normalized with T1 median/IQR statistics.
  - Available for standalone physiological session evaluation (`v5`), but explicitly rejected by the multimodal fusion score-type whitelist.

### 4.2 Upper-Face Video Pipeline (`backend/video_api.py`, `demo/adapters/video_adapter.py`)
- Accepts `.mp4`, `.mov`, and `.m4v` uploads with a minimum duration of **10 seconds** (validated via OpenCV `VideoCapture`).
- Samples frames at **5 FPS** over **10-second windows** and extracts **19 upper-face features** using `models/video_distress_upperface.joblib`.
- Gates windows using a **`>= 0.80` (`>= 80%`) face landmark detection threshold**; unreliable windows abstain rather than defaulting to zero distress.
- Supports optional baseline window exclusion (`rest_start_s`–`rest_end_s` or `rest_video`) and computes task-level summary metrics (`task_mean_distress_score`, `task_reliable_windows`, `task_total_windows`) tagged with `task_id` (`T2` or `T3`).

### 4.3 Multimodal Fusion Pipeline (`backend/fusion_api.py`, `src/multimodal_fusion.py`)
- Combines physiology and upper-face video scores via `PhysiologyFirstFusionEngine` using a fixed **`0.30` physiology / `0.70` video** blend when both modalities are reliable (`OK`).
- Automatically falls back based on modality quality:
  - `FUSED`: both physiology and video `OK` $\rightarrow$ weights `[0.30, 0.70]`
  - `PHYSIO_ONLY`: physiology `OK`, video not `OK` $\rightarrow$ weights `[1.0, 0.0]`
  - `VIDEO_ONLY`: video `OK`, physiology not `OK` $\rightarrow$ weights `[0.0, 1.0]`
  - `INCONCLUSIVE`: neither modality `OK` $\rightarrow$ weights `[0.0, 0.0]`, `blend_score = null`

---

## 5. End-to-End Workflow & Pairing Guardrails

A typical multimodal evaluation flow follows these steps:

1. **Create Session:** Call `POST /api/physiology/sessions` (selecting `v3` for fusion compatibility).
2. **Upload & Calibrate T1 Baseline:** Upload BVP (`64 Hz`) and EDA (`4 Hz`) CSV/JSON data via `/sessions/{id}/baseline` and calibrate via `/sessions/{id}/baseline/calibrate`.
3. **Evaluate Task (`T2` or `T3`):** Run inference on `T2` (Speech) and/or `T3` (Arithmetic) to compute per-window scores and task summary metrics.
4. **Analyze Task Video:** Upload a `.mp4`/`.mov`/`.m4v` file to `POST /api/video/analyze` with `task_id` (`T2` or `T3`) and optional baseline bounds (`rest_start_s`, `rest_end_s`).
5. **Run Fusion:** Submit `POST /api/fusion/analyze` with `physiology_session_id`, `physiology_task_id`, `video_result_id`, and `pairing_user_asserted: true`.

### Server-Side Fusion Guardrails
- **Explicit User Assertion:** Requires `pairing_user_asserted == true` (returns HTTP `400` if omitted/false).
- **Calibrated Session & Task Presence:** Requires a calibrated physiology session and an existing target task summary (HTTP `400` / `404`).
- **Score-Type Whitelisting:** Accepts V3 `uncalibrated_random_forest_probability` scores and rejects V5 or unrecognized score types (HTTP `422`).
- **Task & Participant Alignment:** Requires a non-empty video `task_id` matching `physiology_task_id` and matching non-default `participant_id` values (HTTP `422`).
- **Score Integrity Checks:** Rejects `NaN`, `Inf`, or out-of-range scores outside `[0, 1]` with HTTP `500`.
- **Single-Task Video Lock (`paired_task`):** Atomically records `paired_task` under `_VIDEO_STORE_LOCK` so a video bound to one task cannot be reused for a conflicting task (HTTP `409`).

---

## 6. Frontend Application & Routes

Defined in `frontend/src/App.jsx` and implemented across `frontend/src/pages/` and `frontend/src/lib/api.js`:

| Route | View / Behavior | Purpose |
| :--- | :--- | :--- |
| `/` | `Overview.jsx` | System summary, architecture overview, and research protocol notes |
| `/physiological` | `Physiological.jsx` | Session creation (`v3`/`v5`), T1 upload/calibration, and `T2`/`T3` inference |
| `/video` | `VideoAnalysis.jsx` | Video upload, optional baseline window exclusion, and window-level distress timeline |
| `/multimodal` | `Multimodal.jsx` | Task-matched pairing, user assertion confirmation, and server-side fusion display |
| `/trends` | `Trends.jsx` | Session replay and trend visualization |
| `/facial` | Redirect to `/video` | Permanent route redirect to the video analysis view |

`Multimodal.jsx` uses a `useRef` request-generation counter and `lastEvaluatedKeyRef` to avoid duplicate React StrictMode requests and ignore out-of-order async responses, while surfacing uncalibrated/experimental badges and task-mismatch warnings.

---

## 7. Backend REST API Reference

| Method & Endpoint | Description | Module |
| :--- | :--- | :--- |
| `GET /api/physiology/health` | Checks availability and validity of V3 and V5 model artifacts | `backend/physiology_api.py` |
| `POST /api/physiology/sessions` | Creates a new physiology session (`v3` or `v5`) | `backend/physiology_api.py` |
| `POST /api/physiology/sessions/{id}/baseline` | Uploads T1 BVP and EDA baseline signals | `backend/physiology_api.py` |
| `POST /api/physiology/sessions/{id}/baseline/calibrate` | Fits participant-specific T1 baseline statistics | `backend/physiology_api.py` |
| `POST /api/physiology/sessions/{id}/tasks/T2` | Runs Speech (`T2`) physiological stress inference | `backend/physiology_api.py` |
| `POST /api/physiology/sessions/{id}/tasks/T3` | Runs Arithmetic (`T3`) physiological stress inference | `backend/physiology_api.py` |
| `GET /api/physiology/sessions/{id}/status` | Returns current session calibration and task state | `backend/physiology_api.py` |
| `GET /api/physiology/sessions/{id}/summary` | Returns aggregated task summary metrics and quality info | `backend/physiology_api.py` |
| `DELETE /api/physiology/sessions/{id}` | Removes a session from `_SESSION_STORE` | `backend/physiology_api.py` |
| `GET /api/video/health` | Validates upper-face video model availability | `backend/video_api.py` |
| `POST /api/video/analyze` | Processes uploaded video and stores task-level distress score | `backend/video_api.py` |
| `POST /api/fusion/analyze` | Executes validated server-side multimodal fusion | `backend/fusion_api.py` |

### Status Code Conventions
- **`200 OK`:** Successful operation or fusion response (including `latency_ms`, `modality`, `blend_weights`, `blend_score`, and disclaimers).
- **`400 Bad Request`:** Missing `pairing_user_asserted` confirmation or uncalibrated physiology session.
- **`404 Not Found`:** Unknown or expired `session_id` or `video_result_id`.
- **`409 Conflict`:** Video already paired to a different task (`paired_task` conflict).
- **`422 Unprocessable Entity`:** Unsupported or missing `task_id`, task mismatch, participant mismatch, non-whitelisted/V5 score type, partial baseline bounds, or zero detected faces.
- **`500 Internal Server Error`:** Corrupted (`NaN`, `Inf`, or out-of-bounds `[0, 1]`) internal scores.

---

## 8. Security, Error Handling & Privacy

- **CORS Allowlisting:** Configured via the `CORS_ORIGINS` environment variable in `backend/physiology_api.py`.
- **Sanitized Error Responses:** `sanitize_error_message()` and global exception handling prevent leaking internal stack traces or filesystem paths.
- **Strict Schema & Bounds Validation:** Pydantic models (`FusionRequest`, `FusionResponse`), file extension checks, duration checks, and numerical finiteness/range checks protect downstream inference.
- **Ephemeral Handling & TTL:** Uploaded temporary video files are cleaned up in `finally` blocks right after feature extraction, and in-memory video results automatically expire after 1 hour (`3600.0` seconds). No external database is used to persist biometric or video records.

---

## 9. Installation & Local Setup

### Prerequisites
- **Python:** `3.12.13` (tested in `./venv`) with `pip`
- **Node.js & npm:** For building and running the React 19 + Vite 8 frontend

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone [https://github.com/anshulll19/stress-recognition-project.git](https://github.com/anshulll19/stress-recognition-project.git)
cd stress-recognition-project

# 2. Create virtual environment and install backend dependencies
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

# 3. Start the unified FastAPI backend server
./venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
