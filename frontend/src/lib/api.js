/**
 * API client for the Stress Recognition backend service (Physiology and Video).
 */

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function parseApiError(response) {
  if (response.status === 404) {
    return "Session expired, start again.";
  }
  let errorDetail = `HTTP ${response.status}: ${response.statusText}`;
  try {
    const errJson = await response.json();
    if (errJson.detail) {
      errorDetail =
        typeof errJson.detail === "string"
          ? errJson.detail
          : JSON.stringify(errJson.detail);
    } else if (errJson.message) {
      errorDetail = errJson.message;
    }
  } catch {
    // Keep default status text
  }
  return errorDetail;
}

/**
 * Health check for the physiology backend.
 */
export async function checkPhysiologyHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/physiology/health`);
    if (!response.ok) {
      throw new Error(await parseApiError(response));
    }
    return await response.json();
  } catch (err) {
    return {
      status: "unreachable",
      error: err.message,
    };
  }
}

/**
 * Initialize an isolated session for a participant (V3 Random Forest or V5 SVM).
 */
export async function createPhysiologySession({
  participantId,
  modelVersion = "v3",
  notes = "",
}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/physiology/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant_id: participantId,
        model_version: modelVersion,
        notes,
      }),
    });
  } catch (networkError) {
    throw new Error(
      `Cannot connect to physiology backend at ${API_BASE_URL}. Ensure uvicorn server is running.`,
    );
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return await response.json();
}

/**
 * Upload Task 1 (Rest) baseline BVP and EDA CSV files (>=180s required).
 */
export async function uploadPhysiologyBaseline({
  sessionId,
  bvpFile,
  edaFile,
  bvpFs = 64.0,
  edaFs = 4.0,
}) {
  const formData = new FormData();
  formData.append("bvp_file", bvpFile);
  formData.append("eda_file", edaFile);
  formData.append("bvp_fs", String(bvpFs));
  formData.append("eda_fs", String(edaFs));

  let response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/physiology/sessions/${sessionId}/baseline`,
      {
        method: "POST",
        body: formData,
      },
    );
  } catch (networkError) {
    throw new Error(
      `Network failure uploading T1 baseline to ${API_BASE_URL}.`,
    );
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return await response.json();
}

/**
 * Calibrate participant baseline from uploaded T1 data.
 */
export async function calibratePhysiologyBaseline(sessionId) {
  let response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/physiology/sessions/${sessionId}/baseline/calibrate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      },
    );
  } catch (networkError) {
    throw new Error(`Network failure during baseline calibration.`);
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return await response.json();
}

/**
 * Run task inference for Task 2 (Speech) or Task 3 (Arithmetic) (>=40s required).
 */
export async function runPhysiologyTask({
  sessionId,
  taskId, // "T2" or "T3"
  bvpFile,
  edaFile,
  bvpFs = 64.0,
  edaFs = 4.0,
}) {
  const formData = new FormData();
  formData.append("bvp_file", bvpFile);
  formData.append("eda_file", edaFile);
  formData.append("bvp_fs", String(bvpFs));
  formData.append("eda_fs", String(edaFs));

  let response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/physiology/sessions/${sessionId}/tasks/${taskId}`,
      {
        method: "POST",
        body: formData,
      },
    );
  } catch (networkError) {
    throw new Error(`Network failure during ${taskId} task inference.`);
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return await response.json();
}

/**
 * Fetch recording-level session summary and reactivity profile.
 */
export async function getPhysiologySummary(sessionId) {
  let response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/physiology/sessions/${sessionId}/summary`,
    );
  } catch (networkError) {
    throw new Error(`Network failure retrieving session summary.`);
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return await response.json();
}

/**
 * Health check for the video analysis endpoint.
 */
export async function checkVideoHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/video/health`);
    if (!response.ok) {
      throw new Error(await parseApiError(response));
    }
    return await response.json();
  } catch (err) {
    return {
      status: "unreachable",
      error: err.message,
    };
  }
}

/**
 * Analyze an uploaded video file with upper-face MediaPipe landmark extraction (19 features, 5 FPS, 10s windows).
 */
export async function analyzeVideo({
  videoFile,
  restStartSec = null,
  restEndSec = null,
  restVideoFile = null,
  participantId = "runtime_user",
  taskId = null,
}) {
  const formData = new FormData();
  formData.append("video", videoFile);
  formData.append("participant_id", participantId);
  if (taskId) formData.append("task_id", taskId);

  if (
    restStartSec !== null &&
    restStartSec !== undefined &&
    restStartSec !== ""
  ) {
    formData.append("rest_start_s", String(restStartSec));
  }

  if (restEndSec !== null && restEndSec !== undefined && restEndSec !== "") {
    formData.append("rest_end_s", String(restEndSec));
  }

  if (restVideoFile) {
    formData.append("rest_video", restVideoFile);
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/video/analyze`, {
      method: "POST",
      body: formData,
    });
  } catch (networkError) {
    throw new Error(
      `Cannot connect to backend server at ${API_BASE_URL}. Ensure uvicorn server is running.`,
    );
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  return await response.json();
}

/**
 * Perform server-side multimodal stress fusion.
 */
export async function analyzeMultimodal({
  physiologySessionId,
  physiologyTaskId,
  videoResultId,
  pairingUserAsserted = true,
}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/fusion/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        physiology_session_id: physiologySessionId,
        physiology_task_id: physiologyTaskId,
        video_result_id: videoResultId,
        pairing_user_asserted: pairingUserAsserted,
      }),
    });
  } catch (networkError) {
    throw new Error(
      `Cannot connect to fusion backend at ${API_BASE_URL}. Ensure uvicorn server is running.`,
    );
  }

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  return await response.json();
}
