import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  AlertCircle,
  FileVideo,
  Columns2,
  Upload,
} from "lucide-react";
import DecisionPanel from "../components/DecisionPanel";
import FusionTimeline from "../components/FusionTimeline";
import data from "../content/fusion/aligned.json";
import summary from "../content/fusion/summary.json";
import {
  createPhysiologySession,
  uploadPhysiologyBaseline,
  calibratePhysiologyBaseline,
  runPhysiologyTask,
  analyzeVideo,
  analyzeMultimodal,
} from "../lib/api";
import styles from "./Multimodal.module.css";

const SUBJECTS = Object.keys(data.subjects);
const TOTAL_WINDOWS = Object.values(data.subjects).reduce(
  (n, rows) => n + rows.length,
  0,
);
const pct = (v) =>
  v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`;
const num = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(3));

const SUMMARY_COLUMNS = [
  ["method", "Method"],
  ["n_subjects", "Subjects"],
  ["bacc_mean", "BAcc"],
  ["bacc_sd", "BAcc SD"],
  ["macro_f1_mean", "Macro-F1"],
  ["macro_f1_sd", "F1 SD"],
  ["auc_mean", "AUC"],
  ["auc_sd", "AUC SD"],
  ["auc_ci_lo", "AUC CI low"],
  ["auc_ci_hi", "AUC CI high"],
];

export default function Multimodal() {
  const [activeTab, setActiveTab] = useState("live"); // "live" | "replay"

  // ==========================================
  // LIVE MULTIMODAL INGESTION STATE
  // ==========================================
  // Left: Physiology Live State

  const physModel = "v3"; // production model; V5 removed from the multimodal workflow
  const [physT1Bvp, setPhysT1Bvp] = useState(null);
  const [physT1Eda, setPhysT1Eda] = useState(null);
  const [physTaskBvp, setPhysTaskBvp] = useState(null);
  const [physTaskEda, setPhysTaskEda] = useState(null);
  const [physTaskId, setPhysTaskId] = useState("T2");
  const [physResult, setPhysResult] = useState(null);
  const [physLoading, setPhysLoading] = useState(false);
  const [physError, setPhysError] = useState(null);

  // Right: Video Live State
  const [videoFile, setVideoFile] = useState(null);
  const [videoTaskId, setVideoTaskId] = useState("T2");
  const [videoResult, setVideoResult] = useState(null);
  const [videoResultId, setVideoResultId] = useState(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoError, setVideoError] = useState(null);

  // User pairing assertion checkbox for server-side multimodal fusion
  const [pairingUserAsserted, setPairingUserAsserted] = useState(false);

  // Server-side Multimodal Fusion State
  const [fusionResult, setFusionResult] = useState(null);
  const [fusionLoading, setFusionLoading] = useState(false);
  const [fusionError, setFusionError] = useState(null);

  // Monotonic generation counter and deduplication key ref
  const requestGenRef = useRef(0);
  const lastEvaluatedKeyRef = useRef(null);

  // ==========================================
  // REPLAY STATE (Legacy Aligned Benchmark)
  // ==========================================
  const [replaySubject, setReplaySubject] = useState(SUBJECTS[0]);
  const physParticipant =
    localStorage.getItem("participantId") || "runtime_user";
  const [win, setWin] = useState(0);

  const rows = useMemo(
    () =>
      data.subjects[replaySubject].map((values) =>
        Object.fromEntries(data.columns.map((c, i) => [c, values[i]])),
      ),
    [replaySubject],
  );

  const row = rows[Math.min(win, rows.length - 1)];
  const detection = row.detection_fraction ?? 1;
  const faceOk = detection >= 0.8;
  const truth = row.y_true;

  // Handlers for Live Physiology
  const handleRunLivePhysiology = async (e) => {
    e.preventDefault();
    if (!physT1Bvp || !physT1Eda || !physTaskBvp || !physTaskEda) {
      setPhysError(
        "Please select T1 Baseline BVP/EDA files and Task BVP/EDA files.",
      );
      return;
    }
    setPhysLoading(true);
    setPhysError(null);
    try {
      // Create session
      const sess = await createPhysiologySession({
        participantId: physParticipant,
        modelVersion: physModel,
      });
      // Upload baseline & calibrate
      await uploadPhysiologyBaseline({
        sessionId: sess.session_id,
        bvpFile: physT1Bvp,
        edaFile: physT1Eda,
      });
      await calibratePhysiologyBaseline(sess.session_id);
      // Run task
      const taskRes = await runPhysiologyTask({
        sessionId: sess.session_id,
        taskId: physTaskId,
        bvpFile: physTaskBvp,
        edaFile: physTaskEda,
      });
      setPhysResult(taskRes);
    } catch (err) {
      setPhysError(err.message);
    } finally {
      setPhysLoading(false);
    }
  };

  // Handlers for Live Video
  const handleRunLiveVideo = async (e) => {
    e.preventDefault();
    if (!videoFile) {
      setVideoError("Please select an MP4 or MOV video file.");
      return;
    }
    setVideoLoading(true);
    setVideoError(null);
    try {
      const vRes = await analyzeVideo({
        videoFile,
        participantId: physParticipant,
        taskId: videoTaskId,
      });
      setVideoResult(vRes);
      setVideoResultId(vRes?.video_result_id || null);
    } catch (err) {
      setVideoError(err.message);
    } finally {
      setVideoLoading(false);
    }
  };

  // Chart data formatting
  const livePhysChart = useMemo(() => {
    if (!physResult || !physResult.windows) return [];
    return physResult.windows.map((w) => ({
      name: `W${w.window_index}`,
      score: w.decision_score,
      state: w.prediction === 1 ? "STRESS" : "REST",
      fill: w.prediction === 1 ? "#d63b3b" : "#1fae5b",
    }));
  }, [physResult]);

  const liveVideoChart = useMemo(() => {
    if (!videoResult || !videoResult.windows) return [];
    return videoResult.windows.map((w) => ({
      name: `W${w.window_index}`,
      score: w.reliable ? w.distress_score : null,
      marker: w.reliable ? null : 0.05,
      reliable: w.reliable,
      fill: !w.reliable
        ? "#b8aed8"
        : w.distress_score >= 0.5
          ? "#d63b3b"
          : "#1fae5b",
    }));
  }, [videoResult]);

  // Combined Assessment derivations (rule-based modality agreement, strictly no score fusion/averaging)
  const physSummary = physResult?.summary;
  const physReliable = physSummary?.reliable_windows ?? 0;
  const physTotal = physSummary?.total_windows ?? 0;

  const physAssessment = useMemo(() => {
    if (!physResult || physError || !physSummary || physReliable === 0) {
      return {
        state: "Unavailable",
        label: "Unavailable",
        reliable: physReliable,
        total: physTotal,
      };
    }
    const stressPct = physSummary.stress_percentage ?? 0;
    const isDistress = stressPct >= 50;
    return {
      state: isDistress ? "Distress" : "Rest",
      label: isDistress ? "Distress" : "Rest",
      reliable: physReliable,
      total: physTotal,
    };
  }, [physResult, physError, physSummary, physReliable, physTotal]);

  const returnedVideoTaskId = videoResult?.task_id ?? null;
  const taskMismatch = videoTaskId !== physTaskId;

  const vidReliable = videoResult?.reliable_windows ?? 0;
  const vidTotal = videoResult?.total_windows ?? 0;

  const videoAssessment = useMemo(() => {
    if (!videoResult || videoError || vidReliable === 0) {
      return {
        state: "Unavailable",
        label: "Unavailable",
        reliable: vidReliable,
        total: vidTotal,
      };
    }
    const reliableWindows = (videoResult.windows || []).filter(
      (w) => w.reliable,
    );
    if (reliableWindows.length === 0) {
      return {
        state: "Unavailable",
        label: "Unavailable",
        reliable: 0,
        total: vidTotal,
      };
    }
    const distressCount = reliableWindows.filter(
      (w) =>
        String(w.predicted_state).toLowerCase() === "distress" ||
        w.predicted_class === 1,
    ).length;
    const isDistress = distressCount > reliableWindows.length / 2;
    return {
      state: isDistress ? "Distress" : "Rest",
      label: isDistress ? "Distress" : "Rest",
      reliable: reliableWindows.length,
      total: vidTotal,
    };
  }, [videoResult, videoError, vidReliable, vidTotal]);

  const agreementSummary = useMemo(() => {
    const p = physAssessment.state;
    const v = videoAssessment.state;
    if (p === "Unavailable" && v === "Unavailable") {
      return { text: "No result available", tone: "neutral" };
    }
    if (p === "Unavailable" || v === "Unavailable") {
      return { text: "Only one modality available", tone: "info" };
    }
    if (p === "Distress" && v === "Distress") {
      return { text: "Both modalities indicate distress", tone: "distress" };
    }
    if (p === "Rest" && v === "Rest") {
      return { text: "Both modalities indicate rest", tone: "rest" };
    }
    return {
      text: "Modalities disagree. Interpret with caution",
      tone: "warn",
    };
  }, [physAssessment.state, videoAssessment.state]);

  const allWarnings = useMemo(() => {
    const list = [];
    if (physResult?.warnings && Array.isArray(physResult.warnings)) {
      physResult.warnings.forEach((w) => list.push(`Physiology: ${w}`));
    }
    if (
      physResult?.session_warnings &&
      Array.isArray(physResult.session_warnings)
    ) {
      physResult.session_warnings.forEach((w) => list.push(`Physiology: ${w}`));
    }
    if (videoResult?.warnings && Array.isArray(videoResult.warnings)) {
      videoResult.warnings.forEach((w) => list.push(`Video: ${w}`));
    }
    if (fusionResult?.warnings && Array.isArray(fusionResult.warnings)) {
      fusionResult.warnings.forEach((w) => list.push(`Fusion: ${w}`));
    }
    return list;
  }, [physResult, videoResult, fusionResult]);

  // Reset fusion results when input modalities or task selection change
  useEffect(() => {
    setFusionResult(null);
    setFusionError(null);
    lastEvaluatedKeyRef.current = null;
  }, [physResult, videoResultId, physTaskId, physModel]);

  // Server-side Multimodal Fusion Trigger with Monotonic Generation Counter
  const runFusion = useCallback(async () => {
    if (
      !physResult ||
      !videoResultId ||
      physModel !== "v3" ||
      !pairingUserAsserted ||
      taskMismatch
    ) {
      return;
    }

    const currentGen = ++requestGenRef.current;
    setFusionLoading(true);
    setFusionError(null);

    try {
      const res = await analyzeMultimodal({
        physiologySessionId: physResult.session_id,
        physiologyTaskId: physTaskId,
        videoResultId,
        pairingUserAsserted,
      });

      // Discard stale responses if a newer request was dispatched
      if (currentGen !== requestGenRef.current) return;
      setFusionResult(res);
    } catch (err) {
      // Reset lastEvaluatedKeyRef on failure for the newest request only so retry can occur
      if (currentGen === requestGenRef.current) {
        lastEvaluatedKeyRef.current = null;
        setFusionError(err.message);
      }
    } finally {
      if (currentGen === requestGenRef.current) {
        setFusionLoading(false);
      }
    }
  }, [
    physResult,
    videoResultId,
    physTaskId,
    physModel,
    pairingUserAsserted,
    taskMismatch,
  ]);

  // Deduplicated trigger key (safeguards against React StrictMode development double-fires)
  const currentInputKey = [
    physResult?.session_id || "",
    physTaskId || "",
    videoResultId || "",
    physModel || "",
    pairingUserAsserted ? "asserted" : "unasserted",
  ].join("::");

  useEffect(() => {
    if (
      !physResult ||
      !videoResultId ||
      physModel !== "v3" ||
      !pairingUserAsserted ||
      taskMismatch
    ) {
      return;
    }
    if (lastEvaluatedKeyRef.current === currentInputKey) {
      return;
    }
    lastEvaluatedKeyRef.current = currentInputKey;
    runFusion();
  }, [
    currentInputKey,
    runFusion,
    physResult,
    videoResultId,
    physModel,
    pairingUserAsserted,
    taskMismatch,
  ]);

  return (
    <div className={styles.page}>
      <header className={styles.head}>
        <div>
          <h1 className={styles.title}>Multimodal Signal Comparison</h1>
          <p className={styles.sub}>
            Independent side-by-side evaluation of cardiovascular physiology and
            upper-face video affect
          </p>
        </div>
        <span className={styles.badge}>
          {activeTab === "live"
            ? "Live Modality Ingestion"
            : "Replay (historical LSTM results)"}
        </span>
      </header>

      {/* Mode Navigation Toggle */}
      <div className={styles.tabToggle}>
        <button
          type="button"
          className={`${styles.toggleBtn} ${activeTab === "live" ? styles.toggleBtnActive : ""}`}
          onClick={() => setActiveTab("live")}
        >
          Live Multimodal Analysis
        </button>
        <button
          type="button"
          className={`${styles.toggleBtn} ${activeTab === "replay" ? styles.toggleBtnActive : ""}`}
          onClick={() => setActiveTab("replay")}
        >
          Replay (historical LSTM results)
        </button>
      </div>

      {activeTab === "live" ? (
        <>


          {/* Side-by-side Live Ingestion Columns */}
          <div className={styles.sideBySideGrid}>
            {/* Left Column: Live Physiology Result */}
            <section className={styles.card}>
              <div className={styles.colHeader}>
                <h2 className={styles.sectionTitle}>
                  Live Physiology Modality
                </h2>
                <span className={`${styles.modalityTag} ${styles.physioTag}`}>
                  BVP (64 Hz) + EDA (4 Hz)
                </span>
              </div>
              <p className={styles.sub} style={{ marginBottom: "1rem" }}>
                Deployed runtime pipeline: 30 s temporal windows with 5 s
                sliding stride.
              </p>

              <form onSubmit={handleRunLivePhysiology}>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: "0.5rem",
                  }}
                >
                  <div className={styles.field}>
                    <span className={styles.label}>Participant ID</span>
                    <div
                      className={styles.select}
                      style={{
                        borderRadius: "14px",
                        border: "1px solid rgba(255,255,255,0.9)",
                        background: "rgba(255,255,255,0.7)",
                        boxShadow: "inset 0 0 10px rgba(255,255,255,0.35)",
                      }}
                    >
                      {physParticipant}
                    </div>
                  </div>
                  <div className={styles.field}>
                    <span className={styles.label}>Model</span>
                    <div
                      className={styles.select}
                      style={{
                        borderRadius: "14px",
                        border: "1px solid rgba(255,255,255,0.9)",
                        background: "rgba(255,255,255,0.7)",
                        boxShadow: "inset 0 0 10px rgba(255,255,255,0.35)",
                      }}
                    >
                      V3 Random Forest (production)
                    </div>
                  </div>
                </div>

                <label
                  className={styles.field}
                  style={{ marginTop: "0.75rem" }}
                >
                  <span className={styles.label}>Physiology Task</span>
                  <select
                    className={styles.select}
                    value={physTaskId}
                    onChange={(e) => setPhysTaskId(e.target.value)}
                  >
                    <option value="T2">T2 — Speech</option>
                    <option value="T3">T3 — Mental Arithmetic</option>
                  </select>
                </label>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: "0.5rem",
                    marginTop: "0.75rem",
                  }}
                >
                  <label className={styles.dropArea}>
                    <Upload size={18} color="#0e9f8e" />
                    <span className={styles.dropText}>T1 BVP (≥180s)</span>
                    <small>{physT1Bvp ? physT1Bvp.name : "Select CSV"}</small>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setPhysT1Bvp(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>
                  <label className={styles.dropArea}>
                    <Upload size={18} color="#0e9f8e" />
                    <span className={styles.dropText}>T1 EDA (≥180s)</span>
                    <small>{physT1Eda ? physT1Eda.name : "Select CSV"}</small>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setPhysT1Eda(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: "0.5rem",
                    marginTop: "0.75rem",
                  }}
                >
                  <label className={styles.dropArea}>
                    <Upload size={18} color="#0e9f8e" />
                    <span className={styles.dropText}>
                      {physTaskId} BVP (≥40s)
                    </span>
                    <small>
                      {physTaskBvp ? physTaskBvp.name : "Select CSV"}
                    </small>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setPhysTaskBvp(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>
                  <label className={styles.dropArea}>
                    <Upload size={18} color="#0e9f8e" />
                    <span className={styles.dropText}>
                      {physTaskId} EDA (≥40s)
                    </span>
                    <small>
                      {physTaskEda ? physTaskEda.name : "Select CSV"}
                    </small>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setPhysTaskEda(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>
                </div>

                <button
                  type="submit"
                  className={styles.btnAction}
                  disabled={
                    physLoading ||
                    !physT1Bvp ||
                    !physT1Eda ||
                    !physTaskBvp ||
                    !physTaskEda
                  }
                >
                  {physLoading
                    ? "Calibrating & Evaluating…"
                    : "Run Live Physiology Inference"}
                </button>
              </form>

              {physError && (
                <div
                  className={styles.callout}
                  style={{
                    background: "#fde6e6",
                    color: "#d63b3b",
                    marginTop: "0.75rem",
                  }}
                >
                  <strong>Error:</strong> {physError}
                </div>
              )}

              {physResult && (
                <div style={{ marginTop: "1rem" }}>
                  <div className={styles.metrics}>
                    <div className={styles.card} style={{ padding: "0.75rem" }}>
                      <p className={styles.metricLabel}>Dominant State</p>
                      <p
                        className={styles.metricValue}
                        data-tone={
                          physResult.summary?.dominant_state === "distress"
                            ? "high"
                            : "good"
                        }
                      >
                        {physResult.summary?.dominant_state?.toUpperCase()}
                      </p>
                      <p className={styles.metricNote}>
                        {physResult.summary?.stress_percentage?.toFixed(1)}%
                        Distress
                      </p>
                    </div>
                    <div className={styles.card} style={{ padding: "0.75rem" }}>
                      <p className={styles.metricLabel}>Mean Decision Score</p>
                      <p className={styles.metricValue}>
                        {num(physResult.summary?.mean_decision_score)}
                      </p>
                      <p className={styles.metricNote}>
                        {physModel === "v3" ? "Vote Score (0-1)" : "SVM Margin"}
                      </p>
                    </div>
                  </div>

                  <div style={{ height: "200px", marginTop: "1rem" }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={livePhysChart}>
                        <CartesianGrid stroke="#e9e9f1" vertical={false} />
                        <XAxis dataKey="name" stroke="#6b6b7b" />
                        <YAxis
                          stroke="#6b6b7b"
                          domain={
                            physModel === "v3" ? [0, 1] : ["auto", "auto"]
                          }
                        />
                        <Tooltip formatter={(v) => [num(v), "Score"]} />
                        <ReferenceLine
                          y={physModel === "v3" ? 0.5 : 0.0}
                          stroke="#d63b3b"
                          strokeDasharray="3 3"
                        />
                        <Bar dataKey="score" isAnimationActive={false}>
                          {livePhysChart.map((e, idx) => (
                            <Cell key={`phys-${idx}`} fill={e.fill} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </section>

            {/* Right Column: Live Video Result */}
            <section className={styles.card}>
              <div className={styles.colHeader}>
                <h2 className={styles.sectionTitle}>Live Video Modality</h2>
                <span className={`${styles.modalityTag} ${styles.videoTag}`}>
                  Upper-Face (19 Feat · 5 FPS)
                </span>
              </div>
              <p className={styles.sub} style={{ marginBottom: "1rem" }}>
                Deployed runtime pipeline: 10 s non-overlapping windows (speech
                confound isolated).
              </p>

              <form onSubmit={handleRunLiveVideo}>
                <label
                  className={styles.field}
                  style={{ marginBottom: "0.75rem" }}
                >
                  <span className={styles.label}>Video Task</span>
                  <select
                    className={styles.select}
                    value={videoTaskId}
                    onChange={(e) => setVideoTaskId(e.target.value)}
                  >
                    <option value="T2">T2 — Speech</option>
                    <option value="T3">T3 — Mental Arithmetic</option>
                  </select>
                </label>
                <label
                  className={styles.dropArea}
                  style={{ minHeight: "155px" }}
                >
                  <FileVideo size={28} color="#6d57d8" />
                  <span className={styles.dropText}>
                    Target Video Recording (.mp4, .mov)
                  </span>
                  <small>
                    {videoFile
                      ? videoFile.name
                      : "Select video recording (≥10s)"}
                  </small>
                  <input
                    type="file"
                    accept=".mp4,.mov,.m4v"
                    onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
                    style={{ display: "none" }}
                  />
                </label>

                <button
                  type="submit"
                  className={styles.btnAction}
                  disabled={videoLoading || !videoFile}
                >
                  {videoLoading
                    ? "Tracking Landmarks & Scoring…"
                    : "Run Live Video Analysis"}
                </button>
              </form>

              {videoError && (
                <div
                  className={styles.callout}
                  style={{
                    background: "#fde6e6",
                    color: "#d63b3b",
                    marginTop: "0.75rem",
                  }}
                >
                  <strong>Error:</strong> {videoError}
                </div>
              )}

              {videoResult && (
                <div style={{ marginTop: "1rem" }}>
                  <div className={styles.metrics}>
                    <div className={styles.card} style={{ padding: "0.75rem" }}>
                      <p className={styles.metricLabel}>
                        Session Distress Score
                      </p>
                      <p
                        className={styles.metricValue}
                        data-tone={
                          videoResult.session_summary.mean_distress_score ===
                          null
                            ? undefined
                            : videoResult.session_summary.mean_distress_score >=
                                0.5
                              ? "high"
                              : "good"
                        }
                      >
                        {num(videoResult.session_summary.mean_distress_score)}
                      </p>
                      <p className={styles.metricNote}>
                        {videoResult.reliable_windows} /{" "}
                        {videoResult.total_windows} Reliable
                      </p>
                      <p className={styles.metricNote}>
                        Task returned by backend:{" "}
                        {returnedVideoTaskId ?? "none"}
                      </p>
                    </div>
                    <div className={styles.card} style={{ padding: "0.75rem" }}>
                      <p className={styles.metricLabel}>
                        Quality Gating (≥80%)
                      </p>
                      <p
                        className={styles.metricValue}
                        data-tone={
                          videoResult.unreliable_windows === 0 ? "good" : "warn"
                        }
                      >
                        {videoResult.unreliable_windows === 0
                          ? "100% Valid"
                          : `${videoResult.unreliable_windows} Unreliable`}
                      </p>
                      <p className={styles.metricNote}>
                        Unreliable windows marked unavailable
                      </p>
                    </div>
                  </div>

                  <div style={{ height: "200px", marginTop: "1rem" }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={liveVideoChart}>
                        <CartesianGrid stroke="#e9e9f1" vertical={false} />
                        <XAxis dataKey="name" stroke="#6b6b7b" />
                        <YAxis
                          stroke="#6b6b7b"
                          domain={[0, 1]}
                          ticks={[0, 0.5, 1]}
                        />
                        <Tooltip
                          formatter={(v, name, item) => {
                            if (!item.payload.reliable) {
                              return [
                                "Unavailable (<80% face quality)",
                                "Distress Score",
                              ];
                            }
                            return [num(v), "Distress Score"];
                          }}
                        />
                        <ReferenceLine
                          y={0.5}
                          stroke="#d63b3b"
                          strokeDasharray="3 3"
                        />
                        <Bar dataKey="score" isAnimationActive={false}>
                          {liveVideoChart.map((e, idx) => (
                            <Cell key={`vid-${idx}`} fill={e.fill} />
                          ))}
                        </Bar>
                        <Bar
                          dataKey="marker"
                          fill="#b8aed8"
                          isAnimationActive={false}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* Third Panel: Combined Assessment (agreement summary) */}
          {(physResult || videoResult) && (
            <section className={styles.assessmentPanel}>
              <div className={styles.colHeader}>
                <h2 className={styles.sectionTitle}>
                  Combined Assessment (agreement summary)
                </h2>
                <span className={styles.badge}>Independent Agreement</span>
              </div>

              <div className={styles.assessmentRow}>
                <div className={styles.modalityBadgeGroup}>
                  <span className={styles.modalityLabel}>Physiology:</span>
                  <span
                    className={styles.stateBadge}
                    data-state={physAssessment.state.toLowerCase()}
                  >
                    {physAssessment.label}
                  </span>
                  <span className={styles.windowCount}>
                    ({physAssessment.reliable} / {physAssessment.total} reliable
                    windows)
                  </span>
                </div>

                <div className={styles.modalityBadgeGroup}>
                  <span className={styles.modalityLabel}>Video:</span>
                  <span
                    className={styles.stateBadge}
                    data-state={videoAssessment.state.toLowerCase()}
                  >
                    {videoAssessment.label}
                  </span>
                  <span className={styles.windowCount}>
                    ({videoAssessment.reliable} / {videoAssessment.total}{" "}
                    reliable windows)
                  </span>
                </div>
              </div>

              <div
                className={styles.agreementBox}
                data-tone={agreementSummary.tone}
                style={{ borderRadius: "14px" }}
              >
                <p className={styles.agreementText}>{agreementSummary.text}</p>
              </div>

              {allWarnings.length > 0 && (
                <div
                  className={styles.warningList}
                  style={{ borderRadius: "14px" }}
                >
                  <div className={styles.warningHeader}>
                    <AlertCircle size={16} />
                    <span>API Diagnostics & Warnings:</span>
                  </div>
                  <ul>
                    {allWarnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              <p className={styles.assessmentFootnote}>
                Not paired: modalities shown independently. This is an agreement
                summary, not a fused or validated score. Fusion is future
                research work.
              </p>
            </section>
          )}

          {/* Weighted Blend (heuristic) Card */}
          <section className={styles.blendCard}>
            <div className={styles.colHeader}>
              <h2 className={styles.sectionTitle}>
                Weighted Blend (heuristic)
              </h2>
              <span className={styles.badge}>
                {fusionResult?.blend_weights
                  ? `${fusionResult.blend_weights[1].toFixed(2)} Video + ${fusionResult.blend_weights[0].toFixed(2)} Physiology (applied by server)`
                  : "Weights shown after fusion runs"}
              </span>
            </div>

            <div className={styles.pairingCheckboxRow}>
              <label className={styles.checkboxLabel}>
                <input
                  type="checkbox"
                  checked={pairingUserAsserted}
                  onChange={(e) => setPairingUserAsserted(e.target.checked)}
                />
                <span>
                  I assert that these recordings are from the same participant
                  and task
                </span>
              </label>
              <span
                className={
                  pairingUserAsserted
                    ? styles.pairingVerifiedBadge
                    : styles.pairingWarningBadge
                }
              >
                {pairingUserAsserted
                  ? "User-asserted pairing"
                  : "Unasserted pairing"}
              </span>
            </div>

            {taskMismatch ? (
              <div
                className={styles.blendUnavailable}
                style={{ borderLeftColor: "#e53e3e" }}
              >
                <p style={{ color: "#e53e3e", margin: 0, fontWeight: 700 }}>
                  Fusion blocked: task mismatch. Physiology task is {physTaskId}
                  , video task is {videoTaskId}. Select the same task for both
                  to enable fusion.
                </p>
              </div>
            ) : !pairingUserAsserted ? (
              <div className={styles.blendUnavailable}>
                Blend unavailable: pairing unasserted. Confirm user assertion
                that both recordings belong to the same participant and task to
                calculate multimodal blend.
              </div>
            ) : fusionLoading ? (
              <div className={styles.blendUnavailable}>
                Computing server-side multimodal fusion...
              </div>
            ) : fusionError ? (
              <div
                className={styles.blendUnavailable}
                style={{ borderLeftColor: "#e53e3e" }}
              >
                <p style={{ color: "#e53e3e", margin: 0, fontWeight: 700 }}>
                  Fusion Error: {fusionError}
                </p>
                <button
                  type="button"
                  style={{
                    marginTop: "0.5rem",
                    padding: "0.3rem 0.7rem",
                    cursor: "pointer",
                    borderRadius: "10px",
                  }}
                  onClick={() => {
                    lastEvaluatedKeyRef.current = null;
                    runFusion();
                  }}
                >
                  Retry Evaluation
                </button>
              </div>
            ) : fusionResult ? (
              <div>
                <div className={styles.blendResultRow}>
                  <div
                    className={styles.card}
                    style={{ padding: "0.75rem 1.25rem", minWidth: "160px" }}
                  >
                    <p className={styles.metricLabel}>Server Fused Score</p>
                    <p
                      className={styles.metricValue}
                      data-tone={
                        fusionResult.blend_score !== null &&
                        fusionResult.blend_score >= 0.5
                          ? "high"
                          : "good"
                      }
                    >
                      {fusionResult.blend_score !== null
                        ? num(fusionResult.blend_score)
                        : "Unavailable"}
                    </p>
                  </div>
                  <div className={styles.blendInputs}>
                    <span className={styles.blendInputChip}>
                      Modality: <strong>{fusionResult.modality}</strong>
                    </span>
                    <span className={styles.blendInputChip}>
                      State: <strong>{fusionResult.experimental_state}</strong>
                    </span>
                    <span className={styles.blendInputChip}>
                      Video ({fusionResult.blend_weights[1].toFixed(2)}):{" "}
                      <strong>{num(fusionResult.video_score)}</strong>
                    </span>
                    <span className={styles.blendInputChip}>
                      Physiology V3 ({fusionResult.blend_weights[0].toFixed(2)}
                      ): <strong>{num(fusionResult.physio_score)}</strong>
                    </span>
                  </div>
                </div>

                <p
                  style={{
                    fontSize: "0.82rem",
                    color: "var(--ink-2)",
                    margin: "0.75rem 0 0.25rem",
                  }}
                >
                  ℹ️ <strong>Recording scope:</strong> Video score covers the
                  entire uploaded video duration (
                  {fusionResult.reliable_video_windows}/
                  {fusionResult.total_video_windows} reliable windows).
                  Physiology score evaluates task{" "}
                  {fusionResult.physiology_task_id} alone.
                </p>

                <div style={{ marginTop: "0.5rem" }}>
                  <button
                    type="button"
                    style={{
                      padding: "0.3rem 0.75rem",
                      fontSize: "0.82rem",
                      cursor: "pointer",
                      borderRadius: "10px",
                    }}
                    onClick={() => {
                      lastEvaluatedKeyRef.current = null;
                      runFusion();
                    }}
                  >
                    Re-evaluate Blend
                  </button>
                </div>

                {fusionResult?.diagnostic && (
                  <div
                    style={{
                      borderLeft: `6px solid ${fusionResult.diagnostic.hex_color}`,
                      background: "rgba(255, 255, 255, 0.04)",
                      borderRadius: "12px",
                      padding: "1.25rem",
                      marginTop: "1.25rem",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: "0.75rem",
                        flexWrap: "wrap",
                      }}
                    >
                      <h3 style={{ margin: 0 }}>{fusionResult.diagnostic.level}</h3>
                      <span
                        style={{
                          background: fusionResult.diagnostic.hex_color,
                          color: "#000",
                          fontWeight: 700,
                          padding: "0.25rem 0.75rem",
                          borderRadius: "999px",
                          fontSize: "0.85rem",
                        }}
                      >
                        {fusionResult.diagnostic.severity_code} •{" "}
                        {fusionResult.diagnostic.score_percent}%
                      </span>
                    </div>

                    <p style={{ marginTop: "0.75rem", opacity: 0.9 }}>
                      {fusionResult.diagnostic.summary}
                    </p>

                    <ul>
                      {fusionResult.diagnostic.physiological_indicators.map(
                        (item, idx) => (
                          <li key={idx}>{item}</li>
                        )
                      )}
                    </ul>

                    <div
                      style={{
                        marginTop: "1rem",
                        padding: "1rem",
                        background: "rgba(0, 0, 0, 0.12)",
                        borderRadius: "8px",
                      }}
                    >
                      <strong>
                        Prescribed Protocol:{" "}
                        {fusionResult.diagnostic.recommended_breathing.name}
                      </strong>
                      <div style={{ fontSize: "0.95rem", margin: "0.35rem 0" }}>
                        Pattern:{" "}
                        {fusionResult.diagnostic.recommended_breathing.pattern} (
                        {fusionResult.diagnostic.recommended_breathing.cycles}{" "}
                        cycles)
                      </div>
                      <p style={{ fontSize: "0.88rem", opacity: 0.85, margin: "0.5rem 0" }}>
                        {fusionResult.diagnostic.recommended_breathing.mechanism}
                      </p>
                      <ul style={{ marginBottom: 0 }}>
                        {fusionResult.diagnostic.secondary_actions.map(
                          (act, idx) => (
                            <li key={idx}>{act}</li>
                          )
                        )}
                      </ul>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className={styles.blendUnavailable}>
                Upload both physiology baseline/task and video to compute
                server-side multimodal fusion.
              </div>
            )}

            <p className={styles.assessmentFootnote}>
              {fusionResult?.scientific_disclaimer ||
                "Weighted blend is a heuristic integration. Historical multimodal benchmarks evaluated an offline TCN-LSTM model and are not validation of this live Random Forest fusion pipeline. Research prototype, not a clinical diagnostic system."}
            </p>
          </section>
        </>
      ) : (
        /* ==========================================
           REPLAY MODE (Historical Aligned Benchmark)
           ========================================== */
        <>
          <div
            className={styles.callout}
            style={{
              border: "2px solid #fff",
              borderRadius: "18px",
              boxShadow: "0 10px 24px rgba(18, 58, 143, 0.16)",
              background: "var(--accent-soft)",
              margin: "0.5rem 0",
            }}
          >
            <strong>Replay Notice:</strong> Synchronized offline benchmark
            predictions (10s non-overlapping windows) evaluated on UBFC-Phys
            with an offline TCN-LSTM model. These historical results are not
            validation of the live Random Forest fusion pipeline.
          </div>

          <section
            className={styles.controls}
            style={{ gridTemplateColumns: "1.2fr 2fr" }}
          >
            <label className={styles.field}>
              <span className={styles.label}>
                Participant ({SUBJECTS.length} Aligned Cohort)
              </span>
              <select
                className={styles.select}
                value={replaySubject}
                onChange={(e) => {
                  setReplaySubject(e.target.value);
                  setWin(0);
                }}
              >
                {SUBJECTS.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>

            <label className={styles.field}>
              <span className={styles.label}>
                Synchronized Window{" "}
                <span className={styles.rangeVal}>{win}</span>
              </span>
              <input
                className={styles.range}
                type="range"
                min={0}
                max={rows.length - 1}
                value={win}
                onChange={(e) => setWin(Number(e.target.value))}
              />
            </label>
          </section>

          <section className={styles.metrics}>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Physiology Distress Score</p>
              <p className={styles.metricValue}>{num(row.p_physio)}</p>
              <p className={styles.metricNote}>Primary Signal Branch</p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Video Distress Score</p>
              <p className={styles.metricValue}>
                {num(row.p_video_upperface ?? row.p_video)}
              </p>
              <p className={styles.metricNote}>Upper-Face Action Units</p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Fixed Blend (p_blend_0.3)</p>
              <p className={styles.metricValue}>{num(row["p_blend_0.3"])}</p>
              <p className={styles.metricNote}>0.30 Physio + 0.70 Video</p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Ground Truth</p>
              <p className={styles.metricValue}>
                {truth === 1 ? "Stress" : "Rest"}
              </p>
              <p
                className={styles.metricNote}
                data-tone={
                  row.y_true === (row.p_physio >= 0.5 ? 1 : 0) ? "good" : "high"
                }
              >
                {row.y_true === (row.p_physio >= 0.5 ? 1 : 0)
                  ? "✓ MATCH"
                  : "✗ MISMATCH"}
              </p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Face Detection Quality</p>
              <p className={styles.metricValue}>
                {Math.round(detection * 100)}%
              </p>
              <p
                className={styles.metricNote}
                data-tone={faceOk ? "good" : "high"}
              >
                {faceOk ? "SATISFACTORY (≥80%)" : "DEGRADED (<80%)"}
              </p>
            </div>
          </section>

          <DecisionPanel row={row} />

          <FusionTimeline
            rows={rows}
            current={Math.min(win, rows.length - 1)}
          />

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>
              Late Fusion Benchmark Across {SUBJECTS.length} Participants (
              {TOTAL_WINDOWS} Windows)
            </h2>
            <p className={styles.sub}>
              Historical offline benchmark. It does not validate the live Random
              Forest fusion pipeline.
            </p>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    {SUMMARY_COLUMNS.map(([key, label]) => (
                      <th key={key}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {summary.map((r) => (
                    <tr key={r.method}>
                      {SUMMARY_COLUMNS.map(([key]) => (
                        <td key={key}>
                          {key === "method" || key === "n_subjects"
                            ? r[key]
                            : num(r[key])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
