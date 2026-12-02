import { useEffect, useMemo, useState } from "react";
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
  AlertTriangle,
  CheckCircle2,
  FileText,
  RefreshCw,
  Upload,
} from "lucide-react";
import SignalChart from "../components/SignalChart";
import OtherCohort from "../components/OtherCohort";
import index from "../content/physio/index.json";
import {
  createPhysiologySession,
  uploadPhysiologyBaseline,
  calibratePhysiologyBaseline,
  runPhysiologyTask,
  getPhysiologySummary,
} from "../lib/api";
import styles from "./Physiological.module.css";

const loaders = import.meta.glob("../content/physio/p*.json");

const TASKS = {
  1: "T1 — Rest (Baseline)",
  2: "T2 — Speech Preparation / Public Speaking",
  3: "T3 — Mental Arithmetic Stress",
};

const DATASETS = [
  {
    id: "ubfc",
    label: "UBFC-Phys (BVP + EDA · 56 Participants · 30 s windows, 5 s stride)",
  },
  {
    id: "wesad",
    label: "WESAD (Wrist BVP · Empatica E4 · 15 Subjects · 60 s Windows)",
  },
];

const pct = (v) => `${(v * 100).toFixed(1)}%`;
const isFlat = (s) => s === null || s < 1e-7;
const fixed = (v) => (v === null ? "n/a" : v.toFixed(4));
const num = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(4));

function BarRow({ label, value, tone }) {
  return (
    <div className={styles.bar}>
      <div className={styles.barHead}>
        <span>{label}</span>
        <strong>{pct(value)}</strong>
      </div>
      <div className={styles.track}>
        <div
          className={styles.fill}
          data-tone={tone}
          style={{ width: `${value * 100}%` }}
        />
      </div>
    </div>
  );
}

export default function Physiological() {
  // Navigation between Live Pipeline and Replay mode
  const [activeTab, setActiveTab] = useState("live"); // "live" | "replay"

  // ==========================================
  // LIVE INFERENCE STATE
  // ==========================================
  const [participantId, setParticipantId] = useState(
    () => localStorage.getItem("participantId") || "",
  );
  const [modelVersion, setModelVersion] = useState("v3"); // "v3" | "v5"

  // Files
  const [t1BvpFile, setT1BvpFile] = useState(null);
  const [t1EdaFile, setT1EdaFile] = useState(null);
  const [taskBvpFile, setTaskBvpFile] = useState(null);
  const [taskEdaFile, setTaskEdaFile] = useState(null);
  const [activeTaskId, setActiveTaskId] = useState("T2"); // "T2" | "T3"

  // Execution & Status
  const [session, setSession] = useState(null);
  const [calibrationData, setCalibrationData] = useState(null);
  const [taskResult, setTaskResult] = useState(null);
  const [summaryData, setSummaryData] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // ==========================================
  // REPLAY STATE (Legacy LSTM)
  // ==========================================
  const [dataset, setDataset] = useState("ubfc");
  const [replayParticipant, setReplayParticipant] = useState(
    index.participants[0],
  );
  const [replayModel, setReplayModel] = useState(
    index.models.includes("LSTM") ? "LSTM" : index.models[0],
  );
  const [win, setWin] = useState(0);
  const [loaded, setLoaded] = useState({ participant: null, data: null });
  const replayData =
    loaded.participant === replayParticipant ? loaded.data : null;

  useEffect(() => {
    let alive = true;
    loaders[`../content/physio/p${replayParticipant}.json`]().then((m) => {
      if (alive) setLoaded({ participant: replayParticipant, data: m.default });
    });
    return () => {
      alive = false;
    };
  }, [replayParticipant]);

  const replayTotal = replayData ? replayData.windows.length : 0;
  const rw = replayData ? replayData.windows[win] : null;
  const rBvpData = useMemo(
    () => (rw ? rw.bvp.map((v, i) => ({ t: i / 32, v })) : []),
    [rw],
  );
  const rEdaData = useMemo(
    () => (rw ? rw.eda.map((v, i) => ({ t: i / 4, v })) : []),
    [rw],
  );
  const rPred = rw ? rw.pred[replayModel] : null;
  const rStress = rPred ? rPred.p : null;
  const rMatch = rPred && rw ? rPred.c === rw.label : null;
  const rBvpFlat = rw ? isFlat(rw.bvpStd) : false;
  const rEdaFlat = rw ? isFlat(rw.edaStd) : false;
  const rValid = !(rBvpFlat || rEdaFlat);
  const rTruth = rw ? (rw.label === 1 ? "STRESS" : "REST") : "";

  // ==========================================
  // LIVE HANDLERS
  // ==========================================
  const handleUploadBaseline = async (e) => {
    e.preventDefault();
    if (!t1BvpFile || !t1EdaFile) {
      setError(
        "Please select both BVP and EDA CSV files for Task 1 (Rest Baseline).",
      );
      return;
    }
    setLoading(true);
    setError(null);
    try {
      // 1. Create session
      const newSession = await createPhysiologySession({
        participantId: participantId.trim() || "runtime_user",
        modelVersion,
        notes: `Live run with ${modelVersion.toUpperCase()}`,
      });
      setSession(newSession);

      // 2. Upload baseline files
      await uploadPhysiologyBaseline({
        sessionId: newSession.session_id,
        bvpFile: t1BvpFile,
        edaFile: t1EdaFile,
      });

      // 3. Calibrate immediately
      const calib = await calibratePhysiologyBaseline(newSession.session_id);
      setCalibrationData(calib);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleModelChange = async (next) => {
    setModelVersion(next);
    if (!session) return;
    setLoading(true);
    setError(null);
    setTaskResult(null);
    setSummaryData(null);
    try {
      const s = await createPhysiologySession({
        participantId: participantId.trim() || "runtime_user",
        modelVersion: next,
        notes: `Live run with ${next.toUpperCase()}`,
      });
      setSession(s);
      await uploadPhysiologyBaseline({
        sessionId: s.session_id,
        bvpFile: t1BvpFile,
        edaFile: t1EdaFile,
      });
      setCalibrationData(await calibratePhysiologyBaseline(s.session_id));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRunTask = async (e) => {
    e.preventDefault();
    if (!session || !session.session_id) {
      setError(
        "No active session found. Please upload and calibrate T1 baseline first.",
      );
      return;
    }
    if (!taskBvpFile || !taskEdaFile) {
      setError(`Please select both BVP and EDA CSV files for ${activeTaskId}.`);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await runPhysiologyTask({
        sessionId: session.session_id,
        taskId: activeTaskId,
        bvpFile: taskBvpFile,
        edaFile: taskEdaFile,
      });
      setTaskResult(res);

      // Fetch updated recording summary
      const sum = await getPhysiologySummary(session.session_id);
      setSummaryData(sum);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSession(null);
    setCalibrationData(null);
    setTaskResult(null);
    setSummaryData(null);
    setError(null);
    setT1BvpFile(null);
    setT1EdaFile(null);
    setTaskBvpFile(null);
    setTaskEdaFile(null);
  };

  // Score display name mapping according to amendment 1
  const scoreLabel =
    modelVersion === "v3"
      ? "Random Forest vote score (0-1, uncalibrated)"
      : "SVM decision score (raw margin, uncalibrated)";

  // Format per-window live chart data
  const liveChartData = useMemo(() => {
    if (!taskResult || !taskResult.windows) return [];
    return taskResult.windows.map((w) => {
      const isStress = w.prediction === 1;
      const val = w.decision_score;
      const fill = isStress ? "#d63b3b" : "#1fae5b";
      return {
        name: `W${w.window_index}`,
        time: `${w.start_s.toFixed(0)}–${w.end_s.toFixed(0)}s`,
        score: val,
        fill,
        isReliable: w.is_reliable,
        prediction: isStress ? "STRESS" : "REST",
        qualityFlag: w.quality_flag,
      };
    });
  }, [taskResult]);

  return (
    <div className={styles.page}>
      <header className={styles.head}>
        <div>
          <h1 className={styles.title}>
            Physiological Signal Monitoring &amp; Inference
          </h1>
          <p className={styles.sub}>
            Cardiovascular BVP (64 Hz) and Autonomic EDA (4 Hz) signal
            processing and stress recognition
          </p>
        </div>
        <span className={styles.badge}>
          {activeTab === "live"
            ? "Live Pipeline Active"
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
          Live Physiological Inference (V3 RF / V5 SVM)
        </button>
      </div>

      {activeTab === "live" ? (
        <>
          {/* Protocol Requirements Banner */}
          <div className={styles.reqBanner}>
            <strong>Protocol Requirements:</strong> BVP 64 Hz, EDA 4 Hz, T1
            Baseline ≥ 180 s (31 overlapping windows), Tasks ≥ 40 s (≥ 3
            windows), 30 s windows, 5 s stride, CSV format.
          </div>

          {error && (
            <div className={styles.errBox} role="alert">
              <strong>Error:</strong> {error}
            </div>
          )}

          {/* Live Ingestion Steps */}
          <div
            className={styles.controls}
            style={{ gridTemplateColumns: "1fr 1fr" }}
          >
            {/* Step 1: Session & Baseline Configuration */}
            <section className={styles.card}>
              <h2 className={styles.sectionTitle}>
                Step 1: Session &amp; T1 Baseline Calibration (≥180s)
              </h2>
              <p className={styles.sub}>
                Select deployed physiological model and upload T1 baseline
                recordings.
              </p>

              <div
                style={{ display: "grid", gap: "0.75rem", marginTop: "1rem" }}
              >
                <label className={styles.field}>
                  <span className={styles.label}>Participant Identifier</span>
                  <input
                    className={styles.select}
                    type="text"
                    value={participantId}
                    placeholder="e.g. s1"
                    onChange={(e) => {
                      setParticipantId(e.target.value);
                      localStorage.setItem("participantId", e.target.value);
                    }}
                    disabled={!!session}
                  />
                </label>

                <label className={styles.field}>
                  <span className={styles.label}>
                    Deployed Physiological Model
                  </span>
                  <select
                    className={styles.select}
                    value={modelVersion}
                    onChange={(e) => handleModelChange(e.target.value)}
                    disabled={loading}
                  >
                    <option value="v3">
                      V3 — Random Forest (BVP + EDA · 22 Features)
                    </option>
                    <option value="v5">
                      V5 — Linear SVM (EDA-only · 19 Features)
                    </option>
                  </select>
                </label>

                <div className={styles.uploadSection}>
                  <label className={styles.dropBox}>
                    <Upload size={22} color="#2f6fe4" />
                    <span className={styles.dropTitle}>T1 BVP File (.csv)</span>
                    <span className={styles.dropSub}>
                      {t1BvpFile ? t1BvpFile.name : "Choose BVP (64 Hz, ≥180s)"}
                    </span>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setT1BvpFile(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                      disabled={!!session}
                    />
                  </label>

                  <label className={styles.dropBox}>
                    <Upload size={22} color="#2f6fe4" />
                    <span className={styles.dropTitle}>T1 EDA File (.csv)</span>
                    <span className={styles.dropSub}>
                      {t1EdaFile ? t1EdaFile.name : "Choose EDA (4 Hz, ≥180s)"}
                    </span>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setT1EdaFile(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                      disabled={!!session}
                    />
                  </label>
                </div>

                <div
                  style={{
                    display: "flex",
                    gap: "0.5rem",
                    marginTop: "0.5rem",
                  }}
                >
                  <button
                    type="button"
                    className={styles.btnPrimary}
                    onClick={handleUploadBaseline}
                    disabled={
                      loading || !!calibrationData || !t1BvpFile || !t1EdaFile
                    }
                  >
                    {loading && !calibrationData
                      ? "Calibrating…"
                      : "Create Session & Calibrate T1"}
                  </button>
                  {session && (
                    <button
                      type="button"
                      className={styles.btnSecondary}
                      onClick={handleReset}
                    >
                      Reset Session
                    </button>
                  )}
                </div>

                {calibrationData && (
                  <div
                    className={styles.diagPanel}
                    style={{ marginTop: "0.5rem" }}
                  >
                    <div className={styles.diagRow}>
                      <strong>Calibration Status:</strong>
                      <span style={{ color: "var(--good)", fontWeight: 700 }}>
                        {calibrationData.status?.toUpperCase()}
                      </span>
                    </div>
                    <div className={styles.diagRow}>
                      <span>Calibration Windows:</span>
                      <strong>
                        {calibrationData.calibration_windows} (85.0s protocol)
                      </strong>
                    </div>
                    <div className={styles.diagRow}>
                      <span>Method:</span>
                      <strong>{calibrationData.calibration_method}</strong>
                    </div>
                  </div>
                )}
              </div>
            </section>

            {/* Step 2: Task Inference */}
            <section className={styles.card}>
              <h2 className={styles.sectionTitle}>
                Step 2: Task Inference (T2 Speech / T3 Arithmetic ≥40s)
              </h2>
              <p className={styles.sub}>
                Upload active stress recordings to evaluate distress
                recognition.
              </p>

              <div
                style={{ display: "grid", gap: "0.75rem", marginTop: "1rem" }}
              >
                <label className={styles.field}>
                  <span className={styles.label}>Protocol Task</span>
                  <select
                    className={styles.select}
                    value={activeTaskId}
                    onChange={(e) => setActiveTaskId(e.target.value)}
                  >
                    <option value="T2">
                      Task 2 — Speech Stressor (Public Speaking)
                    </option>
                    <option value="T3">
                      Task 3 — Mental Arithmetic Stressor
                    </option>
                  </select>
                </label>

                <div className={styles.uploadSection}>
                  <label className={styles.dropBox}>
                    <FileText size={22} color="#2f6fe4" />
                    <span className={styles.dropTitle}>
                      {activeTaskId} BVP File (.csv)
                    </span>
                    <span className={styles.dropSub}>
                      {taskBvpFile
                        ? taskBvpFile.name
                        : "Choose BVP (64 Hz, ≥40s)"}
                    </span>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setTaskBvpFile(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>

                  <label className={styles.dropBox}>
                    <FileText size={22} color="#2f6fe4" />
                    <span className={styles.dropTitle}>
                      {activeTaskId} EDA File (.csv)
                    </span>
                    <span className={styles.dropSub}>
                      {taskEdaFile
                        ? taskEdaFile.name
                        : "Choose EDA (4 Hz, ≥40s)"}
                    </span>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={(e) =>
                        setTaskEdaFile(e.target.files?.[0] || null)
                      }
                      style={{ display: "none" }}
                    />
                  </label>
                </div>

                <div style={{ marginTop: "0.5rem" }}>
                  <button
                    type="button"
                    className={styles.btnSuccess}
                    onClick={handleRunTask}
                    disabled={
                      loading ||
                      !calibrationData ||
                      !taskBvpFile ||
                      !taskEdaFile
                    }
                  >
                    {loading && calibrationData
                      ? "Evaluating Windows…"
                      : `Run ${activeTaskId} Inference`}
                  </button>
                </div>
              </div>
            </section>
          </div>

          {/* Results Display */}
          {taskResult && (
            <>
              {/* Telemetry Metrics */}
              <section className={styles.metrics}>
                <div className={styles.card}>
                  <p className={styles.metricLabel}>Dominant Classification</p>
                  <p
                    className={styles.metricValue}
                    data-tone={
                      taskResult.summary?.dominant_state === "distress"
                        ? "high"
                        : "good"
                    }
                  >
                    {taskResult.summary?.dominant_state?.toUpperCase() ?? "—"}
                  </p>
                  <p className={styles.metricNote}>
                    {taskResult.summary?.stress_percentage?.toFixed(1)}%
                    Distress Windows
                  </p>
                </div>

                <div className={styles.card}>
                  <p className={styles.metricLabel}>Mean {scoreLabel}</p>
                  <p className={styles.metricValue}>
                    {num(taskResult.summary?.mean_decision_score)}
                  </p>
                  <p className={styles.metricNote}>
                    {modelVersion === "v3"
                      ? "Score Threshold ≥ 0.50"
                      : "SVM Margin Threshold ≥ 0.00"}
                  </p>
                </div>

                <div className={styles.card}>
                  <p className={styles.metricLabel}>
                    Accepted Protocol Windows
                  </p>
                  <p className={styles.metricValue}>
                    {taskResult.summary?.reliable_windows} /{" "}
                    {taskResult.summary?.total_windows}
                  </p>
                  <p className={styles.metricNote}>30 s windows, 5 s stride</p>
                </div>
              </section>

              {/* Per-Window Score Trajectory Chart */}
              <section className={styles.card}>
                <h2 className={styles.sectionTitle}>
                  Live Window-Level Trajectory · {scoreLabel}
                </h2>
                <p className={styles.sub}>
                  Evaluated with 30 s temporal windows and 5 s sliding stride.
                  Separate axis used strictly for {modelVersion.toUpperCase()}{" "}
                  output.
                </p>

                <div style={{ height: "300px", marginTop: "1rem" }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={liveChartData}
                      margin={{ top: 20, right: 30, left: 10, bottom: 20 }}
                    >
                      <CartesianGrid stroke="#e9e9f1" strokeDasharray="3 3" />
                      <XAxis dataKey="name" stroke="#6b6b7b" />
                      <YAxis
                        domain={
                          modelVersion === "v3" ? [0, 1] : ["auto", "auto"]
                        }
                        stroke="#6b6b7b"
                      />
                      <Tooltip
                        formatter={(val) => [num(val), scoreLabel]}
                        labelFormatter={(lbl, items) => {
                          const p = items?.[0]?.payload;
                          return `${lbl} (${p?.time}) · Predicted: ${p?.prediction}`;
                        }}
                      />
                      <ReferenceLine
                        y={modelVersion === "v3" ? 0.5 : 0.0}
                        stroke="#d63b3b"
                        strokeDasharray="4 4"
                      />
                      <Bar dataKey="score" isAnimationActive={false}>
                        {liveChartData.map((entry, idx) => (
                          <Cell key={`cell-${idx}`} fill={entry.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {/* Warnings, Diagnostics & Plain-Language Interpretation Panel */}
              <section className={styles.card}>
                <h2 className={styles.sectionTitle}>
                  Diagnostics, Warnings &amp; Clinical Interpretation
                </h2>

                {/* Plain-Language Interpretation */}
                {summaryData?.interpretation && (
                  <div
                    className={styles.notice}
                    style={{ marginBottom: "1rem" }}
                  >
                    <strong>System Interpretation:</strong>{" "}
                    {summaryData.interpretation}
                  </div>
                )}

                {/* Visible Warnings List */}
                {taskResult.warnings && taskResult.warnings.length > 0 && (
                  <div style={{ marginBottom: "1rem" }}>
                    <p
                      style={{
                        fontWeight: 600,
                        color: "var(--warn)",
                        marginBottom: "0.4rem",
                      }}
                    >
                      Active Model Warnings:
                    </p>
                    <ul
                      style={{
                        paddingLeft: "1.2rem",
                        margin: 0,
                        fontSize: "0.85rem",
                      }}
                    >
                      {taskResult.warnings.map((w, idx) => (
                        <li key={idx} style={{ marginBottom: "0.25rem" }}>
                          {w}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Diagnostics Metadata */}
                {taskResult.diagnostics && (
                  <div className={styles.diagPanel}>
                    <p style={{ fontWeight: 600, marginBottom: "0.3rem" }}>
                      Pipeline Diagnostics:
                    </p>
                    {Object.entries(taskResult.diagnostics).map(([k, v]) => {
                      if (typeof v === "object" && v !== null) return null;
                      if (k === "probability_calibrated") return null;
                      return (
                        <div key={k} className={styles.diagRow}>
                          <span style={{ textTransform: "capitalize" }}>
                            {k.replace(/_/g, " ")}:
                          </span>
                          <strong>{String(v)}</strong>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            </>
          )}
        </>
      ) : (
        /* ==========================================
           REPLAY MODE (Historical LSTM Benchmark)
           ========================================== */
        <>
          <label className={styles.field}>
            <span className={styles.label}>
              Physiological Dataset / Hardware Cohort (Replay)
            </span>
            <select
              className={styles.select}
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
            >
              {DATASETS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>

          {dataset !== "ubfc" ? (
            <OtherCohort dataset={dataset} />
          ) : (
            <>
              <section className={styles.controls}>
                <label className={styles.field}>
                  <span className={styles.label}>
                    Participant{" "}
                    <span className={styles.hint}>(5 of 56 in this build)</span>
                  </span>
                  <select
                    className={styles.select}
                    value={replayParticipant}
                    onChange={(e) => {
                      setReplayParticipant(Number(e.target.value));
                      setWin(0);
                    }}
                  >
                    {index.participants.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                </label>

                <label className={styles.field}>
                  <span className={styles.label}>Temporal Inference Model</span>
                  <select
                    className={styles.select}
                    value={replayModel}
                    onChange={(e) => setReplayModel(e.target.value)}
                  >
                    {index.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>

                <label className={styles.field}>
                  <span className={styles.label}>
                    Window Selection (30 s windows, 5 s stride){" "}
                    <span className={styles.rangeVal}>{win}</span>
                  </span>
                  <input
                    className={styles.range}
                    type="range"
                    min={0}
                    max={Math.max(replayTotal - 1, 0)}
                    value={win}
                    onChange={(e) => setWin(Number(e.target.value))}
                    disabled={!rw}
                  />
                </label>
              </section>

              {!rw ? (
                <p className={styles.notice}>Loading participant data…</p>
              ) : (
                <>
                  <section className={styles.metrics}>
                    <div className={styles.card}>
                      <p className={styles.metricLabel}>Predicted State</p>
                      <p
                        className={styles.metricValue}
                        data-tone={
                          rPred ? (rPred.c === 1 ? "high" : "good") : undefined
                        }
                      >
                        {rPred
                          ? rPred.c === 1
                            ? "STRESS"
                            : "NON-STRESS"
                          : "—"}
                      </p>
                      <p className={styles.metricNote}>
                        {rPred ? `Class ${rPred.c}` : "No prediction"}
                      </p>
                    </div>

                    <div className={styles.card}>
                      <p className={styles.metricLabel}>Distress Score</p>
                      <p className={styles.metricValue}>
                        {rStress === null ? "—" : pct(rStress)}
                      </p>
                      <p className={styles.metricNote}>
                        {TASKS[rw.task] ?? "—"}
                      </p>
                    </div>

                    <div className={styles.card}>
                      <p className={styles.metricLabel}>Ground Truth</p>
                      <p className={styles.metricValue}>
                        {rw.label === 1 ? "Stress" : "Rest"}
                      </p>
                      <p
                        className={styles.metricNote}
                        data-tone={
                          rMatch === null ? undefined : rMatch ? "good" : "high"
                        }
                      >
                        {rMatch === null
                          ? "—"
                          : rMatch
                            ? "✓ MATCH"
                            : "✗ MISMATCH"}
                      </p>
                    </div>

                    <div className={styles.card}>
                      <p className={styles.metricLabel}>Protocol Interval</p>
                      <p className={styles.metricValue}>
                        T{rw.task} · {rw.start}–{rw.end}s
                      </p>
                      <p className={styles.metricNote}>Window #{rw.index}</p>
                    </div>
                  </section>

                  <div className={styles.body}>
                    <div className={styles.side}>
                      <section className={styles.card}>
                        <h2 className={styles.sectionTitle}>
                          Distress Score Analysis
                        </h2>
                        {rStress === null ? (
                          <p className={styles.qText}>
                            No prediction for this window and model.
                          </p>
                        ) : (
                          <BarRow
                            label="Distress Score"
                            value={rStress}
                            tone={rStress >= 0.5 ? "high" : "teal"}
                          />
                        )}
                      </section>

                      <section className={styles.card}>
                        <p className={styles.qTitle}>
                          Signal Quality Gate &amp; Telemetry
                        </p>
                        <p className={styles.qState} data-ok={rValid}>
                          {rValid
                            ? "VALID (Active Waveform Dynamics)"
                            : "DEGRADED (Zero-Variance Flatline)"}
                        </p>
                        <p className={styles.qText}>
                          Window: {rw.nBvp} BVP samples (64 Hz) · {rw.nEda} EDA
                          samples (4 Hz)
                          <br />
                          BVP Std Dev:{" "}
                          <span className={styles.mono}>
                            {fixed(rw.bvpStd)}
                          </span>{" "}
                          | EDA Std Dev:{" "}
                          <span className={styles.mono}>
                            {fixed(rw.edaStd)}
                          </span>
                          <br />
                          Flatline check:{" "}
                          <span
                            className={rBvpFlat ? styles.fail : styles.pass}
                          >
                            {rBvpFlat ? "FAIL (BVP Flatline)" : "PASS"}
                          </span>{" "}
                          ·{" "}
                          <span
                            className={rEdaFlat ? styles.fail : styles.pass}
                          >
                            {rEdaFlat ? "FAIL (EDA Flatline)" : "PASS"}
                          </span>
                        </p>
                      </section>
                    </div>

                    <div className={styles.charts}>
                      <section className={styles.card}>
                        <p className={styles.chartTitle}>
                          BVP Channel · 64 Hz source (drawn at 32 Hz) · 30 s
                          Window · Ground Truth: {rTruth}
                          {rStress === null
                            ? ""
                            : ` · Distress Score = ${pct(rStress)}`}
                        </p>
                        <div className={styles.chartBox}>
                          <SignalChart
                            data={rBvpData}
                            color="#0e9f8e"
                            name="BVP"
                            unit="V"
                          />
                        </div>
                      </section>

                      <section className={styles.card}>
                        <p className={styles.chartTitle}>
                          Electrodermal Activity (EDA/GSR) · 4 Hz · Tonic/Phasic
                          Skin Conductance
                        </p>
                        <div className={styles.chartBox}>
                          <SignalChart
                            data={rEdaData}
                            color="#6d57d8"
                            name="EDA"
                            unit="µS"
                            decimals={3}
                          />
                        </div>
                      </section>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
