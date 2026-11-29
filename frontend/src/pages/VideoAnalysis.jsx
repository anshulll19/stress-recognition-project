import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, CheckCircle, FileVideo, Columns2, Upload } from "lucide-react";
import { analyzeVideo } from "../lib/api";
import physioIndex from "../content/physio/index.json";
import data from "../content/fusion/aligned.json";
import confounds from "../content/fusion/confounds.json";
import facialStyles from "./Facial.module.css";
import styles from "./VideoAnalysis.module.css";

const pct = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);
const num = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(3));

const SUBJECTS = Object.keys(data.subjects);

const REPLAY_MODES = [
  {
    id: "upper",
    label: "Upper-Face (19 features — mouth landmarks removed ✓ Clean affect estimate)",
  },
  {
    id: "full",
    label: "Full-Face (23 features — includes mouth landmarks ⚠ Confounded by speech)",
  },
];

const CONFOUND_COLUMNS = [
  ["feature_set", "Feature set"],
  ["n_features", "Features"],
  ["bacc", "BAcc"],
  ["macro_f1", "Macro-F1"],
  ["auc", "AUC"],
  ["frac_pred1", "Fraction predicted stress"],
];

function ScoreBar({ label, value, tone }) {
  return (
    <div className={facialStyles.bar}>
      <div className={facialStyles.barHead}>
        <span>{label}</span>
        <strong>{num(value)}</strong>
      </div>
      <div className={facialStyles.track}>
        <div
          className={facialStyles.fill}
          data-tone={tone}
          style={{ width: `${Math.min(1, Math.max(0, value ?? 0)) * 100}%` }}
        />
      </div>
    </div>
  );
}

export default function VideoAnalysis() {
  // Mode switch: "live" (default) | "replay"
  const [viewMode, setViewMode] = useState("live");

  // ==========================================
  // LIVE UPLOAD STATE
  // ==========================================
  const [videoFile, setVideoFile] = useState(null);
  const [restVideoFile, setRestVideoFile] = useState(null);
  const [restStart, setRestStart] = useState("");
  const [restEnd, setRestEnd] = useState("");
  const [participantId, setParticipantId] = useState("runtime_user");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  // Reference physiology cohort participant for side-by-side comparison
  const [refParticipant, setRefParticipant] = useState(physioIndex.participants[0]);

  // ==========================================
  // REPLAY STATE (Historical Random Forest Results)
  // ==========================================
  const [replaySubject, setReplaySubject] = useState(SUBJECTS[0]);
  const [replayFeatureMode, setReplayFeatureMode] = useState("upper");
  const [replayWin, setReplayWin] = useState(0);

  const handleVideoSelect = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      setVideoFile(file);
      setError(null);
    }
  };

  const handleRestVideoSelect = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      setRestVideoFile(file);
    }
  };

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (!videoFile) {
      setError("Please select a target MP4 or MOV video file to analyze.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const resp = await analyzeVideo({
        videoFile,
        restStartSec: restStart !== "" ? Number(restStart) : null,
        restEndSec: restEnd !== "" ? Number(restEnd) : null,
        restVideoFile,
        participantId,
      });
      setResult(resp);
    } catch (err) {
      setError(err.message || "Failed to process video file.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setVideoFile(null);
    setRestVideoFile(null);
    setRestStart("");
    setRestEnd("");
    setResult(null);
    setError(null);
  };

  // Prepare live chart data with gap handling and grey markers for unreliable windows
  const chartData = useMemo(() => {
    if (!result || !result.windows) return [];
    return result.windows.map((w) => {
      const isReliable = w.reliable;
      const score = isReliable ? w.distress_score : null;
      let barFill = "#e0e0e8"; // Grey for unreliable

      if (isReliable) {
        if (w.is_baseline_window) {
          barFill = "#6d57d8"; // Lavender for baseline T1
        } else if (score >= 0.5) {
          barFill = "#d63b3b"; // Red for STRESS
        } else {
          barFill = "#1fae5b"; // Green for REST
        }
      }

      return {
        name: `W${w.window_index}`,
        time: `${w.start_s.toFixed(0)}–${w.end_s.toFixed(0)}s`,
        score,
        unreliableMarker: isReliable ? null : 0.05,
        detection: w.detection_fraction,
        reliable: isReliable,
        state: w.predicted_state ?? "UNAVAILABLE",
        isBaseline: w.is_baseline_window,
        fill: barFill,
      };
    });
  }, [result]);

  // Replay Data Derivation
  const replayRows = useMemo(
    () =>
      data.subjects[replaySubject].map((values) =>
        Object.fromEntries(data.columns.map((c, i) => [c, values[i]]))
      ),
    [replaySubject]
  );

  const row = replayRows[Math.min(replayWin, replayRows.length - 1)] || {};
  const isUpper = replayFeatureMode === "upper";
  const pFull = row.p_video;
  const pUpper = row.p_video_upperface ?? pFull;
  const pShown = isUpper ? pUpper : pFull;
  const truth = row.y_true;
  const predicted = pShown >= 0.5 ? 1 : 0;
  const match = predicted === truth;
  const detection = row.detection_fraction ?? 1;
  const shift = Math.abs((pFull ?? 0) - (pUpper ?? 0));

  const replayChart = useMemo(() => [
    { name: "Physiology (Benchmark)", v: row.p_physio, color: "#0e9f8e" },
    { name: "Video Full-Face (23)", v: pFull, color: "#c98206" },
    { name: "Video Upper-Face (19)", v: pUpper, color: "#6d57d8" },
  ], [row.p_physio, pFull, pUpper]);

  return (
    <div className={styles.page}>
      <header className={styles.head}>
        <div>
          <h1 className={styles.title}>Video Distress Analysis</h1>
          <p className={styles.sub}>
            Computer vision facial affect recognition using 19 upper-face MediaPipe landmarks (5 FPS · 10s windows)
          </p>
        </div>
        <span className={styles.badge}>
          {viewMode === "live" ? "Live Ingestion Pipeline" : "Replay (historical Random Forest results)"}
        </span>
      </header>

      {/* Mode Switch Toggle */}
      <div className={styles.tabToggle}>
        <button
          type="button"
          className={`${styles.toggleBtn} ${viewMode === "live" ? styles.toggleBtnActive : ""}`}
          onClick={() => setViewMode("live")}
        >
          Live upload
        </button>
        <button
          type="button"
          className={`${styles.toggleBtn} ${viewMode === "replay" ? styles.toggleBtnActive : ""}`}
          onClick={() => setViewMode("replay")}
        >
          Replay (historical results)
        </button>
      </div>

      {viewMode === "live" ? (
        /* =========================================================================
           LIVE UPLOAD MODE (Default)
           ========================================================================= */
        <>
          {/* Disclaimers & Regulatory Notices */}
          <div className={styles.callout}>
            <strong>Multimodal Fusion Scope Notice:</strong> Fusion is future research work; no
            significant improvement was detected over upper-face video alone (fixed blend p = 0.625,
            nested stacking p = 0.701, N = 18). Modality streams are evaluated independently.
          </div>

          <div className={styles.prototypeNote}>
            <strong>Safety &amp; Compliance Notice:</strong> Research prototype, not a clinical diagnostic system.
            All scores reflect statistical upper-face behavioral distress estimates, not medical diagnoses.
          </div>

          {/* Upload and Configuration Form */}
          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>Video Input &amp; T1 Resting Baseline Selection</h2>
            <form onSubmit={handleAnalyze}>
              <div className={styles.uploadGrid}>
                <div className={styles.field}>
                  <span className={styles.label}>Target Video Recording (.mp4, .mov, .m4v) *</span>
                  <label className={styles.dropZone}>
                    <FileVideo size={28} color="#6d57d8" />
                    <span className={styles.dropTitle}>Select Target Video</span>
                    <span className={styles.dropHint}>Task recording for stress analysis (≥10s)</span>
                    {videoFile && <span className={styles.fileName}>{videoFile.name}</span>}
                    <input
                      type="file"
                      accept=".mp4,.mov,.m4v"
                      onChange={handleVideoSelect}
                      style={{ display: "none" }}
                    />
                  </label>
                </div>

                <div className={styles.field}>
                  <span className={styles.label}>Optional: Separate T1 Baseline Video</span>
                  <label className={styles.dropZone}>
                    <Upload size={28} color="#0e9f8e" />
                    <span className={styles.dropTitle}>Select Baseline Video</span>
                    <span className={styles.dropHint}>Separate resting recording if not within target video</span>
                    {restVideoFile && <span className={styles.fileName}>{restVideoFile.name}</span>}
                    <input
                      type="file"
                      accept=".mp4,.mov,.m4v"
                      onChange={handleRestVideoSelect}
                      style={{ display: "none" }}
                    />
                  </label>
                </div>
              </div>

              <div className={styles.t1Controls}>
                <div className={styles.field}>
                  <label htmlFor="participant-id-input" className={styles.label}>Participant Identifier</label>
                  <input
                    id="participant-id-input"
                    className={styles.input}
                    type="text"
                    value={participantId}
                    onChange={(e) => setParticipantId(e.target.value)}
                    placeholder="e.g. s1, s2"
                  />
                </div>
                <div className={styles.field}>
                  <label htmlFor="rest-start-sec" className={styles.label}>Baseline Start Offset (seconds)</label>
                  <input
                    id="rest-start-sec"
                    className={styles.input}
                    type="number"
                    step="0.5"
                    min="0"
                    value={restStart}
                    onChange={(e) => setRestStart(e.target.value)}
                    placeholder="e.g. 0.0"
                  />
                </div>
                <div className={styles.field}>
                  <label htmlFor="rest-end-sec" className={styles.label}>Baseline End Offset (seconds)</label>
                  <input
                    id="rest-end-sec"
                    className={styles.input}
                    type="number"
                    step="0.5"
                    min="0"
                    value={restEnd}
                    onChange={(e) => setRestEnd(e.target.value)}
                    placeholder="e.g. 60.0"
                  />
                </div>
              </div>

              <div className={styles.actions}>
                <button
                  type="submit"
                  className={styles.btnPrimary}
                  disabled={loading || !videoFile}
                >
                  {loading ? "Processing Landmarks (MediaPipe 5 FPS)…" : "Run Video Stress Analysis"}
                </button>
                <button
                  type="button"
                  className={styles.btnSecondary}
                  onClick={handleReset}
                  disabled={loading}
                >
                  Reset Form
                </button>
              </div>
            </form>

            {error && <div className={styles.errorBanner}>{error}</div>}
          </section>

          {/* Results Summary and Metrics Cards */}
          {result && (
            <>
              <section className={styles.metrics}>
                <div className={styles.card}>
                  <p className={styles.metricLabel}>Session Distress Score</p>
                  <p
                    className={styles.metricValue}
                    data-tone={
                      result.session_summary.mean_distress_score === null
                        ? undefined
                        : result.session_summary.mean_distress_score >= 0.5
                        ? "high"
                        : "good"
                    }
                  >
                    {num(result.session_summary.mean_distress_score)}
                  </p>
                  <p className={styles.metricNote}>
                    {result.session_summary.stress_percentage !== null
                      ? `${result.session_summary.stress_percentage.toFixed(1)}% of valid windows distress`
                      : "No valid windows"}
                  </p>
                </div>

                <div className={styles.card}>
                  <p className={styles.metricLabel}>Quality-Gated Windows</p>
                  <p
                    className={styles.metricValue}
                    data-tone={result.unreliable_windows === 0 ? "good" : "warn"}
                  >
                    {result.reliable_windows} / {result.total_windows}
                  </p>
                  <p className={styles.metricNote}>
                    {result.unreliable_windows > 0
                      ? `${result.unreliable_windows} windows (<80% face) excluded`
                      : "100% satisfactory face tracking"}
                  </p>
                </div>

                <div className={styles.card}>
                  <p className={styles.metricLabel}>Baseline Comparison</p>
                  <p className={styles.metricValue}>
                    {num(result.session_summary.baseline_mean_distress_score)}
                  </p>
                  <p className={styles.metricNote}>
                    {result.session_summary.baseline_windows_count > 0
                      ? `${result.session_summary.baseline_windows_count} baseline windows tagged`
                      : "No baseline segment specified"}
                  </p>
                </div>

                <div className={styles.card}>
                  <p className={styles.metricLabel}>Video Diagnostics</p>
                  <p className={styles.metricValue} style={{ fontSize: "1.2rem", fontWeight: 600 }}>
                    {result.total_frames} frames @ {result.fps.toFixed(1)} FPS
                  </p>
                  <p className={styles.metricNote}>
                    Duration: {result.duration_sec.toFixed(1)}s (10s window stride)
                  </p>
                </div>
              </section>

              {/* Dynamic Warning Notification */}
              {result.warnings && result.warnings.length > 0 && (
                <div className={styles.callout} style={{ borderLeftColor: "var(--warn)", background: "#fff9e6" }}>
                  <strong>Video Processing Warnings:</strong>
                  <ul style={{ margin: "0.5rem 0 0 1rem", padding: 0 }}>
                    {result.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Window-by-Window Temporal Trajectory Chart */}
              <section className={styles.card}>
                <h2 className={styles.sectionTitle}>Temporal Window Trajectory (10 s Non-overlapping Windows)</h2>
                <p className={styles.sub} style={{ marginBottom: "1rem" }}>
                  Scores represent uncalibrated upper-face distress estimates. Windows with &lt;80% face detection are marked with a muted indicator bar.
                </p>

                <div className={styles.chartContainer}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 12, right: 16, bottom: 24, left: 0 }}>
                      <CartesianGrid stroke="#e9e9f1" vertical={false} />
                      <XAxis
                        dataKey="name"
                        stroke="#6b6b7b"
                        tick={{ fontSize: 12 }}
                        interval={0}
                        angle={-45}
                        textAnchor="end"
                      />
                      <YAxis
                        domain={[0, 1]}
                        ticks={[0, 0.25, 0.5, 0.75, 1]}
                        stroke="#6b6b7b"
                        tick={{ fontSize: 12 }}
                        tickFormatter={(v) => num(v)}
                      />
                      <Tooltip
                        formatter={(val, name, item) => {
                          if (!item.payload.reliable) {
                            return ["Unavailable (<80% face detection)", "Distress Score"];
                          }
                          return [num(val), "Distress Score"];
                        }}
                        labelFormatter={(lbl, items) => {
                          if (items && items[0]) {
                            return `${lbl} (${items[0].payload.time}) — State: ${items[0].payload.state}`;
                          }
                          return lbl;
                        }}
                      />
                      <ReferenceLine
                        y={0.5}
                        stroke="#d63b3b"
                        strokeDasharray="4 4"
                        label={{ value: "Decision Threshold (0.5)", fill: "#d63b3b", position: "top", fontSize: 11 }}
                      />
                      <Bar dataKey="score" isAnimationActive={false}>
                        {chartData.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.fill} />
                        ))}
                      </Bar>
                      <Bar dataKey="unreliableMarker" fill="#b8aed8" isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className={styles.legendRow}>
                  <div className={styles.legendItem}>
                    <div className={styles.legendBox} style={{ background: "#1fae5b" }} />
                    <span>Rest (&lt;0.5)</span>
                  </div>
                  <div className={styles.legendItem}>
                    <div className={styles.legendBox} style={{ background: "#d63b3b" }} />
                    <span>Distress (≥0.5)</span>
                  </div>
                  <div className={styles.legendItem}>
                    <div className={styles.legendBox} style={{ background: "#6d57d8" }} />
                    <span>T1 Baseline Window</span>
                  </div>
                  <div className={styles.legendItem}>
                    <div className={styles.legendBox} style={{ background: "#e0e0e8" }} />
                    <span>Excluded (&lt;80% Face Quality)</span>
                  </div>
                </div>
              </section>

              {/* Window-by-Window Diagnostic Table */}
              <section className={styles.card}>
                <h2 className={styles.sectionTitle}>Window Diagnostics &amp; Face Detection Quality</h2>
                <div className={styles.tableWrap}>
                  <table className={styles.table}>
                    <thead>
                      <tr>
                        <th>Window</th>
                        <th>Time Range</th>
                        <th>Face Detection</th>
                        <th>Reliability Status</th>
                        <th>Segment Role</th>
                        <th>Distress Score</th>
                        <th>Predicted State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.windows.map((w) => (
                        <tr key={w.window_index}>
                          <td><strong>W{w.window_index}</strong></td>
                          <td>{w.start_s.toFixed(1)}s – {w.end_s.toFixed(1)}s</td>
                          <td>{pct(w.detection_fraction)}</td>
                          <td>
                            {w.reliable ? (
                              <span style={{ color: "var(--good)", fontWeight: 600 }}>PASS (≥80%)</span>
                            ) : (
                              <span className={styles.unreliableBadge}>UNRELIABLE (&lt;80%)</span>
                            )}
                          </td>
                          <td>{w.is_baseline_window ? "T1 Baseline" : "Task"}</td>
                          <td>
                            <strong>
                              {w.distress_score !== null ? num(w.distress_score) : "— (null)"}
                            </strong>
                          </td>
                          <td>
                            {w.predicted_state ? (
                              <span
                                style={{
                                  color: w.predicted_state === "STRESS" ? "var(--high)" : "var(--good)",
                                  fontWeight: 600,
                                }}
                              >
                                {w.predicted_state}
                              </span>
                            ) : (
                              <span style={{ color: "var(--ink-2)" }}>N/A</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}
        </>
      ) : (
        /* =========================================================================
           REPLAY MODE (Historical Random Forest Results)
           ========================================================================= */
        <>
          <div className={styles.prototypeNote}>
            <strong>Notice:</strong> Replay of stored results. Participants may be part of the training data.
          </div>

          <div className={styles.callout}>
            <strong>Speech Confound Warning:</strong> Full-face (23-feature) models incorporate mouth
            landmarks, which are heavily confounded by speech articulation (AUC = 0.988 on mouth opening).
            The 19-feature upper-face model isolates eyebrows, eye aspect ratios, and rigid head motion to
            provide a clean behavioral affect estimate.
          </div>

          <fieldset className={facialStyles.radios}>
            <legend>Facial Feature Architecture</legend>
            {REPLAY_MODES.map((m) => (
              <label key={m.id} className={facialStyles.radio}>
                <input
                  type="radio"
                  name="replayFeatureMode"
                  checked={replayFeatureMode === m.id}
                  onChange={() => setReplayFeatureMode(m.id)}
                />
                {m.label}
              </label>
            ))}
          </fieldset>

          <section className={styles.card} style={{ display: "grid", gridTemplateColumns: "1.2fr 2fr", gap: "var(--gap)" }}>
            <div className={styles.field}>
              <span className={styles.label}>Participant ({SUBJECTS.length} Video Cohort)</span>
              <select
                className={styles.input}
                value={replaySubject}
                onChange={(e) => {
                  setReplaySubject(e.target.value);
                  setReplayWin(0);
                }}
              >
                {SUBJECTS.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
            <div className={styles.field}>
              <span className={styles.label}>
                Window Selection (10s Video Window) <strong>{replayWin}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={replayRows.length - 1}
                value={replayWin}
                onChange={(e) => setReplayWin(Number(e.target.value))}
                style={{ accentColor: "var(--accent-deep)", marginTop: "0.5rem" }}
              />
            </div>
          </section>

          <section className={styles.metrics}>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Feature Set</p>
              <p className={styles.metricValue}>{isUpper ? "19 Features (Clean)" : "23 Features (Confounded)"}</p>
              <p className={styles.metricNote} data-tone={isUpper ? "good" : "high"}>
                {isUpper ? "Mouth Removed" : "⚠ Speech Risk"}
              </p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Distress Score</p>
              <p className={styles.metricValue}>{num(pShown)}</p>
              <p className={styles.metricNote} data-tone={predicted === 1 ? "high" : "good"}>
                {predicted === 1 ? "STRESS" : "REST"}
              </p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Ground Truth</p>
              <p className={styles.metricValue}>{truth === 1 ? "Stress" : "Non-stress"}</p>
              <p className={styles.metricNote} data-tone={match ? "good" : "high"}>
                {match ? "✓ MATCH" : "✗ MISMATCH"}
              </p>
            </div>
            <div className={styles.card}>
              <p className={styles.metricLabel}>Face Detection Quality</p>
              <p className={styles.metricValue}>{Math.round(detection * 100)}%</p>
              <p className={styles.metricNote} data-tone={detection >= 0.8 ? "good" : "high"}>
                {detection >= 0.8 ? "Good Quality (≥80%)" : "Low Quality (<80%)"}
              </p>
            </div>
          </section>

          <div className={facialStyles.twoCol}>
            <div className={facialStyles.side}>
              <section className={styles.card}>
                <h2 className={facialStyles.sectionTitle}>Model Comparison (Distress Score)</h2>
                <ScoreBar
                  label="Full-Face (23-Feat) Distress Score"
                  value={pFull}
                  tone={pFull >= 0.5 ? "high" : "warm"}
                />
                <ScoreBar
                  label="Upper-Face (19-Feat) Distress Score"
                  value={pUpper}
                  tone={pUpper >= 0.5 ? "high" : undefined}
                />
              </section>

              {shift > 0.05 ? (
                <p className={`${facialStyles.note} ${facialStyles.noteWarn}`}>
                  <strong>Mouth Speech Confound:</strong>
                  <br />
                  Mouth articulation shifts Distress Score by {num(shift)}.
                </p>
              ) : (
                <p className={`${facialStyles.note} ${facialStyles.noteInfo}`}>
                  Mouth speech confound minimal on this window ({num(shift)}).
                </p>
              )}
            </div>

            <section className={styles.card}>
              <h2 className={facialStyles.sectionTitle}>Modality Decision Comparison</h2>
              <div className={facialStyles.chartBox}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={replayChart}
                    layout="vertical"
                    margin={{ top: 12, right: 48, bottom: 4, left: 8 }}
                  >
                    <CartesianGrid stroke="#e9e9f1" horizontal={false} />
                    <XAxis
                      type="number"
                      domain={[0, 1]}
                      ticks={[0, 0.25, 0.5, 0.75, 1]}
                      tickFormatter={(v) => num(v)}
                      stroke="#6b6b7b"
                    />
                    <YAxis type="category" dataKey="name" width={155} stroke="#6b6b7b" />
                    <Tooltip formatter={(v) => [num(v), "Distress Score"]} />
                    <ReferenceLine x={0.5} stroke="#6b6b7b" strokeDasharray="3 3" />
                    <Bar dataKey="v" isAnimationActive={false}>
                      {replayChart.map((c) => (
                        <Cell key={c.name} fill={c.color} />
                      ))}
                      <LabelList dataKey="v" position="right" formatter={num} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>
              Confound Ablation Benchmark Across 972 Aligned Windows
            </h2>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    {CONFOUND_COLUMNS.map(([key, label]) => (
                      <th key={key}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {confounds.map((r) => (
                    <tr key={r.feature_set}>
                      {CONFOUND_COLUMNS.map(([key]) => (
                        <td key={key}>
                          {key === "feature_set" || key === "n_features" ? r[key] : num(r[key])}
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
