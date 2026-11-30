
#!/usr/bin/env python3

"""
Independent evaluation of V3 and V5 on 10 held-out UBFC-Phys participants.

Evaluation protocol:
    T1 end_s <= 85       : calibration only
    85 < T1 end_s <= 100 : boundary exclusion
    T1 end_s > 100       : held-out rest evaluation
    T2 and T3            : held-out distress evaluation

V3 score:
    Uncalibrated Random Forest class-1 probability.

V5 score:
    Raw SVM decision function (NOT a probability).

No retraining. No deployment artifact modification.
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "results/neurokit2_v2/fused_features_v2.csv"

V3_PATH = ROOT / "models/holdout10/v3_holdout10.joblib"
V5_PATH = ROOT / "models/holdout10/v5_holdout10.joblib"

OUTPUT_DIR = ROOT / "evidence/holdout10"

HOLDOUT = {
    24, 27, 30, 33, 36,
    39, 42, 45, 48, 51
}

CALIBRATION_END = 85.0
BOUNDARY_END = 100.0

EXPECTED_PARTICIPANTS = 10
EXPECTED_CALIBRATION_WINDOWS = 12
EXPECTED_T1_EVALUATION_WINDOWS = 16
EXPECTED_DISTRESS_WINDOWS = 31


# ============================================================
# HELPERS
# ============================================================

def participant_id(value):
    """Normalize participant IDs such as 24, '24', or 's24'."""

    text = str(value).strip().lower()

    if text.startswith("s"):
        text = text[1:]

    return int(float(text))


def calculate_v3_baseline(subject):
    """
    V3:
        T1 windows ending <= 85 seconds.
        Mean centering and sample standard deviation (ddof=1).
    """

    baseline = subject[
        (subject["task"] == 1)
        & (subject["end_s"] <= CALIBRATION_END)
    ]

    if len(baseline) != EXPECTED_CALIBRATION_WINDOWS:
        raise ValueError(
            f"V3 expected {EXPECTED_CALIBRATION_WINDOWS} "
            f"calibration windows, found {len(baseline)}"
        )

    X = baseline[V3_FEATURES].astype(float)

    center = X.mean()
    scale = X.std(ddof=1)

    scale = scale.mask(
        (~np.isfinite(scale)) | (scale < 1e-8),
        1.0
    )

    if not np.isfinite(center.to_numpy()).all():
        raise ValueError("Invalid V3 baseline means.")

    if not np.isfinite(scale.to_numpy()).all():
        raise ValueError("Invalid V3 baseline scales.")

    return center, scale


def calculate_v5_baseline(subject):
    """
    V5:
        T1 windows ending <= 85 seconds.
        Median/IQR normalization.
        Fallback: standard deviation (ddof=0), then 1.0.
    """

    baseline = subject[
        (subject["task"] == 1)
        & (subject["end_s"] <= CALIBRATION_END)
    ]

    if len(baseline) != EXPECTED_CALIBRATION_WINDOWS:
        raise ValueError(
            f"V5 expected {EXPECTED_CALIBRATION_WINDOWS} "
            f"calibration windows, found {len(baseline)}"
        )

    X = baseline[V5_FEATURES].astype(float)

    center = X.median()

    scale = X.quantile(0.75) - X.quantile(0.25)

    std_fallback = X.std(ddof=0)

    invalid_iqr = (
        (~np.isfinite(scale))
        | (scale <= 1e-10)
    )

    scale.loc[invalid_iqr] = std_fallback.loc[invalid_iqr]

    invalid_std = (
        (~np.isfinite(scale))
        | (scale <= 1e-10)
    )

    scale.loc[invalid_std] = 1.0

    if not np.isfinite(center.to_numpy()).all():
        raise ValueError("Invalid V5 baseline medians.")

    if not np.isfinite(scale.to_numpy()).all():
        raise ValueError("Invalid V5 baseline scales.")

    return center, scale


def calculate_metrics(y_true, y_pred, scores):
    """Calculate binary classification metrics."""

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    scores = np.asarray(scores, dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else None
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else None
    )

    return {
        "n": int(len(y_true)),
        "rest_count": int((y_true == 0).sum()),
        "distress_count": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": (
            float(sensitivity) if sensitivity is not None else None
        ),
        "specificity": (
            float(specificity) if specificity is not None else None
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate_groups(df, score_col, prediction_col):
    """Evaluate pooled data and separate T1/T2/T3 recordings."""

    results = {}

    results["pooled"] = calculate_metrics(
        df["label"],
        df[prediction_col],
        df[score_col]
    )

    for task in [1, 2, 3]:

        subset = df[df["task"] == task]

        results[f"T{task}"] = calculate_metrics(
            subset["label"],
            subset[prediction_col],
            subset[score_col]
        )

    return results


def make_json_safe(value):
    """Convert NumPy values into JSON-compatible Python values."""

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [make_json_safe(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    return value


# ============================================================
# LOAD ARTIFACTS
# ============================================================

print("=" * 70)
print("HOLDOUT10 INDEPENDENT EVALUATION")
print("=" * 70)

for path in [DATA_PATH, V3_PATH, V5_PATH]:

    if not path.exists():
        raise FileNotFoundError(path)

v3_artifact = joblib.load(V3_PATH)
v5_artifact = joblib.load(V5_PATH)

v3_model = v3_artifact["model"]
v5_model = v5_artifact["model"]

V3_FEATURES = list(v3_artifact["features"])
V5_FEATURES = list(v5_artifact["features"])

if len(V3_FEATURES) != 22:
    raise ValueError("Expected 22 V3 features.")

if len(V5_FEATURES) != 19:
    raise ValueError("Expected 19 V5 features.")

if not np.array_equal(
    v3_model.named_steps["classifier"].classes_,
    [0, 1]
):
    raise ValueError("Unexpected V3 class ordering.")

if not np.array_equal(
    v5_model.named_steps["classifier"].classes_,
    [0, 1]
):
    raise ValueError("Unexpected V5 class ordering.")

v3_training = {
    participant_id(x)
    for x in v3_artifact["training_participants"]
}

v5_training = {
    participant_id(x)
    for x in v5_artifact["training_participants"]
}

if len(v3_training) != 46 or len(v5_training) != 46:
    raise ValueError("Expected 46 training participants per model.")

if v3_training & HOLDOUT:
    raise ValueError("V3 training/holdout participant overlap.")

if v5_training & HOLDOUT:
    raise ValueError("V5 training/holdout participant overlap.")

if v3_training != v5_training:
    raise ValueError("V3 and V5 training participant sets differ.")

print("\nArtifacts verified.")
print("V3 training participants:", len(v3_training))
print("V5 training participants:", len(v5_training))
print("V3 features:", len(V3_FEATURES))
print("V5 features:", len(V5_FEATURES))


# ============================================================
# LOAD AND VALIDATE DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

required = {
    "participant",
    "task",
    "start_s",
    "end_s",
    *V3_FEATURES,
    *V5_FEATURES,
}

missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing dataset columns: {sorted(missing)}"
    )

df["participant_id"] = df["participant"].apply(participant_id)
df["task"] = df["task"].astype(int)

heldout = df[
    df["participant_id"].isin(HOLDOUT)
].copy()

if set(heldout["participant_id"].unique()) != HOLDOUT:
    raise ValueError("Holdout participant set does not match.")

if len(heldout) != 930:
    raise ValueError(
        f"Expected 930 held-out windows, found {len(heldout)}"
    )

print("\nHeld-out dataset:", heldout.shape)

for participant in sorted(HOLDOUT):

    subject = heldout[
        heldout["participant_id"] == participant
    ]

    for task in [1, 2, 3]:

        count = int((subject["task"] == task).sum())

        if count != 31:
            raise ValueError(
                f"Participant {participant}, T{task}: "
                f"expected 31 windows, found {count}"
            )


# ============================================================
# EVALUATION WINDOW SELECTION
# ============================================================

# T1 calibration windows: <=85 sec.
# T1 boundary windows: 85-100 sec.
# T1 rest evaluation: >100 sec.
# T2/T3: all distress windows.

evaluation_mask = (
    (
        (heldout["task"] == 1)
        & (heldout["end_s"] > BOUNDARY_END)
    )
    |
    heldout["task"].isin([2, 3])
)

evaluation = heldout[evaluation_mask].copy()

evaluation["label"] = (
    evaluation["task"].isin([2, 3])
).astype(int)

expected_t1 = (
    (heldout["task"] == 1)
    & (heldout["end_s"] > BOUNDARY_END)
)

expected_distress = heldout["task"].isin([2, 3])

if int(expected_t1.sum()) != (
    EXPECTED_PARTICIPANTS * EXPECTED_T1_EVALUATION_WINDOWS
):
    raise ValueError("Unexpected T1 evaluation window count.")

if int(expected_distress.sum()) != (
    EXPECTED_PARTICIPANTS * 2 * EXPECTED_DISTRESS_WINDOWS
):
    raise ValueError("Unexpected T2/T3 evaluation window count.")

if len(evaluation) != 780:
    raise ValueError(
        f"Expected 780 evaluation windows, found {len(evaluation)}"
    )

print("\nEVALUATION SPLIT")
print("-" * 70)
print("Calibration windows:", int(
    (
        (heldout["task"] == 1)
        & (heldout["end_s"] <= CALIBRATION_END)
    ).sum()
))
print("Boundary windows:", int(
    (
        (heldout["task"] == 1)
        & (heldout["end_s"] > CALIBRATION_END)
        & (heldout["end_s"] <= BOUNDARY_END)
    ).sum()
))
print("T1 rest evaluation:", int(expected_t1.sum()))
print("T2/T3 distress evaluation:", int(expected_distress.sum()))
print("Total evaluation windows:", len(evaluation))


# ============================================================
# PARTICIPANT-SPECIFIC INFERENCE
# ============================================================

prediction_parts = []

print("\nScoring held-out participants...")

for participant in sorted(HOLDOUT):

    subject = heldout[
        heldout["participant_id"] == participant
    ].copy()

    subject_eval = evaluation[
        evaluation["participant_id"] == participant
    ].copy()

    # --------------------------------------------------------
    # V3 NORMALIZATION AND INFERENCE
    # --------------------------------------------------------

    v3_center, v3_scale = calculate_v3_baseline(subject)

    X_v3 = (
        subject_eval[V3_FEATURES].astype(float)
        - v3_center
    ) / v3_scale

    v3_predictions = v3_model.predict(X_v3)

    v3_class_index = list(
        v3_model.named_steps["classifier"].classes_
    ).index(1)

    v3_probabilities = v3_model.predict_proba(X_v3)[
        :, v3_class_index
    ]

    # --------------------------------------------------------
    # V5 NORMALIZATION AND INFERENCE
    # --------------------------------------------------------

    v5_center, v5_scale = calculate_v5_baseline(subject)

    X_v5 = (
        subject_eval[V5_FEATURES].astype(float)
        - v5_center
    ) / v5_scale

    v5_predictions = v5_model.predict(X_v5)

    v5_margins = v5_model.decision_function(X_v5)

    # --------------------------------------------------------
    # SAVE WINDOW-LEVEL RESULTS
    # --------------------------------------------------------

    result = subject_eval[
        [
            "participant_id",
            "task",
            "start_s",
            "end_s",
            "label",
        ]
    ].copy()

    result["v3_prediction"] = v3_predictions.astype(int)
    result["v3_distress_score"] = v3_probabilities
    result["v3_score_type"] = (
        "uncalibrated_random_forest_probability"
    )

    result["v5_prediction"] = v5_predictions.astype(int)
    result["v5_decision_margin"] = v5_margins
    result["v5_score_type"] = (
        "raw_svm_decision_function"
    )

    prediction_parts.append(result)

    print(
        f"Participant {participant}: "
        f"{len(result)} evaluation windows"
    )


window_results = pd.concat(
    prediction_parts,
    ignore_index=True
)

if len(window_results) != 780:
    raise ValueError("Unexpected final window prediction count.")

if not np.isfinite(
    window_results["v3_distress_score"]
).all():
    raise ValueError("Non-finite V3 scores.")

if not np.isfinite(
    window_results["v5_decision_margin"]
).all():
    raise ValueError("Non-finite V5 decision margins.")


# ============================================================
# RECORDING-LEVEL AGGREGATION
# ============================================================

recording_rows = []

for (participant, task), group in window_results.groupby(
    ["participant_id", "task"],
    sort=True
):

    labels = group["label"].unique()

    if len(labels) != 1:
        raise ValueError("Mixed labels within a recording.")

    recording_rows.append({
        "participant_id": int(participant),
        "task": int(task),
        "label": int(labels[0]),
        "window_count": int(len(group)),

        "v3_mean_score": float(
            group["v3_distress_score"].mean()
        ),
        "v3_median_score": float(
            group["v3_distress_score"].median()
        ),
        "v3_distress_fraction": float(
            group["v3_prediction"].mean()
        ),
        "v3_prediction": int(
            group["v3_prediction"].mean() >= 0.5
        ),

        "v5_mean_decision_margin": float(
            group["v5_decision_margin"].mean()
        ),
        "v5_median_decision_margin": float(
            group["v5_decision_margin"].median()
        ),
        "v5_distress_fraction": float(
            group["v5_prediction"].mean()
        ),
        "v5_prediction": int(
            group["v5_prediction"].mean() >= 0.5
        ),

        "v5_score_type": "raw_svm_decision_function",
    })

recording_results = pd.DataFrame(recording_rows)

if len(recording_results) != 30:
    raise ValueError(
        f"Expected 30 recordings, found {len(recording_results)}"
    )

if recording_results["label"].value_counts().to_dict() != {
    0: 10,
    1: 20,
}:
    raise ValueError("Unexpected recording-level label distribution.")


# ============================================================
# METRICS
# ============================================================

print("\nCalculating metrics...")

metrics = {
    "evaluation_protocol": {
        "calibration": "T1 windows ending <=85 seconds",
        "boundary_exclusion": "T1 windows ending >85 and <=100 seconds",
        "rest_evaluation": "T1 windows ending >100 seconds",
        "distress_evaluation": "All T2 and T3 windows",
        "recording_prediction": (
            "Majority vote of window-level predictions; "
            "ties assigned to distress"
        ),
        "primary_unit": "recording",
        "participants": sorted(HOLDOUT),
        "recordings": 30,
        "windows": 780,
    },

    "V3": {
        "score_type": "uncalibrated_random_forest_probability",
        "recording_level": evaluate_groups(
            recording_results,
            "v3_mean_score",
            "v3_prediction"
        ),
        "window_level": evaluate_groups(
            window_results,
            "v3_distress_score",
            "v3_prediction"
        ),
    },

    "V5": {
        "score_type": "raw_svm_decision_function_not_probability",
        "recording_level": evaluate_groups(
            recording_results,
            "v5_mean_decision_margin",
            "v5_prediction"
        ),
        "window_level": evaluate_groups(
            window_results,
            "v5_decision_margin",
            "v5_prediction"
        ),
    },
}


# ============================================================
# SAVE OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

window_path = OUTPUT_DIR / "holdout10_window_predictions.csv"
recording_path = OUTPUT_DIR / "holdout10_recording_scores.csv"
metrics_path = OUTPUT_DIR / "holdout10_metrics.json"
manifest_path = OUTPUT_DIR / "holdout10_evaluation_manifest.json"

window_results.to_csv(window_path, index=False)
recording_results.to_csv(recording_path, index=False)

with open(metrics_path, "w") as f:
    json.dump(
        make_json_safe(metrics),
        f,
        indent=4
    )

manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "dataset": str(DATA_PATH),
    "v3_artifact": str(V3_PATH),
    "v5_artifact": str(V5_PATH),
    "holdout_participants": sorted(HOLDOUT),
    "training_participants": sorted(v3_training),
    "training_holdout_overlap": False,
    "calibration_end_seconds": CALIBRATION_END,
    "boundary_end_seconds": BOUNDARY_END,
    "evaluation_windows": len(window_results),
    "evaluation_recordings": len(recording_results),
    "rest_recordings": 10,
    "distress_recordings": 20,
    "v3_features": V3_FEATURES,
    "v5_features": V5_FEATURES,
    "v3_score": "uncalibrated_random_forest_probability",
    "v5_score": "raw_svm_decision_function",
    "outputs": [
        str(window_path),
        str(recording_path),
        str(metrics_path),
    ],
    "warning": (
        "Exploratory evaluation on 10 held-out participants. "
        "Window-level observations are correlated. "
        "V3 scores are uncalibrated probabilities. "
        "V5 scores are raw SVM decision margins, not probabilities."
    ),
}

with open(manifest_path, "w") as f:
    json.dump(
        make_json_safe(manifest),
        f,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("HOLDOUT10 EVALUATION COMPLETE")
print("=" * 70)

print("\nRecording-level results")
print("-" * 70)

for model_name in ["V3", "V5"]:

    result = metrics[model_name]["recording_level"]["pooled"]

    print(f"\n{model_name}")
    print("ROC-AUC:", round(result["roc_auc"], 4))
    print("Average precision:", round(result["average_precision"], 4))
    print("Balanced accuracy:", round(result["balanced_accuracy"], 4))
    print("Sensitivity:", round(result["sensitivity"], 4))
    print("Specificity:", round(result["specificity"], 4))
    print("F1:", round(result["f1"], 4))

print("\nSaved:")
print(window_path)
print(recording_path)
print(metrics_path)
print(manifest_path)

print("\nNo deployment models or backend files were modified.")
