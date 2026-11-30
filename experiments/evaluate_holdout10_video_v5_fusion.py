
#!/usr/bin/env python3

"""
Holdout-10 evaluation: Video-only, V5-only, and Video + V5 fusion.

Uses:
- Existing holdout10 V5 decision margins
- Frozen V5 OOF sigmoid calibrator
- Existing video + V3 paired dataset for video scores
- Participant-task level aggregation
- Fixed 50:50 video/V5 fusion

Does NOT:
- Retrain V5
- Fit calibration on holdout participants
- Modify deployment models
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "evidence/holdout10/holdout10_window_predictions.csv"
)

VIDEO_V3_PATH = (
    PROJECT_ROOT
    / "results/fusion/holdout10_paired_v3_video.csv"
)

CALIBRATOR_PATH = (
    PROJECT_ROOT
    / "results/fusion/v5_oof_sigmoid_calibrator.joblib"
)

OUTPUT_DIR = PROJECT_ROOT / "results/fusion"

PAIRED_OUTPUT = (
    OUTPUT_DIR / "holdout10_paired_video_v5.csv"
)

WINDOW_OUTPUT = (
    OUTPUT_DIR / "holdout10_v5_calibrated_windows.csv"
)

METRICS_OUTPUT = (
    OUTPUT_DIR / "holdout10_video_v5_metrics.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

CALIBRATION_INPUT_COLUMN = "oof_margin"

T1_MIN_START_SECONDS = 90.0

FUSION_VIDEO_WEIGHT = 0.50
FUSION_V5_WEIGHT = 0.50

DECISION_THRESHOLD = 0.50


# ============================================================
# TASK NORMALIZATION
# ============================================================

def normalize_task(value):

    mapping = {
        1: "T1",
        2: "T2",
        3: "T3",
        "1": "T1",
        "2": "T2",
        "3": "T3",
        "T1": "T1",
        "T2": "T2",
        "T3": "T3",
    }

    result = mapping.get(value)

    if result is None:
        result = mapping.get(str(value).strip().upper())

    return result


# ============================================================
# METRICS
# ============================================================

def evaluate_model(name, scores, labels):

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)

    predictions = (
        scores >= DECISION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "model": name,
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            labels, predictions
        ),
        "roc_auc": roc_auc_score(labels, scores),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HOLDOUT-10 VIDEO + V5 FUSION EVALUATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD INPUTS
    # --------------------------------------------------------

    for path in [
        PREDICTIONS_PATH,
        VIDEO_V3_PATH,
        CALIBRATOR_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    windows = pd.read_csv(PREDICTIONS_PATH)
    video = pd.read_csv(VIDEO_V3_PATH)

    calibrator = joblib.load(CALIBRATOR_PATH)

    print("\nINPUT FILES")
    print("-" * 70)
    print("V5 predictions:", PREDICTIONS_PATH)
    print("Video scores:", VIDEO_V3_PATH)
    print("OOF calibrator:", CALIBRATOR_PATH)

    # --------------------------------------------------------
    # VALIDATE INPUT SCHEMAS
    # --------------------------------------------------------

    required_window_columns = {
        "participant_id",
        "task",
        "start_s",
        "end_s",
        "label",
        "v5_decision_margin",
    }

    missing = required_window_columns - set(windows.columns)

    if missing:
        raise ValueError(
            f"Missing columns in V5 predictions: {sorted(missing)}"
        )

    required_video_columns = {
        "participant",
        "task",
        "label",
        "video_score",
    }

    missing = required_video_columns - set(video.columns)

    if missing:
        raise ValueError(
            f"Missing columns in video dataset: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # NORMALIZE IDENTIFIERS
    # --------------------------------------------------------

    windows["participant"] = pd.to_numeric(
        windows["participant_id"],
        errors="raise",
    ).astype(int)

    video["participant"] = pd.to_numeric(
        video["participant"],
        errors="raise",
    ).astype(int)

    windows["task"] = windows["task"].map(normalize_task)
    video["task"] = video["task"].map(normalize_task)

    if windows["task"].isna().any():
        raise ValueError("Unknown task values in V5 predictions.")

    if video["task"].isna().any():
        raise ValueError("Unknown task values in video dataset.")

    windows["label"] = windows["label"].astype(int)
    video["label"] = video["label"].astype(int)

    # --------------------------------------------------------
    # APPLY SAME T1 WINDOW FILTER AS V3 EXPERIMENT
    # --------------------------------------------------------

    windows = windows[
        (windows["task"] != "T1")
        | (windows["start_s"] >= T1_MIN_START_SECONDS)
    ].copy()

    if windows.empty:
        raise ValueError("No V5 windows remain after filtering.")

    if windows["v5_decision_margin"].isna().any():
        raise ValueError("Missing V5 decision margins.")

    # --------------------------------------------------------
    # APPLY FROZEN OOF CALIBRATOR
    # --------------------------------------------------------

    print("\nAPPLYING FROZEN OOF CALIBRATOR")
    print("-" * 70)

    calibration_input = windows[
        ["v5_decision_margin"]
    ].rename(
        columns={
            "v5_decision_margin": CALIBRATION_INPUT_COLUMN
        }
    )

    windows["v5_calibrated_score"] = (
        calibrator.predict_proba(calibration_input)[:, 1]
    )

    if not np.isfinite(
        windows["v5_calibrated_score"].to_numpy()
    ).all():
        raise ValueError("Non-finite calibrated V5 scores.")

    print("Calibrator:", type(calibrator).__name__)
    print("Coefficient:", calibrator.coef_[0][0])
    print("Intercept:", calibrator.intercept_[0])

    # --------------------------------------------------------
    # AGGREGATE V5 WINDOWS TO PARTICIPANT-TASK LEVEL
    # --------------------------------------------------------

    v5 = (
        windows.groupby(
            ["participant", "task"],
            as_index=False,
        )
        .agg(
            v5_calibrated_score=(
                "v5_calibrated_score",
                "mean",
            ),
            v5_margin_mean=(
                "v5_decision_margin",
                "mean",
            ),
            n_v5_windows=(
                "v5_decision_margin",
                "size",
            ),
            v5_label=(
                "label",
                "first",
            ),
        )
    )

    # Ensure there are no conflicting labels inside groups.
    label_counts = (
        windows.groupby(["participant", "task"])["label"]
        .nunique()
    )

    if (label_counts != 1).any():
        raise ValueError(
            "Inconsistent labels within participant-task groups."
        )

    # --------------------------------------------------------
    # MERGE WITH VIDEO SCORES
    # --------------------------------------------------------

    video_data = video[
        ["participant", "task", "label", "video_score"]
    ].copy()

    if video_data.duplicated(
        ["participant", "task"]
    ).any():
        raise ValueError(
            "Duplicate participant-task rows in video dataset."
        )

    paired = video_data.merge(
        v5,
        on=["participant", "task"],
        how="inner",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------

    if len(paired) != 30:
        raise ValueError(
            f"Expected 30 paired rows, got {len(paired)}."
        )

    if paired["participant"].nunique() != 10:
        raise ValueError(
            "Expected exactly 10 holdout participants."
        )

    if paired[
        ["video_score", "v5_calibrated_score"]
    ].isna().any().any():
        raise ValueError("Missing modality scores.")

    if not (
        paired["label"] == paired["v5_label"]
    ).all():
        raise ValueError(
            "Video and V5 labels do not match."
        )

    paired = paired.drop(columns=["v5_label"])

    expected_task_counts = {
        "T1": 10,
        "T2": 10,
        "T3": 10,
    }

    actual_task_counts = (
        paired["task"].value_counts().to_dict()
    )

    if actual_task_counts != expected_task_counts:
        raise ValueError(
            f"Unexpected task counts: {actual_task_counts}"
        )

    # --------------------------------------------------------
    # FIXED 50:50 FUSION
    # --------------------------------------------------------

    paired["fusion_50_50"] = (
        FUSION_VIDEO_WEIGHT * paired["video_score"]
        + FUSION_V5_WEIGHT * paired["v5_calibrated_score"]
    )

    # --------------------------------------------------------
    # SAVE PAIRED DATA
    # --------------------------------------------------------

    paired = paired.sort_values(
        ["participant", "task"]
    ).reset_index(drop=True)

    paired.to_csv(
        PAIRED_OUTPUT,
        index=False,
    )

    windows.to_csv(
        WINDOW_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # PRINT DATASET SUMMARY
    # --------------------------------------------------------

    print("\n========== PAIRED DATA ==========")
    print("Rows:", len(paired))
    print("Participants:", paired["participant"].nunique())
    print("\nTask counts:")
    print(paired["task"].value_counts().sort_index())

    print("\nLabel counts:")
    print(paired["label"].value_counts().sort_index())

    print("\nV5 window counts:")
    print(paired["n_v5_windows"].value_counts().sort_index())

    # --------------------------------------------------------
    # CALIBRATED SCORE DISTRIBUTIONS
    # --------------------------------------------------------

    print("\n========== CALIBRATED V5 SCORES ==========")

    print(
        paired.groupby("label")[
            ["v5_margin_mean", "v5_calibrated_score"]
        ].describe().round(4)
    )

    # --------------------------------------------------------
    # PARTICIPANT-TASK RESULTS
    # --------------------------------------------------------

    print("\n========== PARTICIPANT-TASK RESULTS ==========")

    print(
        paired.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # HOLDOUT METRICS
    # --------------------------------------------------------

    y = paired["label"].to_numpy()

    results = [
        evaluate_model(
            "video_only",
            paired["video_score"],
            y,
        ),
        evaluate_model(
            "v5_calibrated_only",
            paired["v5_calibrated_score"],
            y,
        ),
        evaluate_model(
            "video_v5_50_50",
            paired["fusion_50_50"],
            y,
        ),
    ]

    metrics = pd.DataFrame(results)

    metrics.to_csv(
        METRICS_OUTPUT,
        index=False,
    )

    print("\n========== HOLDOUT10 METRICS ==========")

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    print("\n========== SAVED FILES ==========")
    print(PAIRED_OUTPUT)
    print(WINDOW_OUTPUT)
    print(METRICS_OUTPUT)

    print("\nNo training or deployment model was modified.")

    print("=" * 70)


if __name__ == "__main__":
    main()
