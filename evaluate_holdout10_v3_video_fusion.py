from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "results/fusion/holdout10_paired_v3_video.csv"
OUT_DIR = ROOT / "results/fusion"

PREDICTIONS_OUT = OUT_DIR / "holdout10_v3_video_nested_lopo_predictions.csv"
METRICS_OUT = OUT_DIR / "holdout10_v3_video_nested_lopo_metrics.json"

FEATURES = {
    "video_only": ["video_score"],
    "physio_only": ["physio_score"],
    "v3_video_fusion": ["video_score", "physio_score"],
}

C_VALUES = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]


def make_search():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        )),
    ])

    return GridSearchCV(
        estimator=pipeline,
        param_grid={"classifier__C": C_VALUES},
        scoring="balanced_accuracy",
        cv=LeaveOneGroupOut(),
        refit=True,
        n_jobs=-1,
    )


def calculate_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "n_observations": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(DATA)

    df = pd.read_csv(DATA)

    required = {
        "participant", "task", "label",
        "video_score", "physio_score"
    }

    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    if len(df) != 30 or df["participant"].nunique() != 10:
        raise ValueError("Expected 30 rows from exactly 10 participants")

    if df.duplicated(["participant", "task"]).any():
        raise ValueError("Duplicate participant-task rows")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")

    if not df.groupby("participant")["task"].count().eq(3).all():
        raise ValueError("Every participant must have exactly 3 tasks")

    if not df.groupby("participant")["label"].apply(
        lambda x: set(x) == {0, 1}
    ).all():
        raise ValueError("Each participant must have both classes")

    y = df["label"].to_numpy()
    groups = df["participant"].to_numpy()

    outer_cv = LeaveOneGroupOut()

    predictions = df[
        ["participant", "task", "label"]
    ].copy()

    metrics = {}

    print("\n========== NESTED LOPO FUSION EVALUATION ==========")
    print("Dataset:", DATA)
    print("Participants:", df["participant"].nunique())
    print("Rows:", len(df))
    print("Outer folds:", df["participant"].nunique())
    print("Inner CV: Leave-One-Participant-Out")

    for model_name, feature_names in FEATURES.items():
        print(f"\n========== {model_name.upper()} ==========")

        oof_scores = np.full(len(df), np.nan)
        oof_predictions = np.full(len(df), -1, dtype=int)
        selected_c = {}

        for fold, (train_idx, test_idx) in enumerate(
            outer_cv.split(df, y, groups), start=1
        ):
            train_df = df.iloc[train_idx]
            test_df = df.iloc[test_idx]

            X_train = train_df[feature_names].to_numpy()
            X_test = test_df[feature_names].to_numpy()
            y_train = y[train_idx]

            train_groups = groups[train_idx]
            heldout_participant = int(groups[test_idx][0])

            search = make_search()

            search.fit(
                X_train,
                y_train,
                groups=train_groups,
            )

            probabilities = search.predict_proba(X_test)[:, 1]
            predictions_fold = (probabilities >= 0.5).astype(int)

            oof_scores[test_idx] = probabilities
            oof_predictions[test_idx] = predictions_fold

            selected_c[str(heldout_participant)] = float(
                search.best_params_["classifier__C"]
            )

            print(
                f"Fold {fold:02d}/10 | "
                f"Held out: {heldout_participant} | "
                f"Best C: {search.best_params_['classifier__C']} | "
                f"Predictions: {predictions_fold.tolist()}"
            )

        if np.isnan(oof_scores).any() or (oof_predictions < 0).any():
            raise RuntimeError(f"Incomplete OOF predictions for {model_name}")

        predictions[f"{model_name}_score"] = oof_scores
        predictions[f"{model_name}_prediction"] = oof_predictions

        metrics[model_name] = calculate_metrics(
            y,
            oof_predictions,
            oof_scores,
        )
        metrics[model_name]["selected_C_by_heldout_participant"] = selected_c

        print("\nMetrics:")
        for key, value in metrics[model_name].items():
            print(f"{key}: {value}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(PREDICTIONS_OUT, index=False)

    report = {
        "protocol": "Nested Leave-One-Participant-Out",
        "outer_cv": "LeaveOneGroupOut",
        "inner_cv": "LeaveOneGroupOut",
        "participants": int(df["participant"].nunique()),
        "observations": int(len(df)),
        "features": FEATURES,
        "C_values": C_VALUES,
        "threshold": 0.5,
        "metrics": metrics,
        "interpretation_note": (
            "Task-level paired observations. All three tasks from each "
            "participant are held out together in each outer fold. "
            "This is participant-wise internal validation on the "
            "designated holdout cohort, not a new external test cohort."
        ),
    }

    METRICS_OUT.write_text(json.dumps(report, indent=2))

    print("\n========== MODEL COMPARISON ==========")

    comparison = pd.DataFrame(metrics).T[
        [
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "roc_auc",
        ]
    ]

    print(comparison.to_string())

    print("\nPredictions saved:", PREDICTIONS_OUT)
    print("Metrics saved:", METRICS_OUT)
    print("\nSUCCESS")


if __name__ == "__main__":
    main()
