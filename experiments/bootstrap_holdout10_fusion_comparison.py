
#!/usr/bin/env python3

"""
Participant-clustered bootstrap comparison of:
- Video-only
- V5-only
- Video + V5
- Video + V3

10,000 bootstrap iterations.
Participants are resampled as clusters, retaining all three tasks.
No models are trained or modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

V5_PATH = (
    ROOT / "results/fusion/holdout10_paired_video_v5.csv"
)

V3_PATH = (
    ROOT / "results/fusion/holdout10_paired_v3_video.csv"
)

OUTPUT_PATH = (
    ROOT / "results/fusion/holdout10_fusion_bootstrap.csv"
)

N_BOOTSTRAP = 10_000
RANDOM_STATE = 42
THRESHOLD = 0.50

rng = np.random.default_rng(RANDOM_STATE)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(data, score_column):

    y = data["label"].to_numpy(dtype=int)
    scores = data[score_column].to_numpy(dtype=float)

    predictions = (scores >= THRESHOLD).astype(int)

    return {
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "roc_auc": roc_auc_score(y, scores),
    }


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def main():

    print("=" * 72)
    print("HOLDOUT-10 PARTICIPANT-CLUSTERED BOOTSTRAP")
    print("=" * 72)

    if not V5_PATH.exists():
        raise FileNotFoundError(V5_PATH)

    if not V3_PATH.exists():
        raise FileNotFoundError(V3_PATH)

    v5 = pd.read_csv(V5_PATH)
    v3 = pd.read_csv(V3_PATH)

    required_v5 = {
        "participant",
        "task",
        "label",
        "video_score",
        "v5_calibrated_score",
        "fusion_50_50",
    }

    required_v3 = {
        "participant",
        "task",
        "label",
        "video_score",
        "physio_score",
    }

    if not required_v5.issubset(v5.columns):
        raise ValueError(
            f"Missing V5 columns: {required_v5 - set(v5.columns)}"
        )

    if not required_v3.issubset(v3.columns):
        raise ValueError(
            f"Missing V3 columns: {required_v3 - set(v3.columns)}"
        )

    # Construct V3 50:50 fusion from the existing paired scores.
    v3["fusion_v3_50_50"] = (
        0.5 * v3["video_score"]
        + 0.5 * v3["physio_score"]
    )

    # Confirm the two experiments use the same observations.
    keys = ["participant", "task"]

    v5_keys = set(map(tuple, v5[keys].to_numpy()))
    v3_keys = set(map(tuple, v3[keys].to_numpy()))

    if v5_keys != v3_keys:
        raise ValueError(
            "V3 and V5 datasets do not contain identical "
            "participant-task observations."
        )

    v3_check = v3[keys + ["label"]].merge(
        v5[keys + ["label"]],
        on=keys,
        suffixes=("_v3", "_v5"),
        validate="one_to_one",
    )

    if not (
        v3_check["label_v3"] == v3_check["label_v5"]
    ).all():
        raise ValueError("V3 and V5 labels do not match.")

    if v5["participant"].nunique() != 10:
        raise ValueError("Expected exactly 10 participants.")

    if len(v5) != 30:
        raise ValueError("Expected exactly 30 observations.")

    if v5.groupby("participant").size().ne(3).any():
        raise ValueError(
            "Every participant must have exactly three task rows."
        )

    # Sort to ensure stable participant/task order.
    v5 = v5.sort_values(
        ["participant", "task"]
    ).reset_index(drop=True)

    v3 = v3.sort_values(
        ["participant", "task"]
    ).reset_index(drop=True)

    # Align V3 and V5 rows exactly.
    if not (
        (v3[keys] == v5[keys]).all().all()
    ):
        raise ValueError("Participant-task alignment failed.")

    participants = sorted(v5["participant"].unique())

    print("\nDATA VALIDATION")
    print("-" * 72)
    print("Participants:", len(participants))
    print("Observations:", len(v5))
    print("Tasks per participant: 3")
    print("Bootstrap iterations:", N_BOOTSTRAP)

    # --------------------------------------------------------
    # MODEL SCORE DEFINITIONS
    # --------------------------------------------------------

    models = {
        "video_only": v5["video_score"].to_numpy(),
        "v5_only": v5["v5_calibrated_score"].to_numpy(),
        "video_v5_50_50": v5["fusion_50_50"].to_numpy(),
        "video_v3_50_50": v3["fusion_v3_50_50"].to_numpy(),
    }

    labels = v5["label"].to_numpy(dtype=int)

    # --------------------------------------------------------
    # OBSERVED METRICS
    # --------------------------------------------------------

    observed = {}

    for name, scores in models.items():

        predictions = (scores >= THRESHOLD).astype(int)

        observed[name] = {
            "balanced_accuracy": balanced_accuracy_score(
                labels, predictions
            ),
            "roc_auc": roc_auc_score(labels, scores),
        }

    print("\nOBSERVED METRICS")
    print("-" * 72)

    for name, metrics in observed.items():
        print(
            f"{name:20s} "
            f"BA={metrics['balanced_accuracy']:.4f} "
            f"AUC={metrics['roc_auc']:.4f}"
        )

    # --------------------------------------------------------
    # PARTICIPANT-CLUSTERED BOOTSTRAP
    # --------------------------------------------------------

    comparisons = [
        ("video_v5_50_50", "video_only"),
        ("video_v5_50_50", "v5_only"),
        ("video_v5_50_50", "video_v3_50_50"),
    ]

    bootstrap_differences = {
        (model_a, model_b, metric): []
        for model_a, model_b in comparisons
        for metric in ["balanced_accuracy", "roc_auc"]
    }

    # Each participant contributes all three tasks.
    participant_rows = {
        participant: np.where(
            v5["participant"].to_numpy() == participant
        )[0]
        for participant in participants
    }

    print("\nRUNNING BOOTSTRAP")
    print("-" * 72)

    for iteration in range(N_BOOTSTRAP):

        sampled_participants = rng.choice(
            participants,
            size=len(participants),
            replace=True,
        )

        # Repeated participants remain repeated clusters.
        indices = np.concatenate([
            participant_rows[p]
            for p in sampled_participants
        ])

        y_boot = labels[indices]

        boot_metrics = {}

        for name, scores in models.items():

            sampled_scores = scores[indices]

            predictions = (
                sampled_scores >= THRESHOLD
            ).astype(int)

            boot_metrics[name] = {
                "balanced_accuracy": balanced_accuracy_score(
                    y_boot, predictions
                ),
                "roc_auc": roc_auc_score(
                    y_boot, sampled_scores
                ),
            }

        for model_a, model_b in comparisons:

            for metric in [
                "balanced_accuracy",
                "roc_auc",
            ]:

                difference = (
                    boot_metrics[model_a][metric]
                    - boot_metrics[model_b][metric]
                )

                bootstrap_differences[
                    (model_a, model_b, metric)
                ].append(difference)

        if (iteration + 1) % 2000 == 0:
            print(
                f"Completed {iteration + 1}/{N_BOOTSTRAP}"
            )

    # --------------------------------------------------------
    # SUMMARIZE DIFFERENCES
    # --------------------------------------------------------

    results = []

    print("\nBOOTSTRAP DIFFERENCES")
    print("-" * 72)

    for (model_a, model_b, metric), values in (
        bootstrap_differences.items()
    ):

        values = np.asarray(values)

        observed_difference = (
            observed[model_a][metric]
            - observed[model_b][metric]
        )

        ci_lower, ci_upper = np.percentile(
            values,
            [2.5, 97.5],
        )

        probability_nonpositive = np.mean(values <= 0)

        row = {
            "comparison": f"{model_a} minus {model_b}",
            "metric": metric,
            "observed_difference": observed_difference,
            "bootstrap_mean_difference": values.mean(),
            "ci_2.5": ci_lower,
            "ci_97.5": ci_upper,
            "fraction_bootstrap_le_zero": probability_nonpositive,
        }

        results.append(row)

        print(f"\n{row['comparison']}")
        print("Metric:", metric)
        print(
            "Observed difference:",
            f"{observed_difference:+.4f}",
        )
        print(
            "Bootstrap mean difference:",
            f"{values.mean():+.4f}",
        )
        print(
            "95% percentile CI:",
            f"[{ci_lower:+.4f}, {ci_upper:+.4f}]",
        )
        print(
            "Fraction of bootstrap differences <= 0:",
            f"{probability_nonpositive:.4f}",
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    result_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 72)
    print("BOOTSTRAP COMPLETED")
    print("=" * 72)

    print(result_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    ))

    print("\nSaved:", OUTPUT_PATH)

    print(
        "\nInterpretation: intervals are participant-clustered "
        "percentile bootstrap intervals. With only 10 independent "
        "participants, uncertainty remains substantial."
    )


if __name__ == "__main__":
    main()
