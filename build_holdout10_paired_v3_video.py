from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent

VIDEO_FILE = ROOT / "evidence/04_heldout_video_output.txt"
PHYSIO_FILE = ROOT / "evidence/holdout10/holdout10_window_predictions.csv"
OUT = ROOT / "results/fusion/holdout10_paired_v3_video.csv"

HOLDOUT = [24, 27, 30, 33, 36, 39, 42, 45, 48, 51]

# --------------------------------------------------
# 1. Read video scores
# --------------------------------------------------

if not VIDEO_FILE.exists():
    raise FileNotFoundError(VIDEO_FILE)

video_text = VIDEO_FILE.read_text()

pattern = re.compile(
    r"\('s(\d+)_T([123])',\s*\d+,\s*\d+,\s*([0-9.]+)\)"
)

video_rows = []

for participant, task, score in pattern.findall(video_text):
    video_rows.append({
        "participant": int(participant),
        "task": int(task),
        "video_score": float(score)
    })

video = pd.DataFrame(video_rows)

if len(video) != 30:
    raise ValueError(f"Expected 30 video scores, found {len(video)}")

if video.duplicated(["participant", "task"]).any():
    raise ValueError("Duplicate participant-task video scores")

if set(video["participant"]) != set(HOLDOUT):
    raise ValueError("Video participant IDs do not match holdout10")

if not video["video_score"].between(0, 1).all():
    raise ValueError("Video scores outside [0, 1]")

# --------------------------------------------------
# 2. Read V3 physiology predictions
# --------------------------------------------------

if not PHYSIO_FILE.exists():
    raise FileNotFoundError(PHYSIO_FILE)

physio = pd.read_csv(PHYSIO_FILE)

required = {
    "participant_id",
    "task",
    "start_s",
    "end_s",
    "label",
    "v3_distress_score"
}

missing = required - set(physio.columns)

if missing:
    raise ValueError(f"Missing physiology columns: {missing}")

physio["participant_id"] = physio["participant_id"].astype(int)
physio["task"] = physio["task"].astype(int)

physio = physio[
    physio["participant_id"].isin(HOLDOUT)
].copy()

# T1: exclude calibration/boundary windows.
# Retain windows starting at or after 90 seconds.
# T2/T3: retain all available windows.
physio = physio[
    ((physio["task"] == 1) & (physio["start_s"] >= 90)) |
    (physio["task"].isin([2, 3]))
].copy()

if physio.empty:
    raise ValueError("No physiology rows remain after filtering")

if physio["v3_distress_score"].isna().any():
    raise ValueError("Missing V3 distress scores")

# --------------------------------------------------
# 3. Aggregate physiology to participant-task level
# --------------------------------------------------

paired_physio = (
    physio.groupby(["participant_id", "task"])
    .agg(
        physio_score=("v3_distress_score", "mean"),
        n_physio_windows=("v3_distress_score", "count"),
        label=("label", "first"),
        label_count=("label", "nunique")
    )
    .reset_index()
)

if (paired_physio["label_count"] != 1).any():
    raise ValueError("Inconsistent labels within participant-task groups")

paired_physio = paired_physio.drop(columns="label_count")

paired_physio = paired_physio.rename(
    columns={"participant_id": "participant"}
)

if len(paired_physio) != 30:
    raise ValueError(
        f"Expected 30 physiology groups, got {len(paired_physio)}"
    )

if (paired_physio["n_physio_windows"] == 0).any():
    raise ValueError("A participant-task group has no physiology windows")

# --------------------------------------------------
# 4. Pair video and physiology
# --------------------------------------------------

paired = paired_physio.merge(
    video,
    on=["participant", "task"],
    how="inner",
    validate="one_to_one"
)

paired = paired.sort_values(
    ["participant", "task"]
).reset_index(drop=True)

paired["task"] = paired["task"].map({
    1: "T1",
    2: "T2",
    3: "T3"
})

if len(paired) != 30:
    raise ValueError(f"Expected 30 paired rows, got {len(paired)}")

if paired.isna().any().any():
    raise ValueError("Missing values in paired dataset")

if paired["participant"].nunique() != 10:
    raise ValueError("Expected exactly 10 participants")

expected_labels = {
    "T1": 0,
    "T2": 1,
    "T3": 1
}

for task, expected in expected_labels.items():
    actual = paired.loc[paired["task"] == task, "label"].unique()
    if len(actual) != 1 or actual[0] != expected:
        raise ValueError(f"Incorrect labels for {task}: {actual}")

if not paired["physio_score"].between(0, 1).all():
    raise ValueError("V3 scores outside [0, 1]")

# --------------------------------------------------
# 5. Save
# --------------------------------------------------

OUT.parent.mkdir(parents=True, exist_ok=True)

paired = paired[
    [
        "participant",
        "task",
        "label",
        "video_score",
        "physio_score",
        "n_physio_windows"
    ]
]

paired.to_csv(OUT, index=False)

print("\n========== HOLDOUT10 V3 + VIDEO DATASET ==========")
print("Shape:", paired.shape)
print("Participants:", paired["participant"].nunique())
print("Task counts:", paired["task"].value_counts().to_dict())
print("Label counts:", paired["label"].value_counts().to_dict())

print("\nPhysiology windows per group:")
print(paired["n_physio_windows"].describe())

print("\nScore ranges:")
print(paired[["video_score", "physio_score"]].agg(["min", "max", "mean"]))

print("\nPaired dataset:")
print(paired.to_string(index=False))

print("\nSaved:", OUT)
print("\nSUCCESS")
