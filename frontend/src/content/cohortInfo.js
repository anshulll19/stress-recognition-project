// Values copied from models/deployment_candidate/manifest.json.
export const WESAD = {
  rows: [
    ["Model", "CNN-TCN-LSTM (classifier.keras)"],
    ["Input", "3840 samples (60 s at 64 Hz), wrist BVP"],
    ["Training subjects", "12 (S11, S13, S14, S15, S16, S17, S2, S3, S5, S7, S8, S9)"],
    ["Validation subjects", "3 (S10, S4, S6), used for checkpoint selection"],
    ["Windows", "649 training, 163 validation"],
    ["Training class counts", "505 non-stress, 144 stress"],
    ["Best epoch", "27 (validation loss 0.3092)"],
    ["Seed", "42"],
  ],
  note: "Subject-level validation was used for checkpoint selection. This score is not an independent test result and must not be reported as the corrected LOSO performance.",
};
