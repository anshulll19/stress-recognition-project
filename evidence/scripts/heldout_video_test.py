import glob, os, requests, numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

URL = "http://127.0.0.1:8000/api/video/analyze"
CLIPS = os.path.expanduser("~/Downloads/clips/converted")
files = sorted(glob.glob(os.path.join(CLIPS, "*.mp4")))
print("found", len(files), "clips")

y, s, subj, rows = [], [], [], []
for f in files:
    name = os.path.basename(f)[:-4]
    pid, task = name.split("_")
    with open(f, "rb") as fh:
        r = requests.post(URL, files={"video": fh}, data={"participant_id": pid}).json()
    if "windows" not in r:
        rows.append((name, "ERROR", str(r)[:200]))
        continue
    for w in r["windows"]:
        if w["reliable"] and w["distress_score"] is not None:
            y.append(0 if task == "T1" else 1)
            s.append(w["distress_score"])
            subj.append(pid)
    rows.append((name, r["reliable_windows"], r["total_windows"],
                 r["session_summary"]["mean_distress_score"]))

for r in rows:
    print(r)
if len(y) == 0:
    print("No reliable windows scored. Check rows above and that the backend is running.")
    raise SystemExit(1)

y, s, subj = np.array(y), np.array(s), np.array(subj)
print("\nwindows:", len(y), "rest:", int((y == 0).sum()), "task:", int((y == 1).sum()))
print("AUC:", round(roc_auc_score(y, s), 4))
print("balanced acc @0.5:", round(balanced_accuracy_score(y, s >= 0.5), 4))
print("\nper participant:")
for p in sorted(set(subj)):
    m = subj == p
    if len(set(y[m])) == 2:
        print(p, "AUC", round(roc_auc_score(y[m], s[m]), 3),
              "bal.acc", round(balanced_accuracy_score(y[m], s[m] >= 0.5), 3))
    else:
        print(p, "only one class has reliable windows")