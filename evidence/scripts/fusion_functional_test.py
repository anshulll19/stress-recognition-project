import os, requests
B = "http://127.0.0.1:8000"
D = "data/ubfc_test_upload"
BVP = f"{D}/drive-download-20261111T175556Z-1-001"
EDA = f"{D}/drive-download-20261111T175919Z-1-001"
CLIPS = os.path.expanduser("~/Downloads/clips/converted")
PIDS = ["s24","s27","s30","s33","s36","s39","s42","s45","s48","s51"]

def up(url, pid, t):
    with open(f"{BVP}/bvp_{pid}_{t}.csv","rb") as b, open(f"{EDA}/eda_{pid}_{t}.csv","rb") as e:
        return requests.post(url, files={"bvp_file": b, "eda_file": e})

for pid in PIDS:
    sid = requests.post(f"{B}/api/physiology/sessions",
        json={"participant_id": pid, "model_version": "v3"}).json()["session_id"]
    up(f"{B}/api/physiology/sessions/{sid}/baseline", pid, "T1")
    requests.post(f"{B}/api/physiology/sessions/{sid}/baseline/calibrate")
    for t in ["T2", "T3"]:
        up(f"{B}/api/physiology/sessions/{sid}/tasks/{t}", pid, t)
        with open(f"{CLIPS}/{pid}_{t}.mp4","rb") as f:
            v = requests.post(f"{B}/api/video/analyze", files={"video": f},
                data={"participant_id": pid}).json()
        r = requests.post(f"{B}/api/fusion/analyze", json={
            "physiology_session_id": sid, "physiology_task_id": t,
            "video_result_id": v["video_result_id"], "pairing_user_asserted": True}).json()
        print(pid, t, r.get("modality"), "video", r.get("video_score"),
              "physio", r.get("physio_score"), "blend", r.get("blend_score"),
              "match", r.get("participant_match"))