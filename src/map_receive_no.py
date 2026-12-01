"""
使い方（labels.csv の court_side と receive_type を記入し終えてから）

python3 map_receive_no.py を実行します。receive_map.csv ができて、各接触の対応状況が表示されます。
auto：対象選手と同じ側のレシーブ数が log と一致したので、自動で対応づけた
要確認：数が合わない。log_candidates の候補（receive_no と position）を見て、receive_no 列を手で埋める
logなし：評価が未記録（ラリー11〜31）
python3 map_receive_no.py --apply を実行します。正しい receive_no を付けたアンダーの行だけが、runs_mapped/ に書き出されます。
重回帰を回します。
bash
LOG=~/volleyball_project/clips/receive_log.csv
POSE=prep_knee_angle,prep_trunk_tilt,prep_hip_height,move_hip_disp,move_hip_dx,move_stance_width,face_forearm_angle,face_arm_asym,face_elbow_angle,face_wrist_gap,contact_knee_angle,contact_trunk_tilt,contact_wrist_hip
python3 fit_receive_model.py --features_glob "runs_mapped/*/features.csv" --receive_log $LOG --out model_A.json            # 代表6個
python3 fit_receive_model.py --features_glob "runs_mapped/*/features.csv" --receive_log $LOG --f
"""

import argparse, glob, os
import pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--log", default=os.path.expanduser("~/volleyball_project/clips/receive_log.csv"))
p.add_argument("--apply", action="store_true", help="receive_map.csv を features に反映")
a = p.parse_args()
MAP = "receive_map.csv"
feats = pd.concat(pd.read_csv(f) for f in glob.glob("runs_roi/*/features.csv"))
feats["contact_frame"] = feats["contact_frame"].astype(int)

if not a.apply:
    log = pd.read_csv(a.log); lab = pd.read_csv("labels.csv")
    lab["contact_frame"] = lab["contact_frame"].astype(int)
    m = feats[["clip", "match_id", "rally_no", "contact_frame"]].merge(
        lab[["clip", "contact_frame", "court_side", "receive_type"]],
        on=["clip", "contact_frame"], how="left").reset_index(drop=True)
    m["side_jp"] = m["court_side"].map({"near": "手前", "far": "奥"})
    m["status"] = ""; m["log_candidates"] = ""; m["receive_no"] = pd.NA
    for (clip, s), g in m.groupby(["clip", "side_jp"], dropna=False):
        g = g.sort_values("contact_frame")
        if pd.isna(s):
            m.loc[g.index, "status"] = "court_side未記入"; continue
        r0 = g.iloc[0]
        c = log[(log.match_id == r0.match_id) & (log.rally_no == int(r0.rally_no))
                & (log.court_side == s)].sort_values("receive_no")
        m.loc[g.index, "log_candidates"] = ";".join(
            f"{x.receive_no}(pos{x.position},acc{x.receive_accuracy_label})" for x in c.itertuples())
        if c.empty:
            m.loc[g.index, "status"] = "logなし"
        elif len(c) == len(g):
            m.loc[g.index, "receive_no"] = c["receive_no"].values; m.loc[g.index, "status"] = "auto"
        else:
            m.loc[g.index, "status"] = "要確認"
    cols = ["clip", "rally_no", "contact_frame", "court_side", "receive_type", "status", "log_candidates", "receive_no"]
    m.sort_values(["clip", "contact_frame"])[cols].to_csv(MAP, index=False)
    print(m["status"].value_counts().to_string())
    print("\n要確認の行（receive_map.csv の receive_no を手で埋める）:")
    print(m[m.status == "要確認"][cols].to_string(index=False))
else:
    mp = pd.read_csv(MAP)
    keep = mp[mp.receive_no.notna() & (mp.receive_type == "under")]
    n = 0
    for clip, g in keep.groupby("clip"):
        f = feats[feats.clip == clip].drop(columns="receive_no").merge(
            g[["contact_frame", "receive_no"]].astype(int), on="contact_frame")
        os.makedirs(f"runs_mapped/{clip}", exist_ok=True)
        f.to_csv(f"runs_mapped/{clip}/features.csv", index=False); n += len(f)
    print(f"runs_mapped/ に {n} 件を書き出しました")
EOF