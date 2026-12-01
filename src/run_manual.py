"""一括実行用スクリプト
記録した枠と接触フレームを使って、receive_pipeline.py をまとめて実行します。runs_roi/ に前回の fixes.json があれば、それも自動で使います。"""


cat > run_manual.py <<'EOF'
import csv, os, subprocess, sys
CLIPS = os.path.expanduser("~/volleyball_project/clips")
extra = sys.argv[1:]          # 例: --no_interactive
for r in csv.DictReader(open("contacts_manual.csv")):
    n = r["clip"]
    if not r["contact_frames"]:
        print(f"skip(レシーブなし): {n}"); continue
    cmd = ["python3", "receive_pipeline.py", "--video", f"{CLIPS}/{n}.mp4",
           "--ball_csv", f"../out_roi/{n}/{n}_predict_ball.csv",
           "--out_dir", f"runs_roi/{n}", "--init_box", r["init_box"],
           "--contact_frames", r["contact_frames"]] + extra
    fx = f"runs_roi/{n}/fixes.json"
    if os.path.exists(fx): cmd += ["--fixes", fx]
    print("===", n); subprocess.run(cmd)
EOF