"""記録用スクリプト
クリップごとに、最初のフレームで選手を囲み、動画を送りながら接触フレームを記録します。結果は contacts_manual.csv に保存されます。

作業の流れ

python3 contact_marker.py を実行し、クリップごとに次の操作をします。
選手を囲んで Enter
a / d（1フレーム）、q / e（10フレーム）で動画を送る
接触の瞬間で m を押す（記録されたフレームは赤文字になる）
Enter で保存して次のクリップへ
対象選手がアンダーでレシーブしていないクリップは n で飛ばす
Esc で途中終了できます。次に起動すると、続きから再開します。
python3 run_manual.py で一括実行します。乗り移りの確認で止めたくない場合は、python3 run_manual.py --no_interactive にしてください。
python3 make_label_template.py --runs_root runs_roi --out labels.csv を実行して、ラベルを記入します。

注意点

--contact_frames で指定した接触は、すべてアンダーとして扱われます。なので、m を押すのは対象選手のアンダーレシーブだけにしてください。オーバーや別の選手の接触は記録しません。
資料の2ページにあるとおり、接触フレームを手動で指定すると、ボール由来の特徴量4個が欠損する可能性があります。今回はボール検出が改善しているので、出るクリップが増えるかもしれません。一括実行が終わったら、何個出たかを確認しましょう。

"""

import argparse, csv, glob, os
import cv2

p = argparse.ArgumentParser()
p.add_argument("--clips", default=os.path.expanduser("~/volleyball_project/clips/0609_03_rally*.mp4"))
p.add_argument("--out", default="contacts_manual.csv")
a = p.parse_args()

done = {}
if os.path.exists(a.out):
    for r in csv.DictReader(open(a.out)): done[r["clip"]] = r
def save():
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "init_box", "contact_frames"])
        w.writeheader(); w.writerows(done[k] for k in sorted(done))

HELP = "a/d:-1/+1  q/e:-10/+10  m:mark/unmark  Enter:save&next  n:no receive  Esc:quit"
cv2.namedWindow("mark", cv2.WINDOW_NORMAL)
for v in sorted(glob.glob(a.clips)):
    name = os.path.splitext(os.path.basename(v))[0]
    if name in done: continue
    cap = cv2.VideoCapture(v); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, f0 = cap.read()
    print(f"\n{name}: 対象選手をドラッグで囲んで Enter")
    x, y, w, h = cv2.selectROI("mark", f0, showCrosshair=False)
    if w == 0: print("枠なし → スキップ"); continue
    box = f"{x},{y},{w},{h}"; cur = 0; marks = []; act = None
    while act is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur); ok, img = cap.read()
        if not ok: img = f0.copy()
        col = (0, 0, 255) if cur in marks else (255, 255, 255)
        for j, t in enumerate([f"{name}  frame {cur}/{N-1}", f"contacts: {sorted(marks)}", HELP]):
            cv2.putText(img, t, (10, 35 + 35*j), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(img, t, (10, 35 + 35*j), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col if j < 2 else (255, 255, 255), 2)
        cv2.imshow("mark", img); k = cv2.waitKey(0) & 0xFF
        if   k == ord('a'): cur = max(0, cur - 1)
        elif k == ord('d'): cur = min(N - 1, cur + 1)
        elif k == ord('q'): cur = max(0, cur - 10)
        elif k == ord('e'): cur = min(N - 1, cur + 10)
        elif k == ord('m'): marks.remove(cur) if cur in marks else marks.append(cur)
        elif k in (10, 13): act = "save"
        elif k == ord('n'): marks = []; act = "save"
        elif k == 27: act = "quit"
    cap.release()
    if act == "quit": break
    done[name] = {"clip": name, "init_box": box, "contact_frames": ",".join(map(str, sorted(marks)))}
    save(); print(f"保存: {name} box={box} contacts={sorted(marks)}")
cv2.destroyAllWindows()
EOF