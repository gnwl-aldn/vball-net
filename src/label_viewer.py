"""
各接触フレームで overlay.mp4 が開くので、次のキーで記入します。

n / f：court_side（手前／奥）
u / o：receive_type（アンダー／オーバー）
x：誤検出（receive_type を空欄にする）
Enter：保存して次の行へ
"""


import argparse, csv, os
import cv2, numpy as np

p = argparse.ArgumentParser()
p.add_argument("--labels", default="labels.csv")
p.add_argument("--runs_root", default="runs")
p.add_argument("--all", action="store_true", help="記入済みの行も表示する")
a = p.parse_args()

with open(a.labels, newline="") as f:
    r = csv.DictReader(f); fields = r.fieldnames; rows = list(r)

def save():
    with open(a.labels, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

todo = [k for k, r in enumerate(rows) if a.all or not (r["court_side"] and r["receive_type"])]
HELP = "a/d:-1/+1  z/c:-10/+10 | n/f:side  u/o:type  x:false | Enter:next b:back q:quit"
cv2.namedWindow("label", cv2.WINDOW_NORMAL)
pos = 0
while 0 <= pos < len(todo):
    row = rows[todo[pos]]
    path = os.path.join(a.runs_root, row["clip"], "overlay.mp4")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print("開けない:", path); pos += 1; continue
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    c = int(float(row["contact_frame"] or 0)); cur = c; move = None
    while move is None:
        cur = max(0, min(n - 1, cur))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
        ok, img = cap.read()
        if not ok: img = np.zeros((480, 854, 3), np.uint8)
        lines = [f"[{pos+1}/{len(todo)}] {row['clip']} #{row['contact_idx']}  frame {cur} (contact {c}, {cur-c:+d})",
                 f"side={row['court_side'] or '-'}  type={row['receive_type'] or '-'}", HELP]
        for j, t in enumerate(lines):
            y = 30 + 30 * j
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("label", img)
        k = cv2.waitKey(0) & 0xFF
        if   k == ord('a'): cur -= 1
        elif k == ord('d'): cur += 1
        elif k == ord('z'): cur -= 10
        elif k == ord('c'): cur += 10
        elif k == ord('n'): row["court_side"] = "near"
        elif k == ord('f'): row["court_side"] = "far"
        elif k == ord('u'): row["receive_type"] = "under"
        elif k == ord('o'): row["receive_type"] = "over"
        elif k == ord('x'): row["receive_type"] = ""
        elif k in (10, 13, 32): move = 1
        elif k == ord('b'): move = -1
        elif k == ord('q'): move = 0
    cap.release(); save()
    if move == 0: break
    pos = max(0, pos + move)
cv2.destroyAllWindows()
EOF
ls -l label_viewer.py