"""手がかりごとの効果を比べる(level 0〜6)。復元の一致も毎回確認。結果は ablation.csv に追記
使い方: python ablation.py swim pan ... a.gif b.gif ..."""
import csv, os, sys, time
import numpy as np
from PIL import Image
import linecodec as L
def load(a):
    if not a.endswith(".gif"): return np.load(f"clips/{a}.npy")
    im = Image.open(a); o = []
    for i in range(im.n_frames): im.seek(i); o.append(np.asarray(im.convert("RGB"))[..., 0])
    return np.stack(o)
OUT = "ablation.csv"
if not os.path.exists(OUT):
    csv.writer(open(OUT, "w", encoding="utf-8-sig", newline="")).writerow(["素材", *[f"level{l}" for l in range(7)], "level5圧縮秒", "level5復元秒"])
for a in sys.argv[1:]:
    v = load(a); r = [os.path.splitext(os.path.basename(a))[0]]; T = []
    for l in range(7):
        t = time.time(); b = L.encode(v, l); t1 = time.time(); ok = bool((L.decode(b) == v).all()); t2 = time.time()
        assert ok, (a, l); r.append(len(b)); T.append((round(t1-t, 1), round(t2-t1, 1)))
    r += T[5]; print(*r, flush=True)
    csv.writer(open(OUT, "a", encoding="utf-8", newline="")).writerow(r)      # 1本ごとに追記
