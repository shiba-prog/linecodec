"""第4版で圧縮し、容量と復元の一致を表示する。
使い方: python measure_v4.py 連番PNGのフォルダー または color_clips/flat.npy"""
import glob, os, re, sys, time
import numpy as np
from PIL import Image
import linecodec_v4 as V
def load(a):
    if a.endswith(".npy"): return np.load(a)
    f = sorted(glob.glob(os.path.join(a, "*.png")), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))])
    if not f: sys.exit(f"{a}: PNGが見つかりません")
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in f])
if len(sys.argv) < 2: sys.exit(__doc__)
for a in sys.argv[1:]:
    v = load(a); t = time.time(); b = V.encode(v); t = time.time()-t
    assert (V.decode(b) == v).all(), a
    print(f"{a}: {v.shape[0]}枚 {v.shape[2]}x{v.shape[1]} / {len(b)} バイト / 圧縮 {t:.0f}秒 / 復元一致", flush=True)
