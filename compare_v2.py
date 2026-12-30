"""第1版(level 5)と第2版の容量を比べる。復元の一致も確認する。
使い方: python compare_v2.py swim pan a.gif   (自作素材は先に make_clips.py で作る)"""
import sys
import numpy as np
from PIL import Image
import linecodec as L, linecodec_v2 as V
def load(a):
    if not a.endswith(".gif"): return np.load(f"clips/{a}.npy")
    im = Image.open(a); o = []
    for i in range(im.n_frames):
        im.seek(i); x = np.asarray(im.convert("RGB"))
        if (x != x[..., :1]).any(): sys.exit(f"{a}: 色つきGIFには未対応です")
        o.append(x[..., 0])
    return np.stack(o)
for a in sys.argv[1:] or ["swim", "boil", "pan", "panfrac"]:
    v = load(a); n1 = len(L.encode(v, 5)); b = V.encode(v)
    assert (V.decode(b) == v).all(), a
    print(f"{a}: 第1版 {n1} / 第2版 {len(b)} バイト ({(len(b)/n1-1)*100:+.1f}%)", flush=True)
