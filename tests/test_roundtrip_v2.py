"""第2版の復元結果が元と一致するかを確かめる。実行: python tests/test_roundtrip_v2.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import linecodec_v2 as V

rng = np.random.default_rng(0)
def levels(k):                 # 途中の濃さをちょうど k 種類使う画像
    p = np.sort(rng.choice(np.arange(1, 255), k, replace=False)).astype(np.uint8)
    v = np.r_[np.uint8(0), p, np.uint8(255)][rng.integers(0, k+2, (4, 40, 50))]; v[0].flat[:k] = p
    return v
moving = np.full((5, 40, 60), 255, np.uint8)
for f in range(5): moving[f, 10:30, 10+3*f:12+3*f] = 0
cases = {"乱数": rng.integers(0, 256, (3, 17, 33), dtype=np.uint8), "1画素": np.zeros((1, 1, 1), np.uint8),
         "白一色": np.full((4, 20, 5), 255, np.uint8), "灰色一色": np.full((3, 20, 20), 100, np.uint8), "動く線": moving,
         "1行": rng.integers(0, 256, (5, 1, 40), dtype=np.uint8), "1列": rng.integers(0, 256, (5, 40, 1), dtype=np.uint8),
         **{f"途中の濃さ{k}種類": levels(k) for k in (1, 2, 127, 128, 129, 254)}}
for name, v in cases.items():
    assert (V.decode(V.encode(v)) == v).all(), name
print("すべて一致しました")
