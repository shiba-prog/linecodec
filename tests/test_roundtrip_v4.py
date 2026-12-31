"""第4版の復元結果が元と一致するかを確かめる。実行: python tests/test_roundtrip_v4.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import linecodec_v4 as V

rng = np.random.default_rng(3)
def rand(*s): return rng.integers(0, 256, s, dtype=np.uint8)
fast = np.full((5, 40, 60, 3), 200, np.uint8)
for f in range(5): fast[f, 10:30, 5+7*f:15+7*f] = (20, 90, 200)
y, x = np.mgrid[0:64, 0:96]
sub = np.stack([np.stack([128+100*np.sin((x+1.3*f)/9+y/13+c) for c in range(3)], -1) for f in range(4)]).round().astype(np.uint8)
cases = {"乱数": rand(3, 17, 33, 3), "1画素": np.zeros((1, 1, 1, 3), np.uint8), "白一色": np.full((3, 20, 5, 3), 255, np.uint8),
         "1行": rand(4, 1, 40, 3), "1列": rand(4, 40, 1, 3), "3x3画素": rand(5, 3, 3, 3), "1枚だけ": rand(1, 20, 20, 3), "グラデーション": np.broadcast_to((np.arange(50)*4+np.arange(40)[:, None])[None, :, :, None], (3, 40, 50, 3)).astype(np.uint8),
         "静止": np.repeat(rand(1, 24, 24, 3), 4, 0),
         "3色": np.array([[0, 0, 0], [255, 0, 0], [1, 2, 3]], np.uint8)[rng.integers(0, 3, (4, 33, 40))], "速い動き": fast, "端数の動き": sub}
for name, v in cases.items():
    assert (V.decode(V.encode(v)) == v).all(), name
print("すべて一致しました")
