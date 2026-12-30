"""復元結果が元と一致するかを確かめる。実行: python tests/test_roundtrip.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import linecodec as L

rng = np.random.default_rng(0)
moving = np.full((5, 40, 60), 255, np.uint8)
for f in range(5):
    moving[f, 10:30, 10 + 3*f:12 + 3*f] = 0
cases = {
    "乱数": rng.integers(0, 256, (3, 17, 33), dtype=np.uint8),
    "1画素": np.zeros((1, 1, 1), np.uint8),
    "白一色": np.full((4, 20, 5), 255, np.uint8),
    "動く線": moving,
}
for name, v in cases.items():
    assert (L.simple_decode(L.simple_encode(v)) == v).all(), name
    for level in range(7):
        assert (L.decode(L.encode(v, level)) == v).all(), (name, level)
print("すべて一致しました")
