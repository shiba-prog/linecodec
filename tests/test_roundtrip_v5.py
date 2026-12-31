"""第5版の復元結果が元と一致するか、壊れたファイルや対応外の入力でエラーになるかを確かめる。実行: python tests/test_roundtrip_v5.py"""
import os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import linecodec_v5 as V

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
bg = rand(6, 24, 40, 3); cases["40枚後に戻る絵"] = np.stack([bg[0] if f in (0, 1, 44) else bg[1+f % 5] for f in range(45)])
pole = np.repeat(rand(1, 24, 60, 3), 40, 0)
for f in range(40): pole[f, :, f:f+8] = (200, 30, 40)
cases["背景を横切る物"] = pole
for name, v in cases.items():
    assert (V.decode(V.encode(v)) == v).all(), name
b = V.encode(cases["乱数"]); h = lambda n, y, x: b[:4]+struct.pack("<3H", n, y, x)+b[10:]
bad = {"空": b"", "先頭だけ": b[:4], "末尾が欠けた": b[:-1], "途中で切れた": b[:len(b)//2], "余りがある": b+b"\0", "途中が違う": b[:200]+bytes([b[200] ^ 255])+b[201:],
       "0枚": h(0, 17, 33), "大きさが違う": h(3, 17, 34), "大きすぎる": h(65535, 65535, 65535), "長すぎる": h(65535, 16, 16), "ほかの形式": b"LCC4"+b[4:]}
ng = {"int16": np.zeros((1, 4, 4, 3), np.int16), "透明つき": np.zeros((1, 4, 4, 4), np.uint8), "0枚": np.zeros((0, 4, 4, 3), np.uint8)}
for f, d in ((V.decode, bad), (V.encode, ng)):
    for name, x in d.items():
        try: f(x)
        except ValueError: continue
        raise AssertionError(name+": エラーになりませんでした")
print("すべて一致し、壊れたファイルと対応外の入力はエラーになりました")
