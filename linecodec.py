"""線画アニメ用の可逆コーデック試作。

simple : 前フレームとの差分 + zlib(いちばん基本の形)
model  : 周囲の画素と前フレームから次の画素を予測し、適応型の算術符号で書く
         level 0 = 同じフレーム内だけを見る
         level 1 = + 前フレームの同じ位置も見る
         level 2 = + 16x16ブロックごとの動きも追う
         level 3 = + 前フレームの「いちばん近い線までの距離と向き」も使う
         level 4 = + 線のずれを隣の画素へ引き継ぎ、ずれを直した前フレームも使う
         level 5 = 対照実験: level 4 と同じ数だけ、普通の画素の手がかりを増やしたもの
                   (level 3, 4 の線の距離は使わない。いちばん成績が良いので既定値)
         level 6 = level 4 と 5 の両方の手がかりを使う
使い方: python linecodec.py encode in.npy out.lac / decode in.lac out.npy
"""
import struct, sys, zlib
import numpy as np
from numba import njit

# ---------- 基本形 ----------
def simple_encode(v):
    d = v.copy(); d[1:] = v[1:] - v[:-1]          # uint8なので自動的に mod 256
    return struct.pack("<3H", *v.shape) + zlib.compress(d.tobytes(), 9)
def simple_decode(b):
    d = np.frombuffer(zlib.decompress(b[6:]), np.uint8).reshape(struct.unpack("<3H", b[:6]))
    return np.cumsum(d, axis=0, dtype=np.uint8)

# ---------- 予測 + 算術符号 ----------
B, R, TB = 16, 7, 18           # ブロック幅, 動きの探索範囲(±), 表の大きさ(2^TB)
INK, DR = 192, 6               # 線とみなす濃さ(未満), 線を探す範囲(±画素)
def _tables():
    x = np.arange(-2047, 2048)
    sq = np.clip(np.round(4096/(1+np.exp(-x/256))), 1, 4095).astype(np.int64)
    p = np.clip(np.arange(4096), 1, 4095)
    st = np.clip(np.round(256*np.log(p/(4096-p))), -2047, 2047).astype(np.int64)
    return st, sq
STR, SQ = _tables()

@njit(cache=True)
def q(v):                      # 画素を 白 / 薄い / 濃い / 黒 の4種類にまとめる
    return 0 if v >= 250 else (1 if v >= 128 else (2 if v > 5 else 3))

@njit(cache=True)
def code_bit(bit, enc, rc, buf, T, cnt, wt, h, wsel, st):
    """1ビットを符号化/復号。rc=[low, high, code, pos]。計算は全て整数。"""
    dot = 0; NM = len(h)
    for i in range(NM):
        st[i] = STR[T[i, h[i]] >> 4]; dot += wt[wsel, i]*st[i]
    s = min(2047, max(-2047, dot >> 16)); p = SQ[s+2047]     # bit=1 の確率(12bit)
    mid = rc[0] + ((rc[1]-rc[0]) >> 12)*p
    if not enc: bit = 1 if rc[2] <= mid else 0
    if bit: rc[1] = mid
    else: rc[0] = mid+1
    while ((rc[0] ^ rc[1]) & 0xFF000000) == 0:
        if enc: buf[rc[3]] = rc[1] >> 24
        else: rc[2] = ((rc[2] << 8) & 0xFFFFFFFF) | (buf[rc[3]] if rc[3] < len(buf) else 0)
        rc[3] += 1
        rc[0] = (rc[0] << 8) & 0xFFFFFFFF; rc[1] = ((rc[1] << 8) & 0xFFFFFFFF) | 255
    err = ((bit << 12) - p)*8
    for i in range(NM):
        wt[wsel, i] += (st[i]*err + 4096) >> 13
        k = h[i]; c = cnt[i, k]; t = T[i, k]                 # 初めは速く、慣れたらゆっくり学習
        T[i, k] = t + ((65535 if bit else 0) - t)//(c+2)
        if c < 250: cnt[i, k] = c+1
    return bit

@njit(cache=True)
def best_motion(cur, prev, y0, x0, H, W, lm):
    best, by, bx = 1 << 60, 0, 0
    for k in range(-1, (2*R+1)**2):
        dy, dx = (lm[0], lm[1]) if k < 0 else (k//(2*R+1)-R, k % (2*R+1)-R)
        c = 0 if k < 0 else 24 + 4*(abs(dy)+abs(dx))
        for y in range(y0, min(y0+B, H)):
            for x in range(x0, min(x0+B, W)):
                yy = min(H-1, max(0, y+dy)); xx = min(W-1, max(0, x+dx))
                c += abs(np.int64(cur[y, x]) - np.int64(prev[yy, xx]))
            if c >= best: break
        if c < best: best, by, bx = c, dy, dx
    return by, bx

@njit(cache=True)
def nearest_line(img, oy, ox):
    """各画素から、いちばん近い線の画素へのずれ(oy, ox)を求める。範囲内になければ 99。"""
    H, W = img.shape; best = np.full((H, W), 9999, np.int64); oy[:] = 99; ox[:] = 99
    for y in range(H):
        for x in range(W):
            if img[y, x] < INK:
                for a in range(max(0, y-DR), min(H, y+DR+1)):
                    for b in range(max(0, x-DR), min(W, x+DR+1)):
                        d = (y-a)*(y-a)+(x-b)*(x-b)
                        if d < best[a, b]: best[a, b] = d; oy[a, b] = y-a; ox[a, b] = x-b

@njit(cache=True)
def coarse(a, b):              # ずれを「距離の段階 x 8方向」にまとめる
    if a == 99: return 0
    d = a*a+b*b
    if d == 0: return 1
    k = 0 if d <= 1 else (1 if d <= 2 else (2 if d <= 5 else (3 if d <= 10 else (4 if d <= 20 else 5))))
    return 2 + k*8 + (4 if a > 0 else 0) + (2 if b > 0 else 0) + (1 if abs(a) > abs(b) else 0)

@njit(cache=True)
def run(v, buf, enc, level):
    N, H, W = v.shape; M = (1 << TB)-1
    NM = 5 if level <= 2 else (7 if level == 3 else (11 if level == 6 else 8))
    oy = np.full((H, W), 99, np.int64); ox = np.full((H, W), 99, np.int64); sh = np.zeros((2, W+2, 2), np.int64)
    T = np.full((NM, M+1), 32768, np.int64); cnt = np.zeros((NM, M+1), np.int64)
    wt = np.full((1024, NM), 100000//NM, np.int64); st = np.zeros(NM, np.int64); h = np.zeros(NM, np.int64)
    rc = np.array([0, 0xFFFFFFFF, 0, 0], np.int64)
    if not enc:
        for _ in range(4):
            rc[2] = (rc[2] << 8) | (buf[rc[3]] if rc[3] < len(buf) else 0); rc[3] += 1
    p = np.full((H+4, W+6), 255, np.int64)                   # 復号済みの現フレーム(余白つき)
    mv = np.zeros((H//B+1, W//B+1, 2), np.int64); nb = 2*R+1
    for f in range(N):
        prev = v[f-1] if f else v[0]
        p[:] = 255; useprev = level >= 1 and f > 0
        # フレームが前と同じなら1ビットで終わり
        if f > 0:
            same = 1 if enc and np.array_equal(v[f], v[f-1]) else 0
            for i in range(NM): h[i] = M-i
            if code_bit(same, enc, rc, buf, T, cnt, wt, h, 1023, st):
                v[f] = v[f-1]; continue
        if useprev and level in (3, 4, 6): nearest_line(prev, oy, ox)
        sh[:] = 0
        for y in range(H):
            for x in range(W):
                if x % B == 0 and y % B == 0 and useprev and level >= 2:
                    by, bx = y//B, x//B
                    lm = mv[by, bx-1] if bx else (mv[by-1, bx] if by else np.zeros(2, np.int64))
                    dy, dx = best_motion(v[f], prev, y, x, H, W, lm) if enc else (0, 0)
                    for i in range(NM): h[i] = M-16-i
                    if code_bit(int(dy == lm[0] and dx == lm[1]), enc, rc, buf, T, cnt, wt, h, 1022, st):
                        dy, dx = lm[0], lm[1]
                    else:
                        val = (dy+R)*nb+dx+R; node = 1
                        for b in range(7, -1, -1):
                            for i in range(NM): h[i] = M-1024-node*8-i
                            node = node*2 + code_bit((val >> b) & 1, enc, rc, buf, T, cnt, wt, h, 1021, st)
                        val = node-256; dy, dx = val//nb-R, val % nb-R
                    mv[by, bx, 0] = dy; mv[by, bx, 1] = dx
                Y, X = y+2, x+3
                w, n, nw, ne = p[Y, X-1], p[Y-1, X], p[Y-1, X-1], p[Y-1, X+1]
                near = q(w)+4*q(n)+16*q(nw)+64*q(ne)
                far = near+256*(q(p[Y, X-2])+4*q(p[Y-2, X])+16*q(p[Y-1, X+2]))
                if useprev:
                    dy = mv[y//B, x//B, 0] if level >= 2 else 0; dx = mv[y//B, x//B, 1] if level >= 2 else 0
                    def_y = min(H-1, max(0, y+dy)); def_x = min(W-1, max(0, x+dx))
                    yu, yd = max(0, def_y-1), min(H-1, def_y+1); xl, xr = max(0, def_x-1), min(W-1, def_x+1)
                    c = np.int64(prev[def_y, def_x])
                    pc = 1+q(c)+4*q(prev[def_y, xr])+16*q(prev[yd, def_x])+64*q(prev[def_y, xl])+256*q(prev[yu, def_x])
                    hit = (int(prev[def_y, xl]) == w) + 2*(int(prev[yu, def_x]) == n)
                else: c, pc, hit = 0, 0, 0
                e5, e6, e7, e8 = 0, 0, 0, 0; g5, g6, g7, g8 = 0, 0, 0, 0
                if useprev and level in (3, 4, 6):
                    a, b2 = oy[def_y, def_x], ox[def_y, def_x]
                    e5 = 170 if a == 99 else (a+DR)*(2*DR+1)+b2+DR+1; e6 = coarse(a, b2)
                    if level != 3:         # ずれは左、なければ上の画素から引き継ぐ
                        sy, sx = sh[y & 1, x, 0], sh[y & 1, x, 1]
                        if w >= INK and (n < INK or ne < INK or (sy == 0 and sx == 0)):
                            k = x+2 if ne < INK and n >= INK and x+2 < W+2 else x+1
                            sy, sx = sh[1-(y & 1), k, 0], sh[1-(y & 1), k, 1]
                        ay = min(H-1, max(0, def_y+sy)); ax = min(W-1, max(0, def_x+sx))
                        e8 = np.int64(prev[ay, ax])
                        e7 = 1+q(e8)+4*q(prev[ay, min(W-1, ax+1)])+16*q(prev[min(H-1, ay+1), ax])+64*q(prev[ay, max(0, ax-1)])+256*q(prev[max(0, ay-1), ax])
                    g5, g6, g7, g8 = e5, e6, e7, e8
                if useprev and level >= 5:
                    yy2, xr2 = min(H-1, def_y+2), min(W-1, def_x+2)
                    e5 = q(prev[yd, xl])+4*q(prev[yd, xr])+16*q(prev[yu, xl])+64*q(prev[yu, xr])
                    e6 = q(prev[yy2, def_x])+4*q(prev[def_y, xr2])+16*q(prev[max(0, def_y-2), def_x])+64*q(prev[def_y, max(0, def_x-2)])
                    e7 = e5*256+e6; e8 = np.int64(prev[yd, def_x])
                val = np.int64(v[f, y, x]) if enc else np.int64(0)
                # 順に聞く: 前フレームと同じ? 白? 黒? それ以外は8ビットで値を書く
                state = 0; got = -1
                pred = c if useprev else w
                for step in range(3):
                    target = pred if step == 0 else (255 if step == 1 else 0)
                    if step and pred == target: continue
                    s = step+1
                    h[0] = (near*4+s) * 0x9E3779B1 >> 7 & M
                    h[1] = (far*4+s+7) * 0x9E3779B1 >> 9 & M
                    h[2] = ((pc*4+hit)*4+s+13) * 0x85EBCA6B >> 8 & M
                    h[3] = (((pc*256+near)*4+hit)*4+s+29) * 0x9E3779B1 >> 11 & M
                    h[4] = ((((c*256+w)*256+n)*4+s)+41) * 0xC2B2AE35 >> 10 & M
                    if NM > 5:
                        h[5] = ((e5*16+q(w)*4+q(n))*4+s+53) * 0x9E3779B1 >> 8 & M
                        h[6] = ((e6*1024+near*4+q(c))*4+s+67) * 0x85EBCA6B >> 10 & M
                    if NM > 7: h[7] = ((e7*256+near)*4+s+79) * 0xC2B2AE35 >> 11 & M
                    if NM > 8:
                        h[8] = ((g5*16+q(w)*4+q(n))*4+s+83) * 0x9E3779B1 >> 8 & M
                        h[9] = ((g6*1024+near*4+q(c))*4+s+97) * 0x85EBCA6B >> 10 & M
                        h[10] = ((g7*256+near)*4+s+101) * 0xC2B2AE35 >> 11 & M
                    if code_bit(int(val == target), enc, rc, buf, T, cnt, wt, h, step*16+hit*4+q(w), st):
                        got = target; break
                if got < 0:
                    node = 1; g = min(255, max(0, w+n-nw))
                    for b in range(7, -1, -1):
                        h[0] = (node*4096+(w >> 3)*32+(n >> 3)+3) * 0x9E3779B1 >> 7 & M
                        h[1] = (node*256+near+5) * 0x9E3779B1 >> 9 & M
                        h[2] = (node*4096+pc+11) * 0x85EBCA6B >> 8 & M
                        h[3] = (node*256+g+17) * 0x9E3779B1 >> 11 & M
                        h[4] = (node*256+c+23) * 0xC2B2AE35 >> 10 & M
                        if NM > 5:
                            h[5] = (node*4096+e5+31) * 0x9E3779B1 >> 8 & M
                            h[6] = ((node*256+e6)*32+(w >> 3)+37) * 0x85EBCA6B >> 10 & M
                        if NM > 7: h[7] = ((node*256+e8)*32+(w >> 3)+43) * 0xC2B2AE35 >> 11 & M
                        if NM > 8:
                            h[8] = (node*4096+g5+61) * 0x9E3779B1 >> 8 & M
                            h[9] = ((node*256+g6)*32+(w >> 3)+71) * 0x85EBCA6B >> 10 & M
                            h[10] = ((node*256+g8)*32+(w >> 3)+73) * 0xC2B2AE35 >> 11 & M
                        node = node*2 + code_bit((val >> b) & 1, enc, rc, buf, T, cnt, wt, h, 256+node, st)
                    got = node-256
                p[Y, X] = got
                if level in (4, 6) and useprev:
                    if got < INK and oy[def_y, def_x] != 99:
                        sy, sx = oy[def_y, def_x], ox[def_y, def_x]
                    sh[y & 1, x+1, 0] = sy; sh[y & 1, x+1, 1] = sx
                if not enc: v[f, y, x] = got
    if enc:
        for i in range(4): buf[rc[3]] = (rc[1] >> (24-8*i)) & 255; rc[3] += 1
    return rc[3]

def encode(v, level=5):
    v = np.ascontiguousarray(v, np.uint8).copy(); buf = np.zeros(v.size*3//2+4096, np.uint8)
    n = run(v, buf, True, level)
    return b"LAC1" + struct.pack("<B3H", level, *v.shape) + struct.pack("<I", zlib.crc32(v.tobytes())) + buf[:n].tobytes()
def decode(b):
    if b[:4] != b"LAC1": raise ValueError("LAC1形式ではありません")
    level, *shape = struct.unpack("<B3H", b[4:11]); v = np.zeros(shape, np.uint8)
    run(v, np.frombuffer(b[15:], np.uint8).copy(), False, level)
    if zlib.crc32(v.tobytes()) != struct.unpack("<I", b[11:15])[0]: raise ValueError("データが壊れています")
    return v

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("encode", "decode"): sys.exit(__doc__)
    _, mode, src, dst = sys.argv
    if mode == "encode": open(dst, "wb").write(encode(np.load(src)))
    else: np.save(dst, decode(open(src, "rb").read()))
