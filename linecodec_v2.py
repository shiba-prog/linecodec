"""線画アニメ用の可逆コーデック 第2版。linecodec.py(第1版)の level 5 を土台にした改良版。

第1版との主な違い:
  - 確率の混ぜ方: 重みの組を2つ持って平均し、最後に小さな表で補正する(APM)。確率は12bitから16bitへ
  - 手がかりを8個から14個へ(画素の濃さを細かく見る / 広い範囲 / 2フレーム前 など)
  - 確率表を、ゆっくり学習する表と速く学習する表の2本立てにした
  - 動きの情報は、はっきり得をするブロックだけ新しく送る
  - 途中の濃さは、実際に使われている濃さの一覧から選んで書く
計算用の表に約590MBのメモリを使う。ファイル形式は LAC2 で、第1版の .lac とは互換性がない。
使い方: python linecodec_v2.py encode in.npy out.lac / decode in.lac out.npy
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
MIX, CTX = 1, 1             # 確率の混ぜ方の改良 / 追加の手がかり(0で無効。効果の切り分け用)
B, R, TB = 16, 7, 22           # ブロック幅, 動きの探索範囲(±), 表の大きさ(2^TB)
INK, DR = 192, 6               # 線とみなす濃さ(未満), 線を探す範囲(±画素)
def _tables():
    x = np.arange(-2047, 2048)
    sq = np.clip(np.round(4096/(1+np.exp(-x/256))), 1, 4095).astype(np.int64)
    p = np.clip(np.arange(4096), 1, 4095)
    st = np.clip(np.round(256*np.log(p/(4096-p))), -2047, 2047).astype(np.int64)
    return st, sq
STR, SQ = _tables()
SQ16=np.clip(np.round(65536/(1+np.exp(-np.arange(-2815,2816)/256))),1,65535).astype(np.int64)

@njit(cache=True)
def q(v):                      # 画素を 白 / 薄い / 濃い / 黒 の4種類にまとめる
    return 0 if v >= 250 else (1 if v >= 128 else (2 if v > 5 else 3))

@njit(cache=True)
def code_bit(bit, enc, rc, buf, T, cnt, wt, h, wsel, st, wt2, w2, apm, apmcnt, ac):
    NM = len(h); dot = 0; dot2 = 0
    for i in range(NM):
        k = h[i]; st[i] = STR[((T[i, k, 0]*3 + T[i, k, 1]) >> 2) >> 4]; dot += wt[wsel, i]*st[i]; dot2 += wt2[w2, i]*st[i]
    if MIX:
        s1 = min(2815, max(-2815, dot >> 16)); s2 = min(2815, max(-2815, dot2 >> 16))
        p1 = SQ16[s1+2815]; p2 = SQ16[s2+2815]
        sm = (s1+s2) >> 1; pm = SQ16[sm+2815]
        k = (sm+2816)*32; lo = k // 5632; fr = k % 5632
        pa = ((apm[ac, lo]*(5632-fr)+apm[ac, lo+1]*fr)//5632) >> 8
        aw = min(4, apmcnt[ac, lo] >> 4)
        p = min(65535, max(1, (pm*(16-aw)+pa*aw) >> 4))
        mid = rc[0] + ((rc[1]-rc[0]) >> 16)*p
    else:
        s1 = min(2047, max(-2047, dot >> 16)); p = SQ[s1+2047]; mid = rc[0] + ((rc[1]-rc[0]) >> 12)*p; p *= 16
    if not enc: bit = 1 if rc[2] <= mid else 0
    if bit: rc[1] = mid
    else: rc[0] = mid+1
    while ((rc[0] ^ rc[1]) & 0xFF000000) == 0:
        if enc: buf[rc[3]] = rc[1] >> 24
        else: rc[2] = ((rc[2] << 8) & 0xFFFFFFFF) | (buf[rc[3]] if rc[3] < len(buf) else 0)
        rc[3] += 1
        rc[0] = (rc[0] << 8) & 0xFFFFFFFF; rc[1] = ((rc[1] << 8) & 0xFFFFFFFF) | 255
    if MIX:
        e1 = ((bit << 16)-p1) >> 1; e2 = ((bit << 16)-p2) >> 1; tg = (65535 << 8) if bit else 0
        apm[ac, lo] += (tg-apm[ac, lo])*(5632-fr)//5632 >> 6; apm[ac, lo+1] += (tg-apm[ac, lo+1])*fr//5632 >> 6
        if apmcnt[ac, lo] < 64: apmcnt[ac, lo] += 1
    else: e1 = ((bit << 12)-(p >> 4))*8; e2 = 0
    tg_t = 65535 if bit else 0
    for i in range(NM):
        wt[wsel, i] += (st[i]*e1+4096) >> 13; wt2[w2, i] += (st[i]*e2+4096) >> 13
        k = h[i]; c = cnt[i, k]
        t0 = T[i, k, 0]; T[i, k, 0] = t0 + (tg_t-t0)//(c+2)
        cf = c if c < 16 else 16
        t1 = T[i, k, 1]; T[i, k, 1] = t1 + (tg_t-t1)//(cf+2)
        if c < 1000: cnt[i, k] = c+1
    return bit

@njit(cache=True)
def best_motion(cur, prev, y0, x0, H, W, lm):
    best, by, bx = 1 << 60, 0, 0
    for k in range(-1, (2*R+1)**2):
        dy, dx = (lm[0], lm[1]) if k < 0 else (k//(2*R+1)-R, k % (2*R+1)-R)
        c = 0 if k < 0 else 512 + 4*(abs(dy)+abs(dx))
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
def run(v, buf, enc, level, pal, inv):
    N, H, W = v.shape; M = (1 << TB)-1
    NM = 8
    if CTX: NM = 14
    oy = np.full((H, W), 99, np.int64); ox = np.full((H, W), 99, np.int64); sh = np.zeros((2, W+2, 2), np.int64)
    T = np.full((NM, M+1, 2), 32768, np.int32); cnt = np.zeros((NM, M+1), np.int16)
    wt2 = np.full((8192, NM), 100000//NM, np.int64); apm = np.zeros((1024, 34), np.int64); apmcnt = np.zeros((1024, 34), np.int64); w2 = 0; ac = 0
    for i in range(1024):
        for k in range(34): apm[i, k] = SQ16[min(2815, max(-2815, k*176-2816))+2815] << 8
    v2 = v[0]
    wt = np.full((1024, NM), 100000//NM, np.int64); st = np.zeros(NM, np.int64); h = np.zeros(NM, np.int64)
    rc = np.array([0, 0xFFFFFFFF, 0, 0], np.int64)
    if not enc:
        for _ in range(4):
            rc[2] = (rc[2] << 8) | (buf[rc[3]] if rc[3] < len(buf) else 0); rc[3] += 1
    p = np.full((H+4, W+6), 255, np.int64)                   # 復号済みの現フレーム(余白つき)
    mv = np.zeros((H//B+1, W//B+1, 2), np.int64); nb = 2*R+1
    for f in range(N):
        prev = v[f-1] if f else v[0]
        v2 = v[f-2] if f > 1 else prev
        p[:] = 255; useprev = level >= 1 and f > 0
        # フレームが前と同じなら1ビットで終わり
        if f > 0:
            same = 1 if enc and np.array_equal(v[f], v[f-1]) else 0
            for i in range(NM): h[i] = M-i
            if code_bit(same, enc, rc, buf, T, cnt, wt, h, 1023, st, wt2, w2, apm, apmcnt, ac):
                v[f] = v[f-1]; continue
        if useprev and level in (3, 4, 6): nearest_line(prev, oy, ox)
        sh[:] = 0
        for y in range(H):
            for x in range(W):
                w2 = 8191; ac = 1023
                if x % B == 0 and y % B == 0 and useprev and level >= 2:
                    by, bx = y//B, x//B
                    lm = mv[by, bx-1] if bx else (mv[by-1, bx] if by else np.zeros(2, np.int64))
                    dy, dx = best_motion(v[f], prev, y, x, H, W, lm) if enc else (0, 0)
                    for i in range(NM): h[i] = M-16-i
                    if code_bit(int(dy == lm[0] and dx == lm[1]), enc, rc, buf, T, cnt, wt, h, 1022, st, wt2, w2, apm, apmcnt, ac):
                        dy, dx = lm[0], lm[1]
                    else:
                        val = (dy+R)*nb+dx+R; node = 1
                        for b in range(7, -1, -1):
                            for i in range(NM): h[i] = M-1024-node*8-i
                            node = node*2 + code_bit((val >> b) & 1, enc, rc, buf, T, cnt, wt, h, 1021, st, wt2, w2, apm, apmcnt, ac)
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
                if CTX:
                    ww, nn, nnw, nne, nww, nee, www = p[Y, X-2], p[Y-2, X], p[Y-2, X-1], p[Y-2, X+1], p[Y-1, X-2], p[Y-1, X+2], p[Y, X-3]
                    ex = (w >> 4)+(n >> 4)*16+(nw >> 4)*256+(ne >> 4)*4096
                    far2 = q(ww)+4*q(nn)+16*q(nnw)+64*q(nne)+256*q(nww)+1024*q(nee)+4096*q(www)
                    p9 = pc+1024*e5; two = np.int64(v2[def_y, def_x]) if useprev else np.int64(0)
                    pex = 0
                    if useprev: pex = (c >> 4)+(np.int64(prev[def_y, xr]) >> 4)*16+(np.int64(prev[yd, def_x]) >> 4)*256
                    two4 = q(two)
                    if useprev: two4 += 4*q(v2[def_y, xr])+16*q(v2[yd, def_x])+64*q(v2[def_y, xl])+256*q(v2[yu, def_x])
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
                    if CTX:
                        h[8] = (ex*4+s+103) * 0x9E3779B1 >> 9 & M
                        h[9] = ((ex*16+(c >> 4))*4+s+107) * 0x85EBCA6B >> 10 & M
                        h[10] = ((far2*256+near)*4+s+109) * 0xC2B2AE35 >> 11 & M
                        h[11] = ((p9*16+q(w)*4+q(n))*4+s+113) * 0x9E3779B1 >> 10 & M
                        h[12] = ((pex*256+(w >> 4)*16+(n >> 4))*4+s+127) * 0x85EBCA6B >> 9 & M
                        h[13] = ((two4*4096+pc)*4+s+131) * 0xC2B2AE35 >> 9 & M
                    w2 = near*4+step+1024*(q(c)+1 if useprev else 0); ac = step*256+(q(w)+4*q(n)+16*(q(c) if useprev else 0)+64*hit)
                    if code_bit(int(val == target), enc, rc, buf, T, cnt, wt, h, step*16+hit*4+q(w), st, wt2, w2, apm, apmcnt, ac):
                        got = target; break
                if got < 0:
                    K = len(pal); node = 1
                    mn = w if w < n else n; mx = n if w < n else w
                    g = mn if nw >= mx else (mx if nw <= mn else w+n-nw)
                    l = 0; r = K - 1 if K > 0 else 255
                    idx = inv[val] if (enc and K > 0) else val
                    pidx = inv[pred] if K > 0 else pred
                    while l < r:
                        m = (l + r) >> 1
                        if K > 0:
                            if l == m and l == pidx:
                                l = m + 1; node = node*2 + 1; continue
                            if m + 1 == r and r == pidx:
                                r = m; node = node*2; continue
                        elif r - l == 1:
                            if l == 0 or l == pidx:
                                l = r; node = node*2 + 1; continue
                            if r == 255 or r == pidx:
                                r = l; node = node*2; continue
                        mv_val = pal[m] if K > 0 else m
                        dg = min(63, max(-64, g - mv_val)) + 64
                        dc = min(63, max(-64, c - mv_val)) + 64
                        h[0] = (node*4096+(w >> 3)*32+(n >> 3)+3) * 0x9E3779B1 >> 7 & M
                        h[1] = (node*256+near+5) * 0x9E3779B1 >> 9 & M
                        h[2] = (((dg >> 1)*64 + (dc >> 1))*16 + (r - l > 15) + 11) * 0x85EBCA6B >> 8 & M
                        h[3] = (node*256+g+17) * 0x9E3779B1 >> 11 & M
                        h[4] = (node*256+c+23) * 0xC2B2AE35 >> 10 & M
                        if NM > 5:
                            h[5] = (node*16384 + (g >> 2)*256 + (c >> 2)*4 + hit + 31) * 0x9E3779B1 >> 8 & M
                            h[6] = ((node*256+e6)*32+(w >> 3)+37) * 0x85EBCA6B >> 10 & M
                        if NM > 7: h[7] = (dg*256 + near + 43) * 0xC2B2AE35 >> 11 & M
                        if NM > 8:
                            h[8] = (node*4096+g5+61) * 0x9E3779B1 >> 8 & M
                            h[9] = ((node*256+g6)*32+(w >> 3)+71) * 0x85EBCA6B >> 10 & M
                            h[10] = ((node*256+g8)*32+(w >> 3)+73) * 0xC2B2AE35 >> 11 & M
                        if CTX:
                            h[8] = (node*65536+ex+137) * 0x9E3779B1 >> 9 & M
                            h[9] = (dc*256 + (w >> 4)*16 + (n >> 4) + 139) * 0x85EBCA6B >> 10 & M
                            h[10] = (node*16384+far2+149) * 0xC2B2AE35 >> 9 & M
                            h[11] = ((node*4096+pex)*16+(w >> 4)+151) * 0x9E3779B1 >> 10 & M
                            h[12] = (node*65536+pex*16+(n >> 4)+157) * 0x85EBCA6B >> 9 & M
                            h[13] = ((node*256+two)*256+c+163) * 0xC2B2AE35 >> 10 & M
                        w2 = 5120+node*4+hit; ac = 768+min(node, 250)
                        bt = code_bit(int(idx > m), enc, rc, buf, T, cnt, wt, h, 256+node, st, wt2, w2, apm, apmcnt, ac)
                        if bt: l = m + 1
                        else: r = m
                        node = node*2 + bt
                    got = pal[l] if K > 0 else l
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
    if level != 5: raise ValueError("第2版は level 5 だけに対応")
    v = np.ascontiguousarray(v, np.uint8).copy(); buf = np.zeros(v.size*3//2+4096, np.uint8)
    u = np.unique(v); u = u[(u > 0) & (u < 255)]
    if 0 < len(u) <= 128:
        pal = u.astype(np.int64); hdr_pal = bytes([len(u)]) + u.astype(np.uint8).tobytes()
    else:
        pal = np.zeros(0, np.int64); hdr_pal = bytes([0])
    inv = np.full(256, -1, np.int64)
    for i, val in enumerate(pal): inv[val] = i
    n = run(v, buf, True, level, pal, inv)
    return b"LAC2" + struct.pack("<B3H", level, *v.shape) + struct.pack("<I", zlib.crc32(v.tobytes())) + hdr_pal + buf[:n].tobytes()
def decode(b):
    if b[:4] != b"LAC2": raise ValueError("LAC2形式ではありません")
    level, *shape = struct.unpack("<B3H", b[4:11]); v = np.zeros(shape, np.uint8)
    K = b[15]
    pal = np.frombuffer(b[16:16+K], np.uint8).astype(np.int64) if K else np.zeros(0, np.int64)
    inv = np.full(256, -1, np.int64)
    for i, val in enumerate(pal): inv[val] = i
    run(v, np.frombuffer(b[16+K:], np.uint8).copy(), False, level, pal, inv)
    if zlib.crc32(v.tobytes()) != struct.unpack("<I", b[11:15])[0]: raise ValueError("データが壊れています")
    return v

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("encode", "decode"): sys.exit(__doc__)
    _, mode, src, dst = sys.argv
    if mode == "encode": open(dst, "wb").write(encode(np.load(src)))
    else: np.save(dst, decode(open(src, "rb").read()))
