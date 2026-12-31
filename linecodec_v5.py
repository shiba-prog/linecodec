"""色つきアニメ用の可逆コーデック 第5版。第4版に、もっと前のコマの参照と、画素の並びの記憶を加えたもの。

画素ごとの流れ:
  1. 「前フレーム(動き補償)/左/上/右上 と同じ色か」を順に聞く。条件が合えば、隣のブロックの動きで見た色なども聞く
  2. どれでもなければ、緑・赤・青の順に「予測値 pr との差」を8ビットの木で書く
どちらの確率も、37個の手がかりごとの予測を、当たり具合に応じた重みで混ぜて決める(code_bit)。
動きは16x16画素ごとに1/4画素単位まで探し、もっと前のコマ(動きなし)のほうがよければそちらを見る(pick_ref)。
同じ並びの画素が前に出ていたら、その次の色を思い出して手がかりに使う(M1, M2)。塗りの色を fl に覚えておき、線のふちの混ざった色を mix() で計算して手がかりに使う。
メモリを約1.2GB使う。ほかの版の圧縮ファイルとは互換性がない。
使い方: python linecodec_v5.py encode in.npy out.lcc / decode in.lcc out.npy
入力は (フレーム数, 高さ, 幅, 3) の8bit RGB配列(.npy)
"""
import struct, sys, zlib
import numpy as np
from numba import njit

B, R = 16, 7                   # 動きを調べるブロックの幅, 探索範囲(±画素)
NM, TBC = 37, 22
def _tables():
    x = np.arange(-2047, 2048)
    sq = np.clip(np.round(4096/(1+np.exp(-x/256))), 1, 4095).astype(np.int64)
    p = np.clip(np.arange(4096), 1, 4095)
    st = np.clip(np.round(256*np.log(p/(4096-p))), -2047, 2047).astype(np.int64)
    return st, sq
STR, SQ = _tables()
SQ16=np.clip(np.round(65536/(1+np.exp(-np.arange(-2815,2816)/256))),1,65535).astype(np.int64)

@njit(cache=True)
def code_bit(bit, enc, rc, buf, T, cnt, wt, h, w0, w1, w2, w3, w4, st, mwt, msel, apm, apmcnt, ac, apm2, apmcnt2, ac2, apm3, apmcnt3, ac3):
    NM = len(h); M = T.shape[1] - 1; d0 = 0; d1 = 0; d2 = 0; d3 = 0; d4 = 0
    for i in range(NM):
        hv = h[i]; k = hv & M; u = hv >> TBC
        tag = (u ^ (u >> 6) ^ (u >> 12)) & 63
        cv = np.int64(cnt[i, k]); c = cv & 1023
        if c > 0 and (cv >> 10) != tag: s = 0
        else: s = STR[((np.int64(T[i, k, 0])*3 + np.int64(T[i, k, 1])) >> 2) >> 4]
        st[i] = s
        d0 += wt[w0, i]*s; d1 += wt[w1, i]*s; d2 += wt[w2, i]*s; d3 += wt[w3, i]*s; d4 += wt[w4, i]*s
    s0 = min(2815, max(-2815, d0 >> 16)); s1 = min(2815, max(-2815, d1 >> 16))
    s2 = min(2815, max(-2815, d2 >> 16)); s3 = min(2815, max(-2815, d3 >> 16))
    s4 = min(2815, max(-2815, d4 >> 16))
    p0 = SQ16[s0+2815]; p1 = SQ16[s1+2815]; p2 = SQ16[s2+2815]; p3 = SQ16[s3+2815]; p4 = SQ16[s4+2815]
    dm = mwt[msel, 0]*s0 + mwt[msel, 1]*s1 + mwt[msel, 2]*s2 + mwt[msel, 3]*s3 + mwt[msel, 4]*s4
    sm = min(2815, max(-2815, (dm + 32768) >> 16)); pm = SQ16[sm+2815]
    k = (sm+2816)*32; lo = k // 5632; fr = k % 5632
    pa = ((apm[ac, lo]*(5632-fr)+apm[ac, lo+1]*fr)//5632) >> 8
    pa2 = ((apm2[ac2, lo]*(5632-fr)+apm2[ac2, lo+1]*fr)//5632) >> 8
    pa3 = ((apm3[ac3, lo]*(5632-fr)+apm3[ac3, lo+1]*fr)//5632) >> 8
    aw = min(5, apmcnt[ac, lo] >> 3); aw2 = min(5, apmcnt2[ac2, lo] >> 3); aw3 = min(4, apmcnt3[ac3, lo] >> 3)
    p = min(65535, max(1, (pm*(16-aw-aw2-aw3)+pa*aw+pa2*aw2+pa3*aw3) >> 4))
    mid = rc[0] + ((rc[1]-rc[0]) >> 16)*p
    if not enc: bit = 1 if rc[2] <= mid else 0
    if bit: rc[1] = mid
    else: rc[0] = mid+1
    while ((rc[0] ^ rc[1]) & 0xFF000000) == 0:
        if enc: buf[rc[3]] = rc[1] >> 24
        else: rc[2] = ((rc[2] << 8) & 0xFFFFFFFF) | (buf[rc[3]] if rc[3] < len(buf) else 0)
        rc[3] += 1
        rc[0] = (rc[0] << 8) & 0xFFFFFFFF; rc[1] = ((rc[1] << 8) & 0xFFFFFFFF) | 255
    b16 = bit << 16
    e0 = (b16-p0) >> 1; e1 = (b16-p1) >> 1; e2 = (b16-p2) >> 1; e3 = (b16-p3) >> 1; e4 = (b16-p4) >> 1
    em = (b16-pm) >> 1
    mwt[msel, 0] = min(262144, max(-65536, mwt[msel, 0] + ((s0*em + 8192) >> 14)))
    mwt[msel, 1] = min(262144, max(-65536, mwt[msel, 1] + ((s1*em + 8192) >> 14)))
    mwt[msel, 2] = min(262144, max(-65536, mwt[msel, 2] + ((s2*em + 8192) >> 14)))
    mwt[msel, 3] = min(262144, max(-65536, mwt[msel, 3] + ((s3*em + 8192) >> 14)))
    mwt[msel, 4] = min(262144, max(-65536, mwt[msel, 4] + ((s4*em + 8192) >> 14)))
    tg = (65535 << 8) if bit else 0
    apm[ac, lo] += (tg-apm[ac, lo])*(5632-fr)//5632 >> 6; apm[ac, lo+1] += (tg-apm[ac, lo+1])*fr//5632 >> 6
    if apmcnt[ac, lo] < 64: apmcnt[ac, lo] += 1
    apm2[ac2, lo] += (tg-apm2[ac2, lo])*(5632-fr)//5632 >> 6; apm2[ac2, lo+1] += (tg-apm2[ac2, lo+1])*fr//5632 >> 6
    if apmcnt2[ac2, lo] < 64: apmcnt2[ac2, lo] += 1
    apm3[ac3, lo] += (tg-apm3[ac3, lo])*(5632-fr)//5632 >> 6; apm3[ac3, lo+1] += (tg-apm3[ac3, lo+1])*fr//5632 >> 6
    if apmcnt3[ac3, lo] < 64: apmcnt3[ac3, lo] += 1
    tg_t = 65535 if bit else 0
    for i in range(NM):
        s = st[i]
        wt[w0, i] += (s*e0+4096) >> 13; wt[w1, i] += (s*e1+4096) >> 13
        wt[w2, i] += (s*e2+4096) >> 13; wt[w3, i] += (s*e3+4096) >> 13
        wt[w4, i] += (s*e4+4096) >> 13
        hv = h[i]; k = hv & M; u = hv >> TBC
        tag = (u ^ (u >> 6) ^ (u >> 12)) & 63
        cv = np.int64(cnt[i, k]); c = cv & 1023
        if c > 0 and (cv >> 10) != tag:
            c = 0; t0 = np.int64(32768); t1 = np.int64(32768)
        else:
            t0 = np.int64(T[i, k, 0]); t1 = np.int64(T[i, k, 1])
        T[i, k, 0] = t0 + (tg_t-t0)*2//(2*c+3)
        cf = c if c < 16 else 16
        T[i, k, 1] = t1 + (tg_t-t1)//(cf+2)
        nc = c + 1 if c < 1000 else 1000
        cnt[i, k] = (tag << 10) | nc
    return bit

BL = np.array([0] + [int(x).bit_length() for x in range(1, 256)], np.int64)

@njit(cache=True)
def interp4(prev, y4, x4, H, W, c):
    iy = y4 >> 2; ix = x4 >> 2; ry = y4 & 3; rx = x4 & 3
    y0 = min(H-1, max(0, iy)); x0 = min(W-1, max(0, ix))
    if ry == 0 and rx == 0: return np.int64(prev[y0, x0, c])
    y1 = min(H-1, max(0, iy + (1 if ry else 0))); x1 = min(W-1, max(0, ix + (1 if rx else 0)))
    wy0 = 4 - ry; wx0 = 4 - rx
    return (wy0*wx0*np.int64(prev[y0, x0, c]) + wy0*rx*np.int64(prev[y0, x1, c]) + ry*wx0*np.int64(prev[y1, x0, c]) + ry*rx*np.int64(prev[y1, x1, c]) + 8) >> 4

@njit(cache=True)
def best_qpel_rdo(cur, prev, y0, x0, H, W, dy, dx, lf):
    cost_md = 0; cost_int = 0; sad_int = 0; n_miss = 0
    for y in range(y0, min(y0+B, H)):
        yy = min(H-1, max(0, y + dy))
        for x in range(x0, min(x0+B, W)):
            xx = min(W-1, max(0, x + dx))
            r = np.int64(cur[y, x, 0]); g = np.int64(cur[y, x, 1]); b = np.int64(cur[y, x, 2])
            pr0 = np.int64(prev[yy, xx, 0]); pg0 = np.int64(prev[yy, xx, 1]); pb0 = np.int64(prev[yy, xx, 2])
            sad_int += abs(r - pr0) + abs(g - pg0) + abs(b - pb0)
            if r == pr0 and g == pg0 and b == pb0: continue
            wr = np.int64(cur[y, x-1, 0]) if x > 0 else 255; wg = np.int64(cur[y, x-1, 1]) if x > 0 else 255; wb = np.int64(cur[y, x-1, 2]) if x > 0 else 255
            if r == wr and g == wg and b == wb: continue
            nr = np.int64(cur[y-1, x, 0]) if y > 0 else 255; ng = np.int64(cur[y-1, x, 1]) if y > 0 else 255; nb_ = np.int64(cur[y-1, x, 2]) if y > 0 else 255
            if r == nr and g == ng and b == nb_: continue
            n_miss += 1
            eg0 = g - pg0
            cost_int += BL[abs(eg0)] + BL[abs(r - min(255, max(0, pr0 + eg0)))] + BL[abs(b - min(255, max(0, pb0 + eg0)))]
            nwr = np.int64(cur[y-1, x-1, 0]) if (y > 0 and x > 0) else 255; nwg = np.int64(cur[y-1, x-1, 1]) if (y > 0 and x > 0) else 255; nwb = np.int64(cur[y-1, x-1, 2]) if (y > 0 and x > 0) else 255
            mg = med(wg, ng, nwg); egm = g - mg
            cost_md += BL[abs(egm)] + BL[abs(r - min(255, max(0, med(wr, nr, nwr) + egm)))] + BL[abs(b - min(255, max(0, med(wb, nb_, nwb) + egm)))]
    if n_miss < 112: return 0, 0
    best = cost_md if cost_md < cost_int else cost_int
    bfy = 0; bfx = 0; best_sad = sad_int
    for k in range(25):
        fy = k // 5 - 2; fx = k % 5 - 2
        if fy == 0 and fx == 0: continue
        c = 24 if (fy == lf[0] and fx == lf[1]) else 48
        sd = 0
        for y in range(y0, min(y0+B, H)):
            y4 = 4*(y + dy) + fy; iy = y4 >> 2; ry = y4 & 3; wy0 = 4 - ry
            yy0 = min(H-1, max(0, iy)); yy1 = min(H-1, max(0, iy + (1 if ry else 0)))
            for x in range(x0, min(x0+B, W)):
                x4 = 4*(x + dx) + fx; ix = x4 >> 2; rx = x4 & 3; wx0 = 4 - rx
                xx0 = min(W-1, max(0, ix)); xx1 = min(W-1, max(0, ix + (1 if rx else 0)))
                w00 = wy0*wx0; w01 = wy0*rx; w10 = ry*wx0; w11 = ry*rx
                r = np.int64(cur[y, x, 0]); g = np.int64(cur[y, x, 1]); b = np.int64(cur[y, x, 2])
                pr_ = (w00*np.int64(prev[yy0, xx0, 0]) + w01*np.int64(prev[yy0, xx1, 0]) + w10*np.int64(prev[yy1, xx0, 0]) + w11*np.int64(prev[yy1, xx1, 0]) + 8) >> 4
                pg_ = (w00*np.int64(prev[yy0, xx0, 1]) + w01*np.int64(prev[yy0, xx1, 1]) + w10*np.int64(prev[yy1, xx0, 1]) + w11*np.int64(prev[yy1, xx1, 1]) + 8) >> 4
                pb_ = (w00*np.int64(prev[yy0, xx0, 2]) + w01*np.int64(prev[yy0, xx1, 2]) + w10*np.int64(prev[yy1, xx0, 2]) + w11*np.int64(prev[yy1, xx1, 2]) + 8) >> 4
                sd += abs(r - pr_) + abs(g - pg_) + abs(b - pb_)
                if r == pr_ and g == pg_ and b == pb_: continue
                wr = np.int64(cur[y, x-1, 0]) if x > 0 else 255; wg = np.int64(cur[y, x-1, 1]) if x > 0 else 255; wb = np.int64(cur[y, x-1, 2]) if x > 0 else 255
                if r == wr and g == wg and b == wb: continue
                nr = np.int64(cur[y-1, x, 0]) if y > 0 else 255; ng = np.int64(cur[y-1, x, 1]) if y > 0 else 255; nb_ = np.int64(cur[y-1, x, 2]) if y > 0 else 255
                if r == nr and g == ng and b == nb_: continue
                eg = g - pg_
                c += BL[abs(eg)] + BL[abs(r - min(255, max(0, pr_ + eg)))] + BL[abs(b - min(255, max(0, pb_ + eg)))]
            if c >= best: break
        if c < best: best = c; bfy = fy; bfx = fx; best_sad = sd
    if (bfy != 0 or bfx != 0) and best_sad * 8 > sad_int * 7:
        return 0, 0
    return bfy, bfx

@njit(cache=True)
def best_motion(cur, prev, y0, x0, H, W, lm):
    best, by, bx = 1 << 60, 0, 0
    for k in range(-1, (2*R+1)**2):
        dy, dx = (lm[0], lm[1]) if k < 0 else (k//(2*R+1)-R, k % (2*R+1)-R)
        c = 0 if k < 0 else 512 + 12*(abs(dy)+abs(dx))
        for y in range(y0, min(y0+B, H)):
            for x in range(x0, min(x0+B, W)):
                yy = min(H-1, max(0, y+dy)); xx = min(W-1, max(0, x+dx))
                c += abs(np.int64(cur[y, x, 0]) - np.int64(prev[yy, xx, 0])) + abs(np.int64(cur[y, x, 1]) - np.int64(prev[yy, xx, 1])) + abs(np.int64(cur[y, x, 2]) - np.int64(prev[yy, xx, 2]))
            if c >= best: break
        if c < best: best, by, bx = c, dy, dx
    return by, bx

@njit(cache=True)
def pick_ref(v,f,y0,x0,H,W,dy,dx,fy,fx,lr):
    """16x16のブロックで、直前のコマ(動きつき)と、もっと前のコマ(動きなし)のどれを見るか選ぶ。0=直前, n=さらにn枚前"""
    best=0; bi=0; sub=fy!=0 or fx!=0
    for k in range(-1,min(f,32)):          # 参照先は5ビットで書くので、32枚前まで
        i=lr if k<0 else k
        if i>f-1: continue
        r=f-1-i; ey=dy if i==0 else 0; ex_=dx if i==0 else 0
        c=0 if i==0 else (12 if i==lr else 100)
        for y in range(y0,min(y0+B,H)):
            yy=min(H-1,max(0,y+ey))
            for x in range(x0,min(x0+B,W)):
                c0=np.int64(v[f,y,x,0]); c1=np.int64(v[f,y,x,1]); c2=np.int64(v[f,y,x,2])
                if sub and i==0: p0=interp4(v[r],4*(y+dy)+fy,4*(x+dx)+fx,H,W,0); p1=interp4(v[r],4*(y+dy)+fy,4*(x+dx)+fx,H,W,1); p2=interp4(v[r],4*(y+dy)+fy,4*(x+dx)+fx,H,W,2)
                else: xx=min(W-1,max(0,x+ex_)); p0=np.int64(v[r,yy,xx,0]); p1=np.int64(v[r,yy,xx,1]); p2=np.int64(v[r,yy,xx,2])
                e0=abs(c0-p0); e1=abs(c1-p1); e2=abs(c2-p2)
                if e0+e1+e2==0: continue
                if (x>0 and v[f,y,x-1,0]==c0 and v[f,y,x-1,1]==c1 and v[f,y,x-1,2]==c2) or (y>0 and v[f,y-1,x,0]==c0 and v[f,y-1,x,1]==c1 and v[f,y-1,x,2]==c2): c+=1; continue
                c+=3+min(9,BL[min(255,e1)]*2+BL[min(255,abs(e0-e1))]+BL[min(255,abs(e2-e1))])
            if k>=0 and c>=best: break
        if k<0 or c<best: best=c; bi=i
    return bi

OF=np.array([(-1,0),(-1,-1),(-1,1),(0,-2),(-2,0),(-2,1),(-2,-1),(-1,-2),(-1,2)])   # 予測に使う9空間画素(先頭7個が小半径ふち用)
WW=np.array([256,205,164,131,105,84,67,54,43,34,27,22,18])                          # 距離ごとの重み 256*0.8^d
WWS=np.array([256,154,92,55,33,20,12])                                              # 小半径ふち用の重み 256*0.6^d
@njit(cache=True)
def solve_ols(A,b,q,qv,K,m,reg):
    mx=0
    for i in range(K):
        A[i,i]+=reg
        if A[i,i]>mx: mx=A[i,i]
    sh=0
    while (mx>>sh)>=(1<<30): sh+=1
    for i in range(K):
        b[i]=(b[i]>>sh)<<10
        for j in range(i+1): A[i,j]=(A[i,j]>>sh)<<10; A[j,i]=A[i,j]      # 10ビットの小数部
    for i in range(K):
        d=max(1,A[i,i]>>14)
        for j in range(i+1,K):
            if A[j,i]==0: continue
            f=A[j,i]//d                                                    # 14ビットの小数部
            for k in range(i,K): A[j,k]-=(f*(A[i,k]>>2))>>12
            b[j]-=(f*(b[i]>>2))>>12
    p=np.int64(0)
    for i in range(K-1,-1,-1):
        t=b[i]
        for k in range(i+1,K): t-=((A[i,k]>>4)*q[k])>>10
        z=t//max(1,A[i,i]>>14); z=min(1<<20,max(-(1<<20),z)); q[i]=z       # 係数(14ビットの小数部)
        p+=z*qv[i]
    return min(1020,max(0,4*m+((p+2048)>>12)))
@njit(cache=True)
def ols2(cur,mcp,has_f,Y,X,c,g,W,A,b,q,qv,As,bs,qs,qvs):
    """2種類の重み付き最小二乗で (Y,X) の成分 c を予測する(各4倍値、使えないときは -1)。
    (1) 半径6+前フレーム動き補償画素つき(動き・グラデーション向き)、(2) 半径3急減衰・空間のみ(ふち向き)。整数だけで計算する"""
    if Y<5 or X<5 or X>W-4: return -1, -1
    m=cur[Y,X-1,c]
    K1=9+(1 if g>=0 else 0)+(3 if has_f else 0); K2=7+(1 if g>=0 else 0)
    for i in range(K1):
        b[i]=0
        for j in range(i+1): A[i,j]=0
    for i in range(K2):
        bs[i]=0
        for j in range(i+1): As[i,j]=0
    for yy in range(max(3,Y-6),Y+1):
        dy_=Y-yy
        for xx in range(max(3,X-6),min(W-1,X+7)):
            if yy==Y and xx>=X: break
            mm=cur[yy,xx-1,c]; t=cur[yy,xx,c]-mm
            for i in range(9): q[i]=cur[yy+OF[i,0],xx+OF[i,1],c]-mm
            idx=9
            if g>=0: q[idx]=cur[yy,xx,1]-cur[yy,xx-1,1]; idx+=1
            if has_f:
                q[idx]=mcp[yy,xx,c]-mm; q[idx+1]=mcp[yy,xx-1,c]-mm; q[idx+2]=mcp[yy-1,xx,c]-mm
            dx_=abs(X-xx); d_=dy_+dx_
            w1=WW[d_]
            for i in range(K1):
                qi=q[i]
                if qi==0: continue
                wq=w1*qi; b[i]+=wq*t
                for j in range(i+1): A[i,j]+=wq*q[j]
            if dy_<=3 and dx_<=3:
                w2=WWS[d_]
                for i in range(7): qs[i]=q[i]
                if g>=0: qs[7]=q[9]
                for i in range(K2):
                    qi=qs[i]
                    if qi==0: continue
                    wq=w2*qi; bs[i]+=wq*t
                    for j in range(i+1): As[i,j]+=wq*qs[j]
    for i in range(9): qv[i]=cur[Y+OF[i,0],X+OF[i,1],c]-m
    idx=9
    if g>=0: qv[idx]=g-cur[Y,X-1,1]; idx+=1
    if has_f:
        qv[idx]=mcp[Y,X,c]-m; qv[idx+1]=mcp[Y,X-1,c]-m; qv[idx+2]=mcp[Y-1,X,c]-m
    for i in range(7): qvs[i]=qv[i]
    if g>=0: qvs[7]=qv[9]
    p1=solve_ols(A,b,q,qv,K1,m,128)
    p2=solve_ols(As,bs,qs,qvs,K2,m,64)
    return p1, p2
@njit(cache=True)
def mix(F,K,a,b):   # K + (F-K)*a/b
    if b==0: return F
    x=K+((F-K)*a*2+b)//(2*b) if b>0 else K+((F-K)*(-a)*2-b)//(-2*b)
    return min(255,max(0,x))
@njit(cache=True)
def med(w,n,nw):
    mn=min(w,n); mx=max(w,n)
    return mn if nw>=mx else (mx if nw<=mn else w+n-nw)
@njit(cache=True)
def q5(d):
    return 0 if d < -12 else (1 if d < -2 else (2 if d <= 2 else (3 if d <= 12 else 4)))
@njit(cache=True)
def qd(d):
    a=abs(d); k=0 if a==0 else (1 if a<=1 else (2 if a<=3 else (3 if a<=8 else (4 if a<=24 else (5 if a<=64 else 6)))))
    return k if d>=0 else k+6
@njit(cache=True)
def tri_fk(p0,p1,p2,f0,f1,f2,k0,k1,k2):
    dk=abs(p0-k0)+abs(p1-k1)+abs(p2-k2); df=abs(p0-f0)+abs(p1-f1)+abs(p2-f2)
    if 4*dk<df: return 0
    if 4*df<dk: return 2
    return 1
@njit(cache=True)
def run(v,K,buf,enc):
    N,H,W,_=v.shape; M=(1<<TBC)-1
    T=np.full((NM,M+1,2),32768,np.uint16); cnt=np.zeros((NM,M+1),np.uint16)
    wt=np.full((8192,NM),100000//NM,np.int64); mwt=np.full((256,5),13107,np.int64)
    apm=np.zeros((1024,34),np.int64); apc=np.zeros((1024,34),np.int64)
    apm2=np.zeros((2048,34),np.int64); apc2=np.zeros((2048,34),np.int64)
    apm3=np.zeros((2048,34),np.int64); apc3=np.zeros((2048,34),np.int64)
    st=np.zeros(NM,np.int64); h=np.zeros(NM,np.int64)
    for i in range(1024):
        for k in range(34): apm[i,k]=SQ16[min(2815,max(-2815,k*176-2816))+2815]<<8
    for i in range(2048):
        for k in range(34): v_=SQ16[min(2815,max(-2815,k*176-2816))+2815]<<8; apm2[i,k]=v_; apm3[i,k]=v_
    rc=np.array([0,0xFFFFFFFF,0,0],np.int64)
    if not enc:
        for _ in range(4): rc[2]=(rc[2]<<8)|(buf[rc[3]] if rc[3]<len(buf) else 0); rc[3]+=1
    mv=np.zeros((H//B+1,W//B+1,2),np.int64); fmv=np.zeros((H//B+1,W//B+1,2),np.int64); nb=2*R+1
    fl=np.full((2,H+1,W+2,3),255,np.int64); hm=np.zeros((2,H+1,W+2),np.int64)   # 塗りの色 / どの候補が当たったか (余白つき)
    cur=np.full((H+1,W+2,3),255,np.int64); mcp=np.full((H+1,W+2,3),255,np.int64)
    C=np.zeros((7,3),np.int64); F=np.zeros((7,3),np.int64); CY=np.zeros(7,np.int64); CX=np.zeros(7,np.int64); MD=np.zeros(3,np.int64); er=np.zeros(3,np.int64); got=np.zeros(3,np.int64)
    order=np.array([1,0,2])
    oA=np.zeros((13,13),np.int64); ob=np.zeros(13,np.int64); oq=np.zeros(13,np.int64); oqv=np.zeros(13,np.int64)
    oAs=np.zeros((8,8),np.int64); obs=np.zeros(8,np.int64); oqs=np.zeros(8,np.int64); oqvs=np.zeros(8,np.int64)
    MB=(1<<20)-1; M1=np.full(MB+1,-1,np.int32); M2=np.full(MB+1,-1,np.int32); MC1=np.zeros(MB+1,np.uint8); MC2=np.zeros(MB+1,np.uint8)
    bval=np.zeros(3*5*5*5*3,np.int64); CF=np.zeros(7,np.int64); FH=np.zeros((N,H,W,3),np.uint8); HH=np.zeros((N,H,W),np.uint8); rfm=np.zeros((H//B+1,W//B+1),np.int64)
    for f in range(N):
        a=f&1; b=1-a; pf=max(0,f-1); cur[:]=255; mcp[:]=255
        for y in range(H):
            if not enc and rc[3]>len(buf): return rc[3]   # データが足りないので、ここでやめる
            for x in range(W):
                if x%B==0 and y%B==0 and f:
                    by,bx=y//B,x//B; lm=mv[by,bx-1] if bx else (mv[by-1,bx] if by else np.zeros(2,np.int64))
                    dy,dx=best_motion(v[f],v[pf],y,x,H,W,lm) if enc else (0,0)
                    for i in range(NM): h[i]=M-16-i
                    if code_bit(int(dy==lm[0] and dx==lm[1]),enc,rc,buf,T,cnt,wt,h,0,1,2,3,4,st,mwt,0,apm,apc,1023,apm2,apc2,2047,apm3,apc3,2047): dy,dx=lm[0],lm[1]
                    else:
                        val=(dy+R)*nb+dx+R; node=1
                        for q in range(7,-1,-1):
                            for i in range(NM): h[i]=M-4096-node*8-i
                            node=node*2+code_bit((val>>q)&1,enc,rc,buf,T,cnt,wt,h,5,6,7,8,9,st,mwt,1,apm,apc,1022,apm2,apc2,2046,apm3,apc3,2046)
                        val=node-256; dy,dx=val//nb-R,val%nb-R
                    mv[by,bx,0]=dy; mv[by,bx,1]=dx
                    lf=fmv[by,bx-1] if bx else (fmv[by-1,bx] if by else np.zeros(2,np.int64))
                    fy,fx=best_qpel_rdo(v[f],v[pf],y,x,H,W,dy,dx,lf) if enc else (0,0)
                    for i in range(NM): h[i]=M-64-i
                    if code_bit(int(fy==lf[0] and fx==lf[1]),enc,rc,buf,T,cnt,wt,h,10,11,12,13,14,st,mwt,2,apm,apc,1021,apm2,apc2,2045,apm3,apc3,2045): fy,fx=lf[0],lf[1]
                    else:
                        fval=(fy+2)*5+(fx+2); l_=0; r_=24; fnode=1
                        while l_<r_:
                            m_=(l_+r_)>>1
                            for i in range(NM): h[i]=M-4600-fnode*8-i
                            bt=code_bit(int(fval>m_),enc,rc,buf,T,cnt,wt,h,15,16,17,18,19,st,mwt,3,apm,apc,1020,apm2,apc2,2044,apm3,apc3,2044)
                            if bt: l_=m_+1
                            else: r_=m_
                            fnode=fnode*2+bt
                        fy,fx=l_//5-2,l_%5-2
                    fmv[by,bx,0]=fy; fmv[by,bx,1]=fx
                    if f>=2:
                        lr=rfm[by,bx-1] if bx else (rfm[by-1,bx] if by else np.int64(0))
                        if lr>f-1: lr=np.int64(0)
                        ri=pick_ref(v,f,y,x,H,W,dy,dx,fy,fx,lr) if enc else np.int64(0)
                        u_=int(bx>0 and rfm[by,bx-1]>0)+2*int(by>0 and rfm[by-1,bx]>0)+4*int(by>0 and (bx+1)*B<W and rfm[by-1,bx+1]>0)
                        for i in range(NM): h[i]=M-12000-u_*40-i
                        if code_bit(int(ri==lr),enc,rc,buf,T,cnt,wt,h,20,21,22,23,24,st,mwt,4,apm,apc,1019,apm2,apc2,2043,apm3,apc3,2043): ri=lr
                        else:
                            node=1
                            for q in range(4,-1,-1):
                                for i in range(NM): h[i]=M-9000-node*40-i
                                node=node*2+code_bit((ri>>q)&1,enc,rc,buf,T,cnt,wt,h,25,26,27,28,29,st,mwt,5,apm,apc,1018,apm2,apc2,2042,apm3,apc3,2042)
                            ri=node-32
                        rfm[by,bx]=ri
                        if ri: mv[by,bx,:]=0; fmv[by,bx,:]=0
                    else: rfm[by,bx]=0
                by,bx=y//B,x//B; pb=max(0,f-1-rfm[by,bx]) if f else 0
                dy0,dx0=mv[by,bx,0],mv[by,bx,1]; fy0,fx0=fmv[by,bx,0],fmv[by,bx,1]
                has_sub=1 if (f and (fy0!=0 or fx0!=0)) else 0
                my=min(H-1,max(0,y+dy0)); mx=min(W-1,max(0,x+dx0))
                Y,X=y+1,x+1; w=cur[Y,X-1]; n=cur[Y-1,X]; nw=cur[Y-1,X-1]; ne=cur[Y-1,X+1]
                for c in range(3):
                    MD[c]=med(w[c],n[c],nw[c])
                    pv=interp4(v[pb],4*(y+dy0)+fy0,4*(x+dx0)+fx0,H,W,c) if has_sub else (np.int64(v[pb,my,mx,c]) if f else w[c])
                    mcp[Y,X,c]=pv
                    F[0,c]=FH[pb,my,mx,c] if f else fl[a,Y,X-1,c]
                    F[1,c]=fl[a,Y,X-1,c]; F[2,c]=fl[a,Y-1,X,c]; F[3,c]=fl[a,Y-1,X+1,c]
                    C[0,c]=pv; C[1,c]=w[c]; C[2,c]=n[c]; C[3,c]=ne[c]
                CF[:]=pf; CY[0]=my; CX[0]=mx; pl_=pf; pt_=pf
                if f and bx>0:
                    ly=min(H-1,max(0,y+mv[by,bx-1,0])); lx=min(W-1,max(0,x+mv[by,bx-1,1]))
                    CY[4]=ly; CX[4]=lx; pl_=max(0,f-1-rfm[by,bx-1]); CF[4]=pl_
                    for c in range(3): C[4,c]=np.int64(v[pl_,ly,lx,c]); F[4,c]=FH[pl_,ly,lx,c]
                else:
                    CY[4]=my; CX[4]=mx
                    for c in range(3): C[4,c]=C[0,c]; F[4,c]=F[0,c]
                if f and by>0:
                    ty=min(H-1,max(0,y+mv[by-1,bx,0])); tx=min(W-1,max(0,x+mv[by-1,bx,1]))
                    CY[5]=ty; CX[5]=tx; pt_=max(0,f-1-rfm[by-1,bx]); CF[5]=pt_
                    for c in range(3): C[5,c]=np.int64(v[pt_,ty,tx,c]); F[5,c]=FH[pt_,ty,tx,c]
                else:
                    CY[5]=my; CX[5]=mx
                    for c in range(3): C[5,c]=C[0,c]; F[5,c]=F[0,c]
                CY[6]=y; CX[6]=x
                if f:
                    for c in range(3): C[6,c]=np.int64(v[pf,y,x,c]); F[6,c]=fl[b,y+1,x+1,c]
                else:
                    for c in range(3): C[6,c]=C[0,c]; F[6,c]=F[0,c]
                yq=max(0,Y-2); xl=max(0,X-2); xr=min(W+1,X+2)
                hk=np.int64(17)
                for c in range(3): hk=((hk*0x2F0B4C47+w[c])*0x2F0B4C47+n[c]*257+nw[c])&0xFFFFFFFFFF; hk=(hk*0x2F0B4C47+ne[c]*263+cur[Y,xl,c])&0xFFFFFFFFFF; hk=(hk*0x2F0B4C47+cur[yq,X,c]+7)&0xFFFFFFFFFF
                i1=(hk^(hk>>19))&MB
                for c in range(3): hk=((hk*0x2F0B4C47+cur[yq,X-1,c])*0x2F0B4C47+cur[yq,X+1,c]*257+cur[Y-1,xl,c])&0xFFFFFFFFFF; hk=(hk*0x2F0B4C47+cur[Y-1,xr,c]+3)&0xFFFFFFFFFF
                i2=(hk^(hk>>19))&MB
                m2_=M2[i2]; m1_=M1[i1]; c2_=np.int64(MC2[i2]); c1_=np.int64(MC1[i1])
                m_=m2_ if m2_>=0 else m1_; mc_=min(7,(4+min(3,c2_)) if m2_>=0 else min(3,c1_))
                if m_<0: mc_=0
                mc0=(m_>>16)&255; mc1=(m_>>8)&255; mc2=m_&255
                for pass_ in range(3):        # 思い出した色と前コマの色を、当たった回数順で空き枠に入れる
                    if pass_==1:
                        if f>=2 and x>0 and y>0:
                            r_hi=f-1 if pb!=pf else f-2
                            for k in range(4,7):
                                dup=False
                                for j in range(k):
                                    if C[j,0]==C[k,0] and C[j,1]==C[k,1] and C[j,2]==C[k,2]: dup=True; break
                                if not dup: continue
                                bs_=0; br=-1
                                for r in range(r_hi,max(-1,r_hi-32),-1):
                                    if not(v[r,y,x-1,1]==w[1] and v[r,y-1,x,1]==n[1] and v[r,y,x-1,0]==w[0] and v[r,y-1,x,0]==n[0] and v[r,y,x-1,2]==w[2] and v[r,y-1,x,2]==n[2]): continue
                                    q_0,q_1,q_2=v[r,y,x,0],v[r,y,x,1],v[r,y,x,2]; old=False
                                    for j in range(k):
                                        if C[j,0]==q_0 and C[j,1]==q_1 and C[j,2]==q_2: old=True; break
                                    if old: continue
                                    sc=1+int(v[r,y-1,x-1,0]==nw[0] and v[r,y-1,x-1,1]==nw[1] and v[r,y-1,x-1,2]==nw[2])
                                    if x+1<W: sc+=int(v[r,y-1,x+1,0]==ne[0] and v[r,y-1,x+1,1]==ne[1] and v[r,y-1,x+1,2]==ne[2])
                                    if sc>bs_: bs_=sc; br=r
                                    if sc==3: break
                                if br<0: break
                                CF[k]=br; CY[k]=y; CX[k]=x
                                for c in range(3): C[k,c]=np.int64(v[br,y,x,c]); F[k,c]=FH[br,y,x,c]
                    else:
                        for mi_ in range(2):
                            if mi_==0:
                                mv_c=m2_; ok_=(m2_>=0 and (c2_>=1 if pass_==0 else c2_==0)); cf_tag=-2
                            else:
                                mv_c=m1_; ok_=(m1_>=0 and (c1_>=2 if pass_==0 else c1_==1)); cf_tag=-1
                            if not ok_: continue
                            q_0=(mv_c>>16)&255; q_1=(mv_c>>8)&255; q_2=mv_c&255
                            for k in range(4,7):
                                dup=False
                                for j in range(k):
                                    if C[j,0]==C[k,0] and C[j,1]==C[k,1] and C[j,2]==C[k,2]: dup=True; break
                                if not dup: continue
                                old=False
                                for j in range(k):
                                    if C[j,0]==q_0 and C[j,1]==q_1 and C[j,2]==q_2: old=True; break
                                if not old:
                                    CF[k]=cf_tag; C[k,0]=q_0; C[k,1]=q_1; C[k,2]=q_2
                                    if q_1<F[1,1] and q_0<=F[1,0] and q_2<=F[1,2]:
                                        F[k,0]=F[1,0]; F[k,1]=F[1,1]; F[k,2]=F[1,2]
                                    else:
                                        F[k,0]=q_0; F[k,1]=q_1; F[k,2]=q_2
                                break
                rw,rn,re_,rp=hm[a,Y,X-1],hm[a,Y-1,X],hm[a,Y-1,X+1],(np.int64(HH[pb,my,mx]) if f else np.int64(0))
                hw=5 if rw==7 else (4 if rw>=4 else rw); hn=5 if rn==7 else (4 if rn>=4 else rn)
                he=5 if re_==7 else (4 if re_>=4 else re_); hp=5 if rp==7 else (4 if rp>=4 else rp)
                hs=hw+6*hn+36*he+216*hp
                eq=0
                for i in range(4):
                    for j in range(i+1,5):
                        jj=0 if j==4 else j
                        eq=eq*2+int(C[i,0]==C[jj,0] and C[i,1]==C[jj,1] and C[i,2]==C[jj,2])
                pq=0
                if f:
                    e1=v[pb,my,min(W-1,mx+1)]; s1=v[pb,min(H-1,my+1),mx]; q1=v[pb,my,mx]
                    pq=1+int(e1[0]==q1[0] and e1[1]==q1[1] and e1[2]==q1[2])+2*int(s1[0]==q1[0] and s1[1]==q1[1] and s1[2]==q1[2])
                cw=(w[0]*65536+w[1]*256+w[2]); cn=(n[0]*65536+n[1]*256+n[2]); cp=(C[0,0]*65536+C[0,1]*256+C[0,2])
                hit=7; nc=7
                flat=True
                for c in range(3):
                    if w[c]!=n[c] or w[c]!=nw[c] or w[c]!=ne[c]: flat=False
                if flat: og=-1; og2=-1
                else: og,og2=ols2(cur,mcp,1 if f else 0,Y,X,1,-1,W,oA,ob,oq,oqv,oAs,obs,oqs,oqvs)
                if og<0: og=4*MD[1]
                if og2<0: og2=4*MD[1]
                # 第2版と同じ種類の手がかり(緑の面で見る)
                y2_=max(0,Y-2); x2l=max(0,X-2); x2r=min(W+1,X+2)
                g_ww=np.int64(cur[Y,x2l,1]); g_nn=np.int64(cur[y2_,X,1]); g_nne=np.int64(cur[y2_,X+1,1]); g_nnw=np.int64(cur[y2_,X-1,1]); g_nww=np.int64(cur[Y-1,x2l,1]); g_nee=np.int64(cur[Y-1,x2r,1])
                fr0,fr1,fr2=F[1,0],F[1,1],F[1,2]
                if abs(fr0-K[0])+abs(fr1-K[1])+abs(fr2-K[2])<12:
                    if abs(F[2,0]-K[0])+abs(F[2,1]-K[1])+abs(F[2,2]-K[2])>=12: fr0,fr1,fr2=F[2,0],F[2,1],F[2,2]
                    elif abs(F[3,0]-K[0])+abs(F[3,1]-K[1])+abs(F[3,2]-K[2])>=12: fr0,fr1,fr2=F[3,0],F[3,1],F[3,2]
                k0,k1,k2=K[0],K[1],K[2]
                t_nww=tri_fk(cur[Y-1,x2l,0],cur[Y-1,x2l,1],cur[Y-1,x2l,2],fr0,fr1,fr2,k0,k1,k2)
                t_nw=tri_fk(nw[0],nw[1],nw[2],fr0,fr1,fr2,k0,k1,k2)
                t_n=tri_fk(n[0],n[1],n[2],fr0,fr1,fr2,k0,k1,k2)
                t_ne=tri_fk(ne[0],ne[1],ne[2],fr0,fr1,fr2,k0,k1,k2)
                t_nee=tri_fk(cur[Y-1,x2r,0],cur[Y-1,x2r,1],cur[Y-1,x2r,2],fr0,fr1,fr2,k0,k1,k2)
                t_ww=tri_fk(cur[Y,x2l,0],cur[Y,x2l,1],cur[Y,x2l,2],fr0,fr1,fr2,k0,k1,k2)
                t_w=tri_fk(w[0],w[1],w[2],fr0,fr1,fr2,k0,k1,k2)
                t_nnw=tri_fk(cur[y2_,X-1,0],cur[y2_,X-1,1],cur[y2_,X-1,2],fr0,fr1,fr2,k0,k1,k2)
                t_nn=tri_fk(cur[y2_,X,0],cur[y2_,X,1],cur[y2_,X,2],fr0,fr1,fr2,k0,k1,k2)
                t_nne=tri_fk(cur[y2_,X+1,0],cur[y2_,X+1,1],cur[y2_,X+1,2],fr0,fr1,fr2,k0,k1,k2)
                ep7=((((((t_nww*3+t_nw)*3+t_n)*3+t_ne)*3+t_nee)*3+t_ww)*3+t_w)
                ep7v=((((((t_nnw*3+t_nn)*3+t_nne)*3+t_nw)*3+t_n)*3+t_ne)*3+t_w)
                ep5=(((t_nw*3+t_n)*3+t_ne)*3+t_ww)*3+t_w
                ex=(w[1]>>3)+(n[1]>>3)*32+(nw[1]>>3)*1024+(ne[1]>>3)*32768
                far=(g_ww>>5)+(g_nn>>5)*8+(g_nne>>5)*64+(g_nnw>>5)*512+(g_nww>>5)*4096+(g_nee>>5)*32768
                y1,y0=min(H-1,my+1),max(0,my-1); x1,x0=min(W-1,mx+1),max(0,mx-1)
                if f:
                    q0=np.int64(v[pb,my,mx,1]); pex=(q0>>3)+(np.int64(v[pb,my,x1,1])>>3)*32+(np.int64(v[pb,y1,mx,1])>>3)*1024+(np.int64(v[pb,my,x0,1])>>3)*32768
                    pdg=(np.int64(v[pb,y1,x0,1])>>5)+(np.int64(v[pb,y1,x1,1])>>5)*8+(np.int64(v[pb,y0,x0,1])>>5)*64+(np.int64(v[pb,y0,x1,1])>>5)*512+(np.int64(v[pb,y0,mx,1])>>5)*4096
                    p2=max(0,f-2); two=np.int64(v[p2,my,mx,1])>>3
                else: pex=0; pdg=0; two=0
                cw12=((w[0]>>4)*256+(w[1]>>4)*16+(w[2]>>4)); cn12=((n[0]>>4)*256+(n[1]>>4)*16+(n[2]>>4)); cp12=((C[0,0]>>4)*256+(C[0,1]>>4)*16+(C[0,2]>>4))
                cne12=((ne[0]>>4)*256+(ne[1]>>4)*16+(ne[2]>>4)); cnw12=((nw[0]>>4)*256+(nw[1]>>4)*16+(nw[2]>>4))
                if f:
                    p2=max(0,f-2)
                    c2_eq=int(v[p2,my,mx,0]==C[0,0] and v[p2,my,mx,1]==C[0,1] and v[p2,my,mx,2]==C[0,2])
                    pw_eq=int(v[pb,my,x0,0]==w[0] and v[pb,my,x0,1]==w[1] and v[pb,my,x0,2]==w[2])
                    pn_eq=int(v[pb,y0,mx,0]==n[0] and v[pb,y0,mx,1]==n[1] and v[pb,y0,mx,2]==n[2])
                    pe_eq=int(v[pb,y0,x1,0]==ne[0] and v[pb,y0,x1,1]==ne[1] and v[pb,y0,x1,2]==ne[2])
                    pmatch=pw_eq+2*pn_eq+4*pe_eq+8*c2_eq
                else: pmatch=0
                for k in range(nc):
                    dup=False
                    for j in range(k):
                        if C[j,0]==C[k,0] and C[j,1]==C[k,1] and C[j,2]==C[k,2]: dup=True
                    if dup: continue
                    km=0; ks=0; hz=0
                    if k>=4:
                        kf=CF[k]
                        ks=int(rw==k)+2*int(rn==k)+4*int(re_==k)
                        if kf<0:
                            hz=4 if kf==-2 else 3
                            km=min(3,1+c2_) if kf==-2 else min(3,c1_)
                        else:
                            if f==0: continue
                            ky=CY[k]; kx=CX[k]; kx0=max(0,kx-1); ky0=max(0,ky-1)
                            km=int(v[kf,ky,kx0,0]==w[0] and v[kf,ky,kx0,1]==w[1] and v[kf,ky,kx0,2]==w[2])+2*int(v[kf,ky0,kx,0]==n[0] and v[kf,ky0,kx,1]==n[1] and v[kf,ky0,kx,2]==n[2])
                            hz=0 if (kf==pf or kf==pl_ or kf==pt_) else 1+int(v[kf,ky0,kx0,0]==nw[0] and v[kf,ky0,kx0,1]==nw[1] and v[kf,ky0,kx0,2]==nw[2])
                            if km<3 and ks==0: continue
                    h[0]=((eq*8+k)*8+pq+3)*0x9E3779B1>>7; h[1]=((hs*8+k)*8+pq+5)*0x9E3779B1>>9
                    h[2]=((cw%1000003)*1009+cn%1000003+k*77777+7)*0x85EBCA6B>>8; h[3]=((cw%1000003)*1013+cp%1000003+k*77773+11)*0x9E3779B1>>11
                    ck12=((C[k,0]>>4)*256+(C[k,1]>>4)*16+(C[k,2]>>4))
                    dk_w=qd((abs(C[k,0]-w[0])+abs(C[k,1]-w[1])+abs(C[k,2]-w[2]))>>1)
                    dk_n=qd((abs(C[k,0]-n[0])+abs(C[k,1]-n[1])+abs(C[k,2]-n[2]))>>1)
                    dk_p=qd((abs(C[k,0]-C[0,0])+abs(C[k,1]-C[0,1])+abs(C[k,2]-C[0,2]))>>1)
                    h[4]=(((cw12*16+pmatch)*8+k)+13)*0xC2B2AE35>>10; h[5]=(hs*8+k+17)*0x9E3779B1>>8
                    h[6]=((eq*1296+hs)*8+k+19)*0x85EBCA6B>>10; h[7]=(((cw%1000003)*1021+(ne[0]*7+ne[1]*31+ne[2]*127)+cn%65537*97)*8+k+23)*0xC2B2AE35>>11
                    h[8]=(eq*512+k+29)*0x9E3779B1>>9; h[9]=((cw%65521*8+k)*8+pq+31)*0x85EBCA6B>>7
                    h[10]=((ex*8+k)+101)*0x9E3779B1>>9; h[11]=((ex*32+(pex&31))*8+k+103)*0x85EBCA6B>>10; h[12]=(((far*32+(w[1]>>3))*32+(n[1]>>3))*8+k+107)*0xC2B2AE35>>8
                    h[13]=(((pex*32+(w[1]>>3))*32+(n[1]>>3))*8+k+109)*0x9E3779B1>>11; h[14]=(((pdg*32+(pex&31))*32+(w[1]>>3))*8+k+113)*0x85EBCA6B>>7; h[15]=((((pex*32+two)*6)+hw)*8+k+127)*0xC2B2AE35>>9
                    h[16]=((((hz*13+dk_w)*13+dk_n)*13+dk_p)*8+k+131)*0x9E3779B1>>8
                    h[17]=((((hz*4+km)*8+ks)*8+hw)*8+k+137)*0x85EBCA6B>>9 if k>=4 else (((pmatch*16+pq)*8+hw)*8+k+137)*0x85EBCA6B>>9
                    h[18]=((((hz*4+km)*8+ks)*32+(ck12&31))*8+k+139)*0xC2B2AE35>>10 if k>=4 else ((ck12*16+pmatch)*8+k+139)*0xC2B2AE35>>10
                    h[19]=(((cw12*4096+cn12)*8+k)+149)*0x9E3779B1>>11
                    h[20]=(((cp12*4096+ck12)*8+k)+151)*0x85EBCA6B>>8
                    h[21]=(((cnw12*4096+cne12)*8+k)+157)*0xC2B2AE35>>9
                    h[22]=M-38; h[23]=M-39
                    oc=min(40,max(-40,og-4*C[k,1]))+40
                    aoc=abs(og-4*C[k,1]); qoc=0 if aoc==0 else (1 if aoc<=2 else (2 if aoc<=6 else (3 if aoc<=16 else (4 if aoc<=40 else 5))))
                    h[24]=((oc*8+k)*8+hw+173)*0x9E3779B1>>9; h[25]=(((oc*8+k)*13+dk_w)*13+dk_n+179)*0x85EBCA6B>>8; h[26]=(((oc*8+k)*1024+(eq&1023))+181)*0xC2B2AE35>>10
                    h[27]=(((ep7*8+k)*6+hw)+191)*0x9E3779B1>>9; h[28]=(((ep7*8+k)*6+qoc)+193)*0x85EBCA6B>>8
                    h[29]=(((ep7v*8+k)*6+hw)+197)*0xC2B2AE35>>10; h[30]=(((ep5*8+k)*81+oc)+199)*0x9E3779B1>>7
                    oc2=min(40,max(-40,og2-4*C[k,1]))+40
                    h[31]=((oc2*8+k)*8+hw+211)*0x9E3779B1>>9; h[32]=(((oc2*8+k)*13+dk_w)*13+dk_n+223)*0x85EBCA6B>>8; h[33]=(((oc2*8+k)*1024+(eq&1023))+227)*0xC2B2AE35>>10
                    t=int(v[f,y,x,0]==C[k,0] and v[f,y,x,1]==C[k,1] and v[f,y,x,2]==C[k,2]) if enc else 0
                    gwn_s=abs(w[0]-n[0])+abs(w[1]-n[1])+abs(w[2]-n[2]); gwn_m=0 if gwn_s==0 else (1 if gwn_s<=6 else (2 if gwn_s<=30 else 3))
                    mk_=(0 if m_<0 else 1+int(C[k,0]==mc0 and C[k,1]==mc1 and C[k,2]==mc2))*8+mc_
                    h[34]=((mk_*8+k)*216+hs%216+229)*0x9E3779B1>>9; h[35]=((mk_*1024+(eq&1023))*8+k+233)*0x85EBCA6B>>8; h[36]=((mk_*16+pmatch)*8+k+239)*0xC2B2AE35>>10
                    w0k=64+((k*8+hw) if k<4 else (32+(k-4)*8+ks))
                    w1k=128+((k*1024+(eq&1023)) if k<4 else (4096+(k-4)*128+km*16+ks*2+(rw==k)))
                    w2k=(4608+k*12 if hz==0 else 5412+(hz-1)*12)+qoc*2+(1 if f else 0)
                    w3k=4704+k*36+hw*6+hn
                    w4k=4960+k*64+gwn_m*16+pmatch
                    ms_k=8+k*6+hw
                    ack=(k*64+pq*8+min(7,hn)) if k<4 else (920+(k-4)*32+km*8+ks)
                    ac2k=(k*128+hw*16+pmatch) if k<4 else (512+(k-4)*32+hw*5+min(4,hn))
                    mm_k=0 if m_<0 else (1 if not (C[k,0]==mc0 and C[k,1]==mc1 and C[k,2]==mc2) else (2 if (mc_==0 or mc_==4) else 3))
                    ac3k=(k*24+mm_k*6+qoc) if k<4 else (96+hz*24+mm_k*6+qoc)
                    if code_bit(t,enc,rc,buf,T,cnt,wt,h,w0k,w1k,w2k,w3k,w4k,st,mwt,ms_k,apm,apc,ack,apm2,apc2,ac2k,apm3,apc3,ac3k): hit=k; break
                if hit<7:
                    for c in range(3): got[c]=C[hit,c]; fl[a,Y,X,c]=F[hit,c]
                else:
                    er[:]=0; lc=0
                    for oi in range(3):
                        c=order[oi]
                        alt=mix(F[1,c],K[c],got[1]-K[1],F[1,1]-K[1]) if oi else MD[c]
                        if has_sub:
                            pr=min(255,max(0,C[0,c]+(got[1]-C[0,1]))) if oi else C[0,c]
                        else:
                            cor=min(255,max(0,MD[c]+er[lc])) if oi else MD[c]
                            pr=cor
                            if oi and abs(alt-cor)>2 and F[1,1]-got[1]>6: pr=alt
                        wwc=cur[Y,max(0,X-2),c]; nnc=cur[max(0,Y-2),X,c]
                        ppl=min(255,max(0,w[c]+n[c]-nw[c])); pne=min(255,max(0,w[c]+ne[c]-n[c]))
                        ph2=min(255,max(0,2*w[c]-wwc)); pv2=min(255,max(0,2*n[c]-nnc))
                        if oi:
                            ppl=min(255,max(0,ppl+er[lc])); pne=min(255,max(0,pne+er[lc]))
                            ph2=min(255,max(0,ph2+er[lc])); pv2=min(255,max(0,pv2+er[lc]))
                        dp1=qd(ppl-pr); dp2=qd(pne-pr); dp3=qd(ph2-pr); dp4=qd(pv2-pr)
                        qpv=0 if (f and C[0,c]<pr-2) else (2 if (f and C[0,c]>pr+2) else 1)
                        bc=(((oi*5+q5(w[c]-nw[c]))*5+q5(n[c]-nw[c]))*5+q5(ne[c]-n[c]))*3+qpv
                        db=qd((bval[bc]+128)>>8)
                        if f:
                            dtw=w[c]-(interp4(v[pb],4*(y+dy0)+fy0,4*(x-1+dx0)+fx0,H,W,c) if has_sub else np.int64(v[pb,my,x0,c])); dtn=n[c]-(interp4(v[pb],4*(y-1+dy0)+fy0,4*(x+dx0)+fx0,H,W,c) if has_sub else np.int64(v[pb,y0,mx,c]))
                            ptw=min(255,max(0,C[0,c]+dtw)); ptn=min(255,max(0,C[0,c]+dtn))
                            pta=min(255,max(0,C[0,c]+((dtw+dtn)>>1)))
                            dt1=qd(pta-pr); dt2=qd(ptw-pr); dt3=qd(ptn-pr)
                        else: dt1=0; dt2=0; dt3=0
                        if oi:
                            alt0=mix(F[0,c],K[c],got[1]-K[1],F[0,1]-K[1])
                            alt2=mix(F[2,c],K[c],got[1]-K[1],F[2,1]-K[1])
                            alt3=mix(F[3,c],K[c],got[1]-K[1],F[3,1]-K[1])
                            dm0=qd(alt0-pr); dm2=qd(alt2-pr); dm3=qd(alt3-pr)
                        else:
                            dm0=qd(F[0,1]-pr); dm2=qd(F[2,1]-pr); dm3=qd(F[3,1]-pr)
                        d1=qd(alt-pr); d2=qd(MD[c]-pr) if has_sub else qd(C[0,c]-pr); d3=qd(w[c]-pr); d4=qd(n[c]-pr); dl=qd(er[lc]) if oi else 0
                        d5=qd(got[1]-MD[1]) if oi==2 else (qd(got[1]-n[1]) if oi==1 else qd(ne[c]-pr))
                        c3a=qd(got[1]-C[0,1]) if oi else qd(((w[0]-n[0])+(w[2]-n[2]))>>1)
                        c3b=qd(er[1]) if oi==2 else (qd(got[1]-w[1]) if oi==1 else qd(((C[0,0]-w[0])+(C[0,2]-w[2]))>>1))
                        val=0
                        if enc: e=int(v[f,y,x,c])-pr; e=(e+128)%256-128; val=(e*2 if e>=0 else -e*2-1)
                        act=(1 if abs(w[c]-n[c])>4 else 0)+(2 if d2!=0 else 0)+(4 if has_sub else 0)
                        qdl=0 if dl==0 else (1 if (dl==1 or dl==7) else 2)
                        ac2_sub=min(3,hw) if has_sub==0 else (qdl if oi else min(3,dp1 if dp1<7 else dp1-6))
                        if oi==0: op=og; op2=og2
                        else: op,op2=ols2(cur,mcp,1 if f else 0,Y,X,c,got[1],W,oA,ob,oq,oqv,oAs,obs,oqs,oqvs)
                        if op<0: op=4*pr
                        if op2<0: op2=4*pr
                        od=min(60,max(-60,op-pr*4))+60; od2=min(60,max(-60,op2-pr*4))+60; od12=qd((op2-op+2)>>2)
                        aod=abs(op-pr*4); qod=0 if aod<=1 else (1 if aod<=4 else (2 if aod<=12 else (3 if aod<=32 else 4)))
                        ed_q=q5(w[c]-n[c]); od_q=qd((op-pr*4+2)>>2)
                        h_hit=0 if hw==0 else (1 if hw<5 else 2); n_hit=0 if hn==0 else (1 if hn<5 else 2); hn9=h_hit*3+n_hit
                        gwn=abs(w[c]-n[c]); gwn_q=0 if gwn==0 else (1 if gwn<=4 else (2 if gwn<=20 else 3))
                        t_flg=2 if has_sub else (1 if (f and abs(C[0,c]-pr)<=2) else 0); gt12=gwn_q*3+t_flg
                        ms_reg=0 if has_sub else (1 if hw<5 else 2)
                        mv_=(mc0 if c==0 else (mc1 if c==1 else mc2)) if m_>=0 else 0
                        if m_>=0 and oi and got[1]!=mc1: mv_=min(255,max(0,mv_+got[1]-mc1))
                        dmv=qd(mv_-pr) if m_>=0 else 0
                        m_bin=0 if m_<0 else (1 if mv_==pr else (2 if (mc_==0 or mc_==4) else 3))
                        o_ag=1 if abs(op-op2)<=4 else 0
                        node=1
                        for bb in range(7,-1,-1):
                            z=node*4+oi+(1024 if has_sub else 0)
                            h[0]=(z*16+41)*0x9E3779B1>>7; h[1]=((z*13+d1)*13+d2+43)*0x9E3779B1>>9; h[2]=((z*13+d3)*13+d4+47)*0x85EBCA6B>>8
                            h[3]=((z*13+dl)*13+d1+53)*0x9E3779B1>>11; h[4]=(((z*13+c3a)*13+c3b)*13+dl+59)*0xC2B2AE35>>10; h[5]=(((z*13+d2)*13+d5)*13+dl+61)*0x9E3779B1>>8
                            h[6]=((z*6+hw)*6+hn+67)*0x85EBCA6B>>10; h[7]=((z*256+pr)*13+dl+71)*0xC2B2AE35>>11
                            h[8]=((z*256+w[c])*256+n[c]+73)*0x9E3779B1>>9; h[9]=(((z*256+C[0,c])*256+pr)*13+dl+79)*0x85EBCA6B>>7
                            g1=got[1]>>2 if oi else np.int64(0)
                            h[10]=((z*1048576+ex)+101)*0x9E3779B1>>9; h[11]=(((z*64+g1)*32+(pex&31))*1024+(ex&1023)+103)*0x85EBCA6B>>10; h[12]=((z*262144+far)+107)*0xC2B2AE35>>8
                            h[13]=(((z*64+g1)*1048576+pex)+109)*0x9E3779B1>>11; h[14]=(((z*32768+pdg)*32+(w[1]>>3))+113)*0x85EBCA6B>>7; h[15]=(((z*256+got[1]*(oi>0))*256+F[1,c])*2+(oi>0)+127)*0xC2B2AE35>>9
                            h[16]=((z*13+dp1)*13+dp2+131)*0x9E3779B1>>8; h[17]=((z*13+dp3)*13+dp4+137)*0x85EBCA6B>>9; h[18]=(((z*13+dp1)*13+dp3)*13+dl+139)*0xC2B2AE35>>10
                            h[19]=((z*13+dt1)*13+d2+149)*0x9E3779B1>>8; h[20]=(((z*13+dt2)*13+dt3)*13+dl+151)*0x85EBCA6B>>9
                            h[21]=(((z*13+db)*13+dp1)*13+dl+157)*0xC2B2AE35>>10
                            h[22]=(((z*13+dm0)*13+dm2)*13+dl+163)*0x9E3779B1>>8
                            h[23]=(((z*13+d1)*13+dm3)*13+dm2+167)*0x85EBCA6B>>9
                            h[24]=((z*1024+op)*256+pr+173)*0x9E3779B1>>9; h[25]=((z*128+od)*13+d1+179)*0x85EBCA6B>>8; h[26]=((z*128+od)*6+hw+181)*0xC2B2AE35>>10
                            h[27]=((z*2187+ep7)+191)*0x9E3779B1>>9; h[28]=(((z*2187+ep7)*5+ed_q)+193)*0x85EBCA6B>>8
                            h[29]=((z*2187+ep7v)+197)*0xC2B2AE35>>10; h[30]=(((z*243+ep5)*13+(dl if oi else od_q))+199)*0x9E3779B1>>7
                            h[31]=((z*1024+op2)*256+pr+211)*0x9E3779B1>>9; h[32]=((z*128+od2)*13+od12+223)*0x85EBCA6B>>8; h[33]=((z*128+od2)*6+hw+227)*0xC2B2AE35>>10
                            ob_=oi*8+bb
                            h[34]=((z*8+mc_)*256+mv_+229)*0x9E3779B1>>9; h[35]=(((z*8+mc_)*13+dmv)*13+d1+233)*0x85EBCA6B>>8; h[36]=(((z*8+mc_)*256+mv_)*256+pr+239)*0xC2B2AE35>>10
                            ac2r=640+oi*256+bb*32+act*4+ac2_sub
                            ac3r=256+((ob_*4+m_bin)*5+qod)*2+o_ag
                            node=node*2+code_bit((val>>bb)&1,enc,rc,buf,T,cnt,wt,h,5504+ob_,5632+oi*256+node,6400+ob_*5+qod,6656+ob_*9+hn9,6912+ob_*12+gt12,st,mwt,64+ob_*3+ms_reg,apm,apc,320+oi*200+min(node,199),apm2,apc2,ac2r,apm3,apc3,ac3r)
                        val=node-256; e=val//2 if val%2==0 else -(val+1)//2; got[c]=(pr+e)%256; er[c]=got[c]-MD[c]; lc=c
                        re=min(32,max(-32,e))
                        bval[bc]+=((re<<8)-bval[bc])>>4
                    for c in range(3):
                        fl[a,Y,X,c]=got[c]
                    if got[1]<F[1,1] and got[0]<=F[1,0] and got[2]<=F[1,2]:
                        for c in range(3): fl[a,Y,X,c]=F[1,c]
                gc=got[0]*65536+got[1]*256+got[2]
                if M1[i1]==gc: MC1[i1]=min(250,MC1[i1]+1)
                else: M1[i1]=gc; MC1[i1]=0
                if M2[i2]==gc: MC2[i2]=min(250,MC2[i2]+1)
                else: M2[i2]=gc; MC2[i2]=0
                hm[a,Y,X]=hit; HH[f,y,x]=hit
                for c in range(3): FH[f,y,x,c]=fl[a,Y,X,c]
                for c in range(3):
                    cur[Y,X,c]=got[c]
                    if not enc: v[f,y,x,c]=got[c]
    if enc:
        for i in range(4): buf[rc[3]]=(rc[1]>>(24-8*i))&255; rc[3]+=1
    return rc[3]

def line_color(v):             # 線の色を推定する(ある程度使われている色のうち、いちばん暗い色)
    c = v.reshape(-1, 3); u, n = np.unique(c, axis=0, return_counts=True); u = u[n > len(c)*.0008]
    return u[u.astype(int).sum(1).argmin()].astype(np.int64) if len(u) else np.zeros(3, np.int64)
def check_size(n, h, w, max_bytes):   # 大きさと、表のほかに使うメモリの見積もりを確かめる
    if not all(1 <= x <= 65535 for x in (n, h, w)): raise ValueError("枚数・高さ・幅は1〜65535だけに対応")
    if 10*n*h*w + 112*(h+1)*(w+2) > max_bytes: raise ValueError(f"動画が大きすぎます({n}枚 {h}x{w})。max_bytes を増やすと扱えます")
def encode(v, max_bytes=2 << 30):
    if not isinstance(v, np.ndarray) or v.dtype != np.uint8 or v.ndim != 4 or v.shape[3] != 3: raise ValueError("(枚数, 高さ, 幅, 3) の uint8 の配列だけに対応")
    check_size(*v.shape[:3], max_bytes); v = np.ascontiguousarray(v).copy()
    K = line_color(v); buf = np.zeros(v.size*2+4096, np.uint8); n = run(v, K, buf, True)
    return b"LCC5" + struct.pack("<3H3BI", *v.shape[:3], *K.tolist(), zlib.crc32(v.tobytes())) + buf[:n].tobytes()
def decode(b, max_bytes=2 << 30):
    if b[:4] != b"LCC5": raise ValueError("LCC5形式ではありません")
    if len(b) < 21: raise ValueError("データが途中で切れています")
    *shape, k0, k1, k2, crc = struct.unpack("<3H3BI", b[4:17]); check_size(*shape, max_bytes); v = np.zeros((*shape, 3), np.uint8)
    n = run(v, np.array([k0, k1, k2], np.int64), np.frombuffer(b[17:], np.uint8).copy(), False)
    if n > len(b)-17: raise ValueError("データが途中で切れているか、壊れています")
    if n < len(b)-17 or zlib.crc32(v.tobytes()) != crc: raise ValueError("データが壊れています")   # 余りがあるか、絵が違う
    return v

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("encode", "decode"): sys.exit(__doc__)
    _, m, src, dst = sys.argv
    if m == "encode": open(dst, "wb").write(encode(np.load(src)))
    else: np.save(dst, decode(open(src, "rb").read()))
