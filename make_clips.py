"""テスト用の線画アニメを自作する(640x360, 24fps, 72フレーム, 8bitグレー)。"""
import os
import numpy as np
from PIL import Image, ImageDraw
W, H, N, S = 640, 360, 72, 4   # S: 4倍で描いて縮小 = なめらかな輪郭線

def canvas():
    im = Image.new("L", (W*S, H*S), 255); return im, ImageDraw.Draw(im)
def line(d, pts, w=2.0):
    d.line([(x*S, y*S) for x, y in pts], fill=0, width=int(w*S), joint="curve")
def fish(d, cx, cy, size, ph, face=1, jit=None):
    t = np.linspace(0, 1, 40)
    bend = lambda u: np.sin(ph - u*3)*size*0.12*u
    top = [(cx - face*size*(u-.4), cy - np.sin(np.pi*u**.8)*size*.28 + bend(u)) for u in t]
    bot = [(cx - face*size*(u-.4), cy + np.sin(np.pi*u**.8)*size*.24 + bend(u)) for u in t]
    ex, ey = top[-1]; sw = np.sin(ph-3.6)*size*.12
    tail = [(ex, ey), (ex-face*size*.28, ey-size*.2+sw), (ex-face*size*.2, ey+sw), (ex-face*size*.28, ey+size*.2+sw), (ex, ey)]
    fin = [(cx, cy), (cx-face*size*.16, cy+size*(.12+.04*np.sin(ph*2))), (cx-face*size*.05, cy+size*.02)]
    for p in (top, bot, tail, fin):
        if jit is not None: p = [(x+a, y+b) for (x, y), (a, b) in zip(p, jit.normal(0, .5, (len(p), 2)))]
        line(d, p)
    x, y, r = cx+face*size*.27, cy-size*.05, size*.025
    d.ellipse([(x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S], fill=0)
def scenery(d, rng):
    for k in range(3):
        a = rng.uniform(0, 6, 3)
        line(d, [(x, 290+k*22+8*np.sin(x/60+a[0])+4*np.sin(x/23+a[1])) for x in range(0, W+1, 4)], 1.5)
    for _ in range(14):
        x0, h, a = rng.uniform(0, W), rng.uniform(40, 120), rng.uniform(0, 6)
        line(d, [(x0+6*np.sin(u*5+a), 350-h*u) for u in np.linspace(0, 1, 20)], 1.5)
def small(im): return np.asarray(im.resize((W, H), Image.BOX))

def swim(seed=1):            # 固定背景の前を魚が泳ぐ
    out = []
    for f in range(N):
        im, d = canvas(); scenery(d, np.random.default_rng(seed))
        fish(d, 120+f*4.3, 120+10*np.sin(f/9), 130, f*.45); fish(d, 560-f*3.1, 210, 80, f*.6, -1)
        out.append(small(im))
    return np.stack(out)
def pan(seed=2):             # 背景全体が横に流れる
    rng = np.random.default_rng(seed); im = Image.new("L", (900*S, H*S), 255); d = ImageDraw.Draw(im)
    for _ in range(45):
        x, y, r = rng.uniform(0, 900), rng.uniform(20, 340), rng.uniform(8, 40); k = rng.integers(3, 8); a = rng.uniform(0, 6)
        line(d, [(x+r*(1+.3*np.sin(k*t+a))*np.cos(t), y+r*(1+.3*np.sin(k*t+a))*np.sin(t)) for t in np.linspace(0, 2*np.pi, 60)])
    big = np.asarray(im.resize((900, H), Image.BOX))
    return np.stack([big[:, 3*f:3*f+W] for f in range(N)])
def panfrac(seed=5):         # 横流れだが1フレーム3.25画素(端数)なので単純な平行移動では一致しない
    rng = np.random.default_rng(seed); im = Image.new("L", (900*S, H*S), 255); d = ImageDraw.Draw(im)
    for _ in range(45):
        x, y, r = rng.uniform(0, 900), rng.uniform(20, 340), rng.uniform(8, 40); k = rng.integers(3, 8); a = rng.uniform(0, 6)
        line(d, [(x+r*(1+.3*np.sin(k*t+a))*np.cos(t), y+r*(1+.3*np.sin(k*t+a))*np.sin(t)) for t in np.linspace(0, 2*np.pi, 60)])
    return np.stack([small(im.crop((13*f, 0, 13*f+W*S, H*S))) for f in range(N)])
def boil(seed=3):            # 手描き風: 3コマ打ちで線が毎回ゆらぐ
    out = []
    for f in range(N):
        g = f//3; im, d = canvas(); jit = np.random.default_rng(seed*1000+g)
        scenery(d, np.random.default_rng(seed)); fish(d, 330, 150, 230, g*.9, 1, jit)
        out.append(small(im))
    return np.stack(out)
def noisy(seed=4):           # 不利な素材: スキャン風の粒ノイズが毎フレーム変わる
    rng = np.random.default_rng(seed)
    return np.clip(swim(seed).astype(float)*.92+10+rng.normal(0, 3, (N, H, W)), 0, 255).round().astype(np.uint8)
CLIPS = dict(swim=swim, pan=pan, panfrac=panfrac, boil=boil, noisy=noisy)
if __name__ == "__main__":
    os.makedirs("clips", exist_ok=True)
    for k, fn in CLIPS.items():
        a = fn(); np.save(f"clips/{k}.npy", a); print(k, a.shape)
