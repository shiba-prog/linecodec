"""同じ素材を既存形式の可逆モードでも圧縮し、容量と時間を比べる。復元結果が元と一致するかも確認。
映像ストリームは入れ物(コンテナ)の分を除いたデータ量、GIF等はファイル容量。"""
import csv, os, sys, subprocess as sp, time
import numpy as np, linecodec as L
from PIL import Image
os.makedirs("out", exist_ok=True)
G = ["-pix_fmt", "gray"]
# 白黒専用モードで可逆にならない形式は、色成分が一定値の420にする(色の分の容量はごくわずか)
C = ["-vf", "extractplanes=y,scale=in_range=pc:out_range=pc,format=yuv420p", "-color_range", "pc"]
ENC = {
 "APNG": ("png", ["-f", "apng", "-c:v", "apng", "-pred", "mixed", *G]),
 "WebP(可逆)": ("webp", ["-c:v", "libwebp_anim", "-lossless", "1", "-compression_level", "6", "-pix_fmt", "bgra"]),
 "FFV1": ("mkv", ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "999", "-slices", "4", *G]),
 "H.264(可逆)": ("mkv", ["-c:v", "libx264", "-preset", "veryslow", "-qp", "0", "-g", "999", *C]),
 "H.265(可逆)": ("mkv", ["-c:v", "libx265", "-preset", "veryslow", "-x265-params", "lossless=1:keyint=999:log-level=error", *G]),
 "VP9(可逆)": ("mkv", ["-c:v", "libvpx-vp9", "-lossless", "1", "-cpu-used", "1", "-g", "999", "-tune-content", "screen", *C]),
 "AV1(可逆)": ("mkv", ["-c:v", "libaom-av1", "-cpu-used", "2", "-g", "999", "-row-mt", "1", "-aom-params", "lossless=1:tune-content=screen", *G]),
 "AV1(非可逆 crf30)": ("mkv", ["-c:v", "libaom-av1", "-cpu-used", "2", "-g", "999", "-row-mt", "1", "-crf", "30", "-b:v", "0", "-aom-params", "tune-content=screen", *G]),
}
rows = []
def add(clip, name, size, t, exact, psnr=""):
    rows.append([clip, name, size, round(t, 1), exact, psnr]); print(*rows[-1], flush=True)
# 引数にGIFを渡すと、それを素材にして測る(白黒GIFのみ)。結果は results_gif.csv
def load(a):
    if not a.endswith(".gif"): return np.load(f"clips/{a}.npy")
    im = Image.open(a); fr = []
    for i in range(im.n_frames):
        im.seek(i); x = np.asarray(im.convert("RGB"))
        if (x != x[..., :1]).any(): sys.exit(f"{a}: 色つきGIFには未対応です")
        fr.append(x[..., 0])
    return np.stack(fr)
for src in (sys.argv[1:] or ["swim", "pan", "panfrac", "boil", "noisy"]):
    clip = os.path.splitext(os.path.basename(src))[0]
    v = load(src); n, h, w = v.shape
    if src.endswith(".gif"): add(clip, "元のGIF", os.path.getsize(src), 0, True)
    f = f"out/{clip}_max.webp"; t = time.time()
    Image.fromarray(v[0]).convert("RGB").save(f, save_all=True, append_images=[Image.fromarray(x).convert("RGB") for x in v[1:]], lossless=True, quality=100, method=6, minimize_size=True, duration=100)
    t = time.time()-t; im = Image.open(f); fr = []
    for i in range(im.n_frames): im.seek(i); fr += [np.asarray(im.convert("RGB"))[..., 0]]*round(im.info["duration"]/100)
    add(clip, "WebP(可逆・最大設定)", os.path.getsize(f), t, len(fr) == n and bool((np.stack(fr) == v).all()))
    try:
        import imagecodecs as ic
        t = time.time(); js = [ic.jpegxl_encode(x, lossless=True, effort=9) for x in v]; t = time.time()-t
        add(clip, "JPEG XL(可逆・1枚ずつ)", sum(map(len, js)), t, all((ic.jpegxl_decode(j) == x).all() for j, x in zip(js, v)))
    except ImportError: pass
    for name, lv in (("試作0 差分+zlib", None), ("試作1 フレーム内予測", 0), ("試作2 +前フレーム", 1), ("試作3 +動き追跡", 2), ("試作4 +前フレームを広く見る(既定)", 5)):
        t = time.time(); b = L.simple_encode(v) if lv is None else L.encode(v, lv); t = time.time()-t
        d = L.simple_decode(b) if lv is None else L.decode(b)
        add(clip, name, len(b), t, bool((d == v).all()))
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", "24", "-i", "-"]
    for name, (ext, a) in ENC.items():
        f = f"out/{clip}_{list(ENC).index(name)}.{ext}"; t = time.time()
        r = sp.run(["ffmpeg", "-y", "-v", "error", *raw, *a, f], input=v.tobytes(), capture_output=True); t = time.time()-t
        if r.returncode: print(clip, name, "失敗", r.stderr.decode()[-300:]); continue
        if ext == "mkv":
            s = sp.run(["ffprobe", "-v", "error", "-show_entries", "packet=size", "-of", "csv=p=0", f], capture_output=True, text=True).stdout
            size = sum(int(x.strip(",")) for x in s.split())
        else: size = os.path.getsize(f)
        if ext == "webp":
            im = Image.open(f); fr = []
            for i in range(im.n_frames): im.seek(i); fr += [np.asarray(im.convert("RGB"))[..., 0]]*round(im.info.get("duration", 0)/1000*24 or 1)
            full = len(fr) == n and bool((np.stack(fr) == v).all())
            add(clip, name, size, t, full if len(fr) == n else f"復元{len(fr)}枚"); continue
        r = sp.run(["ffmpeg", "-v", "error", "-i", f, "-fps_mode", "passthrough", *(["-vf", "extractplanes=y"] if a[-2:] == C[-2:] else []), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
        d = np.frombuffer(r.stdout, np.uint8)
        if d.size != v.size: add(clip, name, size, t, f"復元{d.size/(w*h):g}枚"); continue
        e = ((d.reshape(v.shape).astype(float)-v)**2).mean()
        add(clip, name, size, t, bool(e == 0), "" if e == 0 else round(10*np.log10(65025/e), 1))
csv.writer(open("results_gif.csv" if sys.argv[1:] else "results.csv", "w", encoding="utf-8-sig", newline="")).writerows([["素材", "方式", "バイト数", "圧縮秒", "元と完全一致", "PSNR"], *rows])
