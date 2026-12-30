"""第3版の調整に使った自作素材 flat(ベタ塗り)と grad(グラデーション)を color_clips/ に作る。640x360, 30フレーム, RGB"""
import os
import numpy as np
from PIL import Image, ImageDraw
W,H,N,S=640,360,30,4
def sm(a): # box縮小(各チャンネル)
    return np.asarray(Image.fromarray(a).resize((W,H),Image.BOX))
def grad(c0,c1):
    t=np.linspace(0,1,H*S)[:,None,None]; return np.broadcast_to((np.array(c0)*(1-t)+np.array(c1)*t).round().astype(np.uint8),(H*S,W*S,3))
class Scene:
    def __init__(s): s.sh=[]; s.ln=[]
    def poly(s,p,c,c2=None): s.sh.append((p,c,c2 or tuple(int(x*.6) for x in c))); s.ln.append((p+[p[0]],2.2))
    def line(s,p,w=2.0): s.ln.append((p,w))
    def render(s,bg,bg2,kind):
        base=Image.new('RGB',(W*S,H*S),bg); arr=np.array(base)
        if kind=='grad': arr=np.array(grad(bg,bg2))
        for p,c,c2 in s.sh:
            m=Image.new('1',(W*S,H*S)); ImageDraw.Draw(m).polygon([(x*S,y*S) for x,y in p],fill=1); m=np.asarray(m)
            arr[m]=(grad(c,c2)[m] if kind=='grad' else c)
        L=Image.new('L',(W*S,H*S),255); d=ImageDraw.Draw(L)
        for p,w in s.ln: d.line([(x*S,y*S) for x,y in p],fill=0,width=int(w*S),joint='curve')
        L=np.asarray(L); k=(70,35,25) if kind=='cline' else (0,0,0)
        if kind=='line': arr[:]=255
        arr=arr.copy(); arr[L==0]=k
        return sm(arr),sm(L)
def jit(p,r,a=.5): return [(x+q,y+w) for (x,y),(q,w) in zip(p,r.normal(0,a,(len(p),2)))]
def fish(s,cx,cy,sz,ph,f,c,r):
    t=np.linspace(0,1,24); b=lambda u:np.sin(ph-u*3)*sz*.12*u
    top=[(cx-f*sz*(u-.4),cy-np.sin(np.pi*u**.8)*sz*.28+b(u)) for u in t]; bot=[(cx-f*sz*(u-.4),cy+np.sin(np.pi*u**.8)*sz*.24+b(u)) for u in t]
    ex,ey=top[-1]; sw=np.sin(ph-3.6)*sz*.12
    s.poly(jit([(ex,ey),(ex-f*sz*.28,ey-sz*.2+sw),(ex-f*sz*.2,ey+sw),(ex-f*sz*.28,ey+sz*.2+sw)],r),tuple(int(x*.8) for x in c))
    s.poly(jit(top+bot[::-1][1:],r),c); s.poly([(cx+f*sz*.27+sz*.03*np.cos(a),cy-sz*.05+sz*.03*np.sin(a)) for a in np.linspace(0,6,10)],(20,20,20))
def sea(f,seed=1):
    s=Scene(); r=np.random.default_rng(seed*999+f); b=np.random.default_rng(seed)
    s.poly([(x,300+8*np.sin(x/60)) for x in range(-5,650,8)]+[(645,365),(-5,365)],(214,190,130))
    for k in range(6):
        x0,h,a=b.uniform(20,620),b.uniform(50,130),b.uniform(0,6); l=[(x0-7+6*np.sin(u*5+a+f*.15),330-h*u) for u in np.linspace(0,1,14)]; s.poly(l+[(x+12*(1-i/13)+2,y) for i,(x,y) in enumerate(l)][::-1],(60,140,80))
    fish(s,140+f*5.3,130+8*np.sin(f/5),150,f*.45,1,(240,140,50),r); fish(s,540-f*4.1,220,90,f*.6,-1,(230,80,110),r)
    return s,(120,190,230),(40,90,160)
if __name__=='__main__':
    os.makedirs('color_clips',exist_ok=True)
    for k in ('flat','grad'):
        v=[]
        for f in range(N): s,b,b2=sea(f); v.append(s.render(b,b2,k)[0])
        np.save(f'color_clips/{k}.npy',np.stack(v)); print(k)
