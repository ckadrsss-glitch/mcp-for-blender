import numpy as np, wave
import os
S = os.environ.get('WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))  # WORK/ref, WORK/models
w=wave.open(S+'/ref/audio.wav'); sr=w.getframerate(); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).reshape(-1,2).mean(1)/32768
fps=30; hop=sr//fps; n=len(x)//hop
win=np.hanning(2048)
rms=np.zeros(n); low=np.zeros(n); mid=np.zeros(n); high=np.zeros(n); cen=np.zeros(n); f0=np.zeros(n)
fr=np.fft.rfftfreq(2048,1/sr)
for i in range(n):
    c=i*hop+hop//2; s=x[max(0,c-1024):c+1024]
    if len(s)<2048: s=np.pad(s,(0,2048-len(s)))
    sp=np.abs(np.fft.rfft(s*win))**2
    band=lambda a,b: sp[(fr>=a)&(fr<b)].sum()
    rms[i]=np.sqrt((s**2).mean())
    low[i]=band(80,500); mid[i]=band(500,2000); high[i]=band(2000,6000)
    sv=sp[(fr>80)&(fr<4000)]; cen[i]=(fr[(fr>80)&(fr<4000)]*sv).sum()/(sv.sum()+1e-12)
    # pitch via autocorr
    seg=s[512:1536]; ac=np.correlate(seg,seg,'full')[len(seg)-1:]
    lo,hi=sr//400,sr//70; k=lo+np.argmax(ac[lo:hi]); f0[i]=sr/k if ac[k]>0.3*ac[0] else 0
db=20*np.log10(rms+1e-6)
np.savez(S+'/ref/audiofeat.npz',rms=rms,db=db,low=low,mid=mid,high=high,cen=cen,f0=f0)
# speech segments
thr=np.percentile(db,30)+8
act=db>thr
segs=[];st=None
for i,a in enumerate(act):
    if a and st is None: st=i
    if not a and st is not None:
        if i-st>3: segs.append((st,i))
        st=None
m=[]
for s in segs:
    if m and s[0]-m[-1][1]<8: m[-1]=(m[-1][0],s[1])
    else: m.append(s)
print('frames',n,'thr',thr)
for a,b in m:
    p=f0[a:b]; p=p[p>0]
    print(f"{a/30:6.2f}-{b/30:6.2f}  dur {(b-a)/30:4.1f}  f0med {np.median(p) if len(p) else 0:5.0f}  db {db[a:b].mean():5.1f}")
