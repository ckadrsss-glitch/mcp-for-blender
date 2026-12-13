import cv2, numpy as np, sys
import os
S = os.environ.get('WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))  # WORK/ref, WORK/models
d=np.load(S+'/ref/mocap.npz'); P2=d['P2']; BS=d['BS']; FM=d['FM']
cap=cv2.VideoCapture(sys.argv[1]); n=len(P2)
lab=np.zeros(n,int)  # 0 none 1 A 2 B
info=[]
for i in range(n):
    ok,fr=cap.read()
    if not ok: break
    h,w=fr.shape[:2]
    p=P2[i]
    if np.isnan(p[0,0]): info.append((0,0,0)); continue
    sh=(p[11,:2]+p[12,:2])/2; hp=(p[23,:2]+p[24,:2])/2
    vis=min(p[11,3],p[12,3])
    c=sh*0.55+hp*0.45 if p[23,3]>0.3 else sh+np.array([0,0.08])
    x,y=int(np.clip(c[0],0,1)*w-1),int(np.clip(c[1],0,1)*h-1)
    patch=fr[max(0,y-12):y+12,max(0,x-12):x+12].reshape(-1,3).astype(float)
    if len(patch)==0: info.append((0,0,0)); continue
    b,g,r=np.median(patch,0)
    hsv=cv2.cvtColor(np.uint8([[[b,g,r]]]),cv2.COLOR_BGR2HSV)[0,0]
    # beige: warm, r>b ; navy: b>r strongly
    if vis>0.4:
        lab[i]=2 if (b-r)>15 else (1 if (r-b)>10 else 0)
    info.append((r,g,b))
# smooth labels with majority filter
from collections import Counter
sm=lab.copy()
for i in range(n):
    w=lab[max(0,i-7):i+8]; w=w[w>0]
    sm[i]=Counter(w).most_common(1)[0][0] if len(w)>3 else 0
np.save(S+'/ref/labels.npy',sm)
# print segments
cur=None;st=0
for i in range(n+1):
    v=sm[i] if i<n else -1
    if v!=cur:
        if cur is not None and i-st>=6:
            face=np.mean(~np.isnan(BS[st:i,0]))
            print(f"{st/30:6.2f}-{i/30:6.2f} {'-AB'[cur]}  face={face:.2f}")
        cur=v; st=i
