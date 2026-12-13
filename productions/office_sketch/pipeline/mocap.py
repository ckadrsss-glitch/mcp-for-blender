import cv2, numpy as np, mediapipe as mp, sys, time
from mediapipe.tasks.python import vision, BaseOptions
import os
S = os.environ.get('WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))  # WORK/ref, WORK/models
V=sys.argv[1]
pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=S+'/models/pose_landmarker_heavy.task'),
    running_mode=vision.RunningMode.VIDEO, num_poses=1))
face=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=S+'/models/face_landmarker.task'),
    running_mode=vision.RunningMode.VIDEO, num_faces=1,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True))
cap=cv2.VideoCapture(V); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
PW=np.full((n,33,4),np.nan,np.float32); P2=np.full((n,33,4),np.nan,np.float32)
BS=np.full((n,52),np.nan,np.float32); FM=np.full((n,4,4),np.nan,np.float32); F2=np.full((n,478,2),np.nan,np.float32)
names=None; i=0; t0=time.time()
while True:
    ok,fr=cap.read()
    if not ok: break
    img=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(fr,cv2.COLOR_BGR2RGB))
    ts=int(i*1000/30)
    r=pose.detect_for_video(img,ts)
    if r.pose_world_landmarks:
        PW[i]=[[l.x,l.y,l.z,l.visibility] for l in r.pose_world_landmarks[0]]
        P2[i]=[[l.x,l.y,l.z,l.visibility] for l in r.pose_landmarks[0]]
    f=face.detect_for_video(img,ts)
    if f.face_blendshapes:
        BS[i]=[c.score for c in f.face_blendshapes[0]]
        names=[c.category_name for c in f.face_blendshapes[0]]
        FM[i]=np.array(f.facial_transformation_matrixes[0])
        F2[i]=[[l.x,l.y] for l in f.face_landmarks[0]]
    i+=1
    if i%300==0: print(i,n,time.time()-t0,flush=True)
np.savez_compressed(S+'/ref/mocap.npz',PW=PW[:i],P2=P2[:i],BS=BS[:i],FM=FM[:i],F2=F2[:i],names=np.array(names))
print('done',i)
