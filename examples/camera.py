"""Authorized camera on local device; opt-in OpenCV dependency. No streaming server."""
import argparse,json
from pathlib import Path
from PIL import Image
from visioniq.vision import track,ShapeModel
def main():
    import cv2
    p=argparse.ArgumentParser();p.add_argument("--device",type=int,default=0);p.add_argument("--output",default="camera-results.json");a=p.parse_args()
    cap=cv2.VideoCapture(a.device);frames=[]
    try:
        for _ in range(12):
            ok,frame=cap.read()
            if not ok:break
            frames.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    finally:cap.release()
    if not frames:raise RuntimeError("camera unavailable")
    r=track(frames,ShapeModel("models/shape-v1.json"))
    for f in r["frames"]:f.pop("preview_png",None)
    Path(a.output).write_text(json.dumps(r,indent=2))
if __name__=="__main__":main()
