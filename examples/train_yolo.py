"""Operator-only optional supervised fine-tuning using approved local data and weights."""
import argparse
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--data",required=True);p.add_argument("--epochs",type=int,default=10);p.add_argument("--device",default="cpu");a=p.parse_args()
    if not Path(a.weights).is_file() or not Path(a.data).is_file() or not 1<=a.epochs<=100:raise ValueError("approved local files and valid epochs required")
    from ultralytics import YOLO
    # Dataset YAML and weights must be trusted and approved; no user-uploaded executable config.
    model=YOLO(a.weights)
    model.train(data=a.data,epochs=a.epochs,imgsz=640,device=a.device,seed=123,workers=2,project="runs",name="visioniq")
    print("Training complete; review held-out eval, artifact license, digest and release approval before serving.")
if __name__=="__main__":main()
