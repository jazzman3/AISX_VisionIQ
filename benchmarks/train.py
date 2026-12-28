"""Reproducible synthetic training and held-out evaluation; no public data claims."""
import json,time, argparse, hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from visioniq.vision import components,features,ShapeModel,analyze,iou,decode,encode
CLASSES=["circle","rectangle","triangle"]
def sample(rng,kind):
    im=Image.new("RGB",(128,128),(248,248,248));d=ImageDraw.Draw(im)
    w=int(rng.integers(35,65));h=w if kind=="circle" else int(rng.integers(35,65))
    x=int(rng.integers(3,125-w));y=int(rng.integers(3,125-h))
    color=tuple(int(v) for v in rng.integers(15,110,3))
    box=(x,y,x+w,y+h)
    if kind=="circle":d.ellipse(box,fill=color)
    elif kind=="rectangle":d.rectangle(box,fill=color)
    else:d.polygon([(x+w//2,y),(x,y+h),(x+w,y+h)],fill=color)
    return im,[x,y,x+w+1,y+h+1]
def data(seed,n):
    rng=np.random.default_rng(seed)
    for k in CLASSES:
        for _ in range(n):
            im,box=sample(rng,k); yield im,box,k
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--model",default="models/shape-v1.json");parser.add_argument("--report",default="benchmarks/results.json");args=parser.parse_args()
    x=[];y=[]
    for im,box,k in data(123,200):
        _,regs=components(im);x.append(features(regs[0][0]));y.append(k)
    scaler=StandardScaler().fit(x);clf=LogisticRegression(max_iter=1000,random_state=123).fit(scaler.transform(x),y)
    m={"version":"1.0.0","classes":clf.classes_.tolist(),"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":clf.coef_.tolist(),"bias":clf.intercept_.tolist(),"training_seed":123,"training_samples":600}
    Path(args.model).parent.mkdir(exist_ok=True,parents=True);Path(args.model).write_text(json.dumps(m,indent=2))
    model=ShapeModel(args.model);truth=[];pred=[];times=[];ious=[];mask_ious=[];tp=fp=fn=0
    for im,box,k in data(987,60):
        t=time.perf_counter();r=analyze(im,model);times.append((time.perf_counter()-t)*1000)
        truth.append(k);objs=r["objects"];pred.append(objs[0]["label"] if len(objs)==1 else "none")
        ious.append(iou(objs[0]["bbox"],box) if objs else 0)
        # Synthetic pixel mask is exactly the rendered colored region.
        expected=np.any(np.asarray(im)!=248,axis=2);actual=np.zeros_like(expected)
        if objs:
            for o in objs:
                mm=o["mask"];vals=np.repeat(np.arange(len(mm["rle"]))%2,mm["rle"]).reshape(mm["size"]).astype(bool)
                x1,y1,x2,y2=mm["bbox"];actual[y1:y2,x1:x2]|=vals
        mask_ious.append(float((actual&expected).sum()/max(1,(actual|expected).sum())))
        good=len(objs)==1 and objs[0]["label"]==k and ious[-1]>=.5
        tp+=int(good);fp+=len(objs)-int(good);fn+=1-int(good)
    report={"dataset":"AISX synthetic single high-contrast shape generator; no real-world dataset","train_seed":123,"test_seed":987,"train_samples":600,"test_samples":180,
      "classification":classification_report(truth,pred,labels=CLASSES,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(truth,pred,labels=CLASSES).tolist(),
      "detection":{"iou_threshold":.5,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"tp":tp,"fp":fp,"fn":fn,"mean_bbox_iou":float(np.mean(ious)),"mean_mask_iou":float(np.mean(mask_ious))},
      "latency_ms":{"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95)),"p99":float(np.percentile(times,99))},"model_sha256":model.digest,"limits":"Synthetic holdout only, single object, CPU; not COCO mAP, no hardware production claim."}
    Path(args.report).parent.mkdir(exist_ok=True,parents=True);Path(args.report).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
