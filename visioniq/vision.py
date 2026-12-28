"""Bounded CPU baseline for controlled, high-contrast inspection scenes."""
import base64, hashlib, io, json, math, re, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy.ndimage import label, find_objects, binary_erosion
MAX_PIXELS=4_000_000
MAX_BYTES=3_000_000
Image.MAX_IMAGE_PIXELS=MAX_PIXELS
class VisionError(ValueError): pass

def decode(value):
    try:
        raw=base64.b64decode(value,validate=True)
        if not raw or len(raw)>MAX_BYTES: raise VisionError("image size limit")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"JPEG","PNG","WEBP"} or im.width*im.height>MAX_PIXELS or getattr(im,"n_frames",1)!=1: raise VisionError("unsupported image")
            im.load()
            # Ignore embedded metadata and composite alpha over white.
            rgba=ImageOps.exif_transpose(im).convert("RGBA")
            out=Image.new("RGBA",rgba.size,"white");out.alpha_composite(rgba)
            return out.convert("RGB")
    except Exception as e: raise VisionError("invalid or oversized image") from e

def encode(im):
    buf=io.BytesIO();im.save(buf,format="PNG");return base64.b64encode(buf.getvalue()).decode()

def components(im):
    # Bright neutral background; detects dark or saturated parts only.
    im=im.copy();im.thumbnail((512,512))
    rgb=np.asarray(im,dtype=np.int16)
    fg=(rgb.min(axis=2)<180)&((rgb.max(axis=2)-rgb.min(axis=2)>35)|(rgb.mean(axis=2)<135))
    lab,count=label(fg); regions=find_objects(lab)
    sx,sy=1.,1.
    results=[]
    for i,sl in enumerate(regions):
        if sl is None: continue
        yy,xx=sl;mask=lab[sl]==i+1
        area=int(mask.sum())
        if area<25:continue
        if len(results)>=64:break
        results.append((mask,(xx.start,yy.start,xx.stop,yy.stop),rgb[sl][mask]))
    return im,results

def features(mask):
    h,w=mask.shape; a=mask.sum()
    perimeter=max(1, int((mask & ~binary_erosion(mask)).sum()))
    # Shape-only features so class does not depend on color.
    return np.array([a/(w*h),min(w,h)/max(w,h),4*math.pi*a/perimeter**2,
                     mask[0: max(1,h//4)].mean(),mask[-max(1,h//4):].mean()],dtype=float)

def mask_runs(mask):
    # Row-major alternating background/foreground RLE, begins with background.
    v=mask.ravel().astype(np.uint8); edges=np.flatnonzero(np.diff(v))+1
    lengths=np.diff(np.r_[0,edges,len(v)]).tolist()
    return ([0]+lengths if v[0] else lengths)

class ShapeModel:
    def __init__(self,path):
        raw=Path(path).read_bytes()
        self.digest=hashlib.sha256(raw).hexdigest()
        m=json.loads(raw);self.labels=m["classes"];self.mean=np.array(m["mean"]);self.scale=np.array(m["scale"])
        self.coef=np.array(m["coef"]);self.bias=np.array(m["bias"])
        self.version=m["version"]
        if self.coef.shape!=(len(self.labels),5) or self.mean.shape!=(5,) or self.scale.shape!=(5,) or np.any(self.scale<=0) or not all(np.isfinite(x).all() for x in [self.coef,self.bias,self.mean,self.scale]):raise VisionError("bad model")
    def predict(self,mask):
        z=self.coef@((features(mask)-self.mean)/self.scale)+self.bias
        p=np.exp(z-z.max());p=p/p.sum();i=int(p.argmax())
        return str(self.labels[i]),round(float(p[i]),5)

def embedding(im):
    a=np.asarray(im.resize((32,32)),dtype=float)/255
    hist=np.concatenate([np.histogram(a[:,:,c],bins=8,range=(0,1))[0] for c in range(3)]).astype(float)/1024
    spatial=np.asarray(im.resize((4,4)),dtype=float).ravel()/255
    v=np.r_[hist,spatial/4.0];return (v/max(np.linalg.norm(v),1e-9)).tolist()

def similarity(a,b):return float(np.dot(a,b))
def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);w=max(0,min(a[2],b[2])-x);h=max(0,min(a[3],b[3])-y)
    inter=w*h;area=lambda z:(z[2]-z[0])*(z[3]-z[1])
    return inter/max(1e-9,area(a)+area(b)-inter)

def analyze(im,model):
    work,regs=components(im);sx=im.width/work.width;sy=im.height/work.height
    found=[];semantic={};preview=work.copy();draw=ImageDraw.Draw(preview)
    for mask,box,pixels in regs:
        name,score=model.predict(mask)
        x1,y1,x2,y2=box
        mean=pixels.mean(axis=0).astype(int).tolist()
        semantic.setdefault(name,np.zeros((work.height,work.width),dtype=bool))[y1:y2,x1:x2] |= mask
        found.append({"label":name,"confidence":score,"bbox":[round(x1*sx),round(y1*sy),round(x2*sx),round(y2*sy)],
            "mask":{"bbox":list(box),"size":list(mask.shape),"rle":mask_runs(mask),"canvas":[work.width,work.height]},
            "mean_rgb":mean,"area_pixels_working":int(mask.sum())})
        draw.rectangle((x1,y1,x2-1,y2-1),outline="#008d7a",width=2);draw.text((x1,max(0,y1-12)),name,fill="#005e54")
    a=np.asarray(work,dtype=float)/255
    contrast=float(a.std())
    # Explicit heuristic: blank/very low contrast or excessive foreground.
    covered=sum(r["area_pixels_working"] for r in found)/(work.width*work.height)
    flags=[]
    if contrast<.035:flags.append("low_contrast")
    if covered>.70:flags.append("high_foreground_coverage")
    counts={name:sum(x["label"]==name for x in found) for name in sorted({x["label"] for x in found})}
    return {"model":"shape-baseline:"+model.version,"model_sha256":model.digest,"size":[im.width,im.height],"objects":found,
        "classification":counts,"semantic_masks":[{"label":k,"size":list(v.shape),"rle":mask_runs(v)} for k,v in sorted(semantic.items())],"anomaly":{"flags":flags,"contrast":round(contrast,4),"foreground_fraction":round(covered,4),"method":"heuristic"},
        "preview_png":encode(preview),"limitations":"Synthetic high-contrast shapes only; not a general object detector."}

def answer(question,result):
    q=question.casefold();objects=result["objects"];counts=result["classification"]
    if re.search(r"\b(how many|count|number of)\b",q):
        labels=[k for k in ("circle","rectangle","triangle") if re.search(r"\b"+re.escape(k)+r"s?\b",q)]
        if not labels and not re.search(r"\b(objects?|shapes?)\b",q):return {"answer":"Insufficient evidence for this question","evidence":[],"method":"abstain"}
        return {"answer":str(sum(counts.get(k,0) for k in labels) if labels else len(objects)),"evidence":[{"object":i,"bbox":o["bbox"]} for i,o in enumerate(objects) if not labels or o["label"] in labels],"method":"structured count"}
    if "left" in q or "right" in q:
        if re.search(r"\b(left|right) of\b",q):return {"answer":"Relative spatial questions are unsupported","evidence":[],"method":"abstain"}
        if not objects:return {"answer":"Insufficient evidence","evidence":[],"method":"abstain"}
        idx=(min if "left" in q else max)(range(len(objects)),key=lambda i:sum(objects[i]["bbox"][::2]))
        return {"answer":objects[idx]["label"],"evidence":[{"object":idx,"bbox":objects[idx]["bbox"]}],"method":"spatial extrema"}
    if "what" in q and ("object" in q or "shape" in q):
        return {"answer":", ".join(f"{v} {k}" for k,v in counts.items()) or "No baseline objects found","evidence":[{"object":i,"bbox":o["bbox"]} for i,o in enumerate(objects)],"method":"detected labels"}
    return {"answer":"Insufficient evidence for this question","evidence":[],"method":"abstain"}

def track(frames,model):
    previous={};nextid=1;out=[]
    for index,im in enumerate(frames):
        r=analyze(im,model);now={};used=set()
        for obj in r["objects"]:
            candidates=[(iou(obj["bbox"],old["bbox"]),tid) for tid,old in previous.items() if tid not in used and old["label"]==obj["label"]]
            score,tid=max(candidates,default=(0,0))
            if score<.15:tid=nextid;nextid+=1
            used.add(tid);now[tid]=obj
            obj["track_id"]=tid;obj.pop("mask",None)
            if tid in previous:
                old=previous[tid]["bbox"];new=obj["bbox"]
                obj["motion"]="moving" if abs(sum(old[::2])-sum(new[::2]))+abs(sum(old[1::2])-sum(new[1::2]))>4 else "stationary"
            else:obj["motion"]="new"
        previous=now
        out.append({"frame":index,"objects":r["objects"],"preview_png":r["preview_png"]})
    return {"frames":out,"tracks_created":nextid-1,"method":"greedy class-aware IoU; adjacent frames only"}

def ocr(im):
    # Encode validated image into a clean file; no user file paths or shell.
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"image.png";im.save(path)
        try:
            result=subprocess.run(["tesseract",str(path),"stdout","--psm","6"],capture_output=True,timeout=12,check=True)
            return result.stdout.decode("utf-8",errors="replace")[:4000]
        except (OSError,subprocess.SubprocessError) as e:raise VisionError("OCR unavailable or failed") from e
