"""Optional local model profiles. No downloads on request; trusted artifacts only."""
import os
from pathlib import Path
import numpy as np
from .vision import VisionError
class DeepModels:
    def __init__(self):
        self.yolo=self.sam=self.clip=self.vlm=None
        # Explicit local paths, never user-provided paths or URLs.
        def local(env):
            p=os.getenv(env)
            if p and not Path(p).exists():raise ValueError(f"{env} path missing")
            return p
        y=local("VISION_YOLO_WEIGHTS");s=local("VISION_SAM_WEIGHTS")
        if y or s:
            from ultralytics import YOLO,SAM
            if y:self.yolo=YOLO(y)
            if s:self.sam=SAM(s)
        c=local("VISION_CLIP_DIR");v=local("VISION_VLM_DIR")
        if c:
            from transformers import CLIPModel,CLIPProcessor
            self.clip=(CLIPModel.from_pretrained(c,local_files_only=True).eval(),CLIPProcessor.from_pretrained(c,local_files_only=True))
        if v:
            from transformers import AutoProcessor,AutoModelForImageTextToText
            self.vlm=(AutoModelForImageTextToText.from_pretrained(v,local_files_only=True,trust_remote_code=False).eval(),AutoProcessor.from_pretrained(v,local_files_only=True,trust_remote_code=False))
    def capabilities(self):return {x:getattr(self,x) is not None for x in ("yolo","sam","clip","vlm")}
    def detect(self,im):
        if self.yolo is None:raise VisionError("YOLO not configured")
        r=self.yolo.predict(im,verbose=False,conf=.25,max_det=50,imgsz=640)[0]
        return [{"label":str(r.names[int(c)]),"confidence":float(p),"bbox":[float(x) for x in b]} for b,c,p in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist())]
    def segment(self,im,boxes):
        if self.sam is None:raise VisionError("SAM not configured")
        if not boxes:return []
        from .vision import mask_runs
        r=self.sam.predict(im,bboxes=boxes,verbose=False)[0]
        if r.masks is None:return []
        output=[]
        from PIL import Image
        for m in r.masks.data.cpu().numpy()[:50]:
            z=Image.fromarray((m>0.5).astype("uint8"));z.thumbnail((256,256));a=np.asarray(z,dtype=bool)
            output.append({"size":list(a.shape),"rle":mask_runs(a)})
        return output
    def embed(self,im):
        if self.clip is None:raise VisionError("CLIP not configured")
        import torch
        model,processor=self.clip
        with torch.inference_mode():
            v=model.get_image_features(**processor(images=im,return_tensors="pt"))
            if not isinstance(v,torch.Tensor):v=v.pooler_output
            z=v[0].detach().cpu().numpy().astype(float)
            return (z/max(np.linalg.norm(z),1e-9)).tolist()
    def ask(self,im,question):
        if self.vlm is None:raise VisionError("VLM not configured")
        import torch
        model,processor=self.vlm
        # Compatible checkpoints must implement image+text processor and generate.
        inputs=processor(images=im,text=question,return_tensors="pt")
        with torch.inference_mode():ids=model.generate(**inputs,max_new_tokens=128)
        if not getattr(model.config,"is_encoder_decoder",False) and "input_ids" in inputs:
            ids=ids[:,inputs["input_ids"].shape[1]:]
        return processor.batch_decode(ids,skip_special_tokens=True)[0][:4000]
