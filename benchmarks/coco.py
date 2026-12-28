"""Optional actual COCO bbox evaluation from user-supplied licensed data/weights."""
import argparse,json
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from visioniq.adapters import DeepModels
def main():
    p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--images",required=True);p.add_argument("--limit",type=int,default=100);p.add_argument("--output",default="benchmarks/coco-results.json");a=p.parse_args()
    coco=COCO(a.annotations);ids=sorted(coco.getImgIds())[:a.limit];cats={v["name"]:v["id"] for v in coco.loadCats(coco.getCatIds())};model=DeepModels();out=[];root=Path(a.images).resolve()
    for i in ids:
        loc=(root/coco.loadImgs(i)[0]["file_name"]).resolve()
        if not loc.is_relative_to(root):raise ValueError("invalid file")
        with Image.open(loc) as im:
            for ob in model.detect(im.convert("RGB")):
                if ob["label"] not in cats:continue
                x,y,X,Y=ob["bbox"];out.append(dict(image_id=i,category_id=cats[ob["label"]],bbox=[x,y,X-x,Y-y],score=ob["confidence"]))
    if not out:raise RuntimeError("no predictions; inspect label matching")
    ev=COCOeval(coco,coco.loadRes(out),"bbox");ev.params.imgIds=ids;ev.evaluate();ev.accumulate();ev.summarize()
    Path(a.output).write_text(json.dumps({"images":len(ids),"image_ids":ids,"AP":float(ev.stats[0]),"AP50":float(ev.stats[1]),"AP75":float(ev.stats[2]),"note":"Subset, record dataset version and model digest separately"},indent=2))
if __name__=="__main__":main()
