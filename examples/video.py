"""Approved local video file -> bounded frame sampling, no network URLs."""
import argparse,subprocess,tempfile,json
from pathlib import Path
from PIL import Image
from visioniq.vision import ShapeModel,track
def frames(path):
    path=Path(path).resolve()
    if not path.is_file() or path.suffix.lower() not in {".mp4",".mov",".avi",".mkv"} or path.stat().st_size>50_000_000:raise ValueError("approved local video <=50 MB required")
    with tempfile.TemporaryDirectory() as tmp:
        pattern=str(Path(tmp)/"frame-%03d.png")
        subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-protocol_whitelist","file,pipe","-threads","1","-i",str(path),"-an","-vf","fps=2,scale=512:512:force_original_aspect_ratio=decrease","-frames:v","12","-threads","1",pattern],timeout=25,check=True,capture_output=True)
        out=[]
        for p in sorted(Path(tmp).glob("frame-*.png")):
            with Image.open(p) as im:out.append(im.convert("RGB"))
        if not out:raise ValueError("no frames")
        return out
def main():
    p=argparse.ArgumentParser();p.add_argument("video");p.add_argument("--output",default="video-results.json");a=p.parse_args()
    r=track(frames(a.video),ShapeModel("models/shape-v1.json"))
    for f in r["frames"]:f.pop("preview_png",None)
    Path(a.output).write_text(json.dumps(r,indent=2))
if __name__=="__main__":main()
