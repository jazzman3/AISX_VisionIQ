import unittest,tempfile,hashlib,json,base64,os,shutil,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from fastapi.testclient import TestClient
from visioniq.app import create_app,load_principals
from visioniq.vision import *
from visioniq.store import Store
from visioniq.adapters import DeepModels
from benchmarks.train import sample
from examples.video import frames
def principal(token,tenant="a",scopes=("infer","gallery","audit","deep")):
    return dict(actor=token,tenant=tenant,scopes=list(scopes),sha256=hashlib.sha256(token.encode()).hexdigest())
def scene(dx=0):
    im=Image.new("RGB",(128,128),(248,248,248));d=ImageDraw.Draw(im)
    d.rectangle((20+dx,20,55+dx,55),fill="navy");d.ellipse((80,70,110,100),fill="maroon")
    return im
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.store=Store(self.tmp.name+"/db.sqlite")
        self.model=ShapeModel("models/shape-v1.json");self.principals=[principal("alpha"),principal("beta","b"),principal("reader",scopes=("infer",))]
        self.client=TestClient(create_app(self.store,self.principals,self.model,DeepModels(),100),raise_server_exceptions=False)
        self.img=encode(scene())
    def tearDown(self):self.tmp.cleanup()
    def req(self,method,path,body=None,token="alpha"):
        return self.client.request(method,path,json=body,headers={"Authorization":"Bearer "+token})
    def test_health(self):self.assertEqual(self.client.get("/ready").status_code,200)
    def test_console(self):self.assertIn("Visual analysis",self.client.get("/").text)
    def test_auth(self):self.assertEqual(self.client.post("/v1/analyze",json={"image":self.img}).status_code,401)
    def test_wrong_token(self):self.assertEqual(self.req("POST","/v1/analyze",{"image":self.img},"wrong").status_code,401)
    def test_decode(self):self.assertEqual(decode(self.img).size,(128,128))
    def test_invalid_image(self):self.assertEqual(self.req("POST","/v1/analyze",{"image":"abc"}).status_code,422)
    def test_body_limit(self):self.assertEqual(self.client.post("/v1/analyze",content=b"a"*8_000_001).status_code,413)
    def test_schema(self):self.assertEqual(self.req("POST","/v1/analyze",{"image":self.img,"tenant":"b"}).status_code,422)
    def test_image_limit(self):
        im=Image.new("RGB",(2100,2100));self.assertRaises(VisionError,decode,encode(im))
    def test_analysis(self):
        r=self.req("POST","/v1/analyze",{"image":self.img});self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["classification"],{"circle":1,"rectangle":1})
    def test_masks(self):
        r=analyze(scene(),self.model)
        for o in r["objects"]:
            mm=o["mask"];self.assertEqual(sum(mm["rle"]),mm["size"][0]*mm["size"][1])
    def test_anomaly(self):self.assertIn("low_contrast",analyze(Image.new("RGB",(64,64),"white"),self.model)["anomaly"]["flags"])
    def test_question(self):
        r=self.req("POST","/v1/ask",{"image":self.img,"question":"How many circles?"});self.assertEqual(r.json()["answer"],"1")
    def test_absent_class(self):
        self.assertEqual(answer("How many triangles?",analyze(scene(),self.model))["answer"],"0")
    def test_unknown_count(self):
        self.assertEqual(answer("How many cars?",analyze(scene(),self.model))["method"],"abstain")
    def test_relative_abstain(self):
        self.assertEqual(answer("What is left of the rectangle?",analyze(scene(),self.model))["method"],"abstain")
    def test_spatial(self):self.assertEqual(answer("What is on the left?",analyze(scene(),self.model))["answer"],"rectangle")
    def test_abstain(self):self.assertEqual(answer("What year is this?",analyze(scene(),self.model))["method"],"abstain")
    def test_workflow(self):
        r=self.req("POST","/v1/workflow",{"image":self.img,"question":"How many objects?"});self.assertEqual(r.status_code,200,r.text);self.assertEqual(len(r.json()["trace"]),7)
    def test_tracking(self):
        r=self.req("POST","/v1/track",{"frames":[self.img,encode(scene(3))]});self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["tracks_created"],2)
    def test_frame_mismatch(self):self.assertEqual(self.req("POST","/v1/track",{"frames":[self.img,encode(Image.new("RGB",(64,64)))]}).status_code,422)
    def test_frame_count(self):self.assertEqual(self.req("POST","/v1/track",{"frames":[self.img]*13}).status_code,422)
    def test_gallery(self):
        self.assertEqual(self.req("PUT","/v1/gallery",{"image":self.img,"id":"a"}).status_code,200)
        r=self.req("POST","/v1/search",{"image":self.img});self.assertEqual(r.json()["matches"][0]["similarity"],1.0)
    def test_gallery_tenant(self):
        self.req("PUT","/v1/gallery",{"image":self.img,"id":"a"})
        self.assertEqual(self.req("POST","/v1/search",{"image":self.img},"beta").json()["matches"],[])
    def test_gallery_scope(self):self.assertEqual(self.req("PUT","/v1/gallery",{"image":self.img,"id":"a"},"reader").status_code,403)
    def test_delete(self):
        self.req("PUT","/v1/gallery",{"image":self.img,"id":"a"})
        self.assertFalse(self.req("DELETE","/v1/gallery/a",token="beta").json()["deleted"]);self.assertTrue(self.req("DELETE","/v1/gallery/a").json()["deleted"])
    def test_audit_tenant(self):
        self.req("POST","/v1/analyze",{"image":self.img})
        self.assertEqual(self.req("GET","/v1/audit",token="beta").json()["events"],[])
        r=self.req("GET","/v1/audit");self.assertNotIn(self.img,r.text);self.assertIn("analyze",r.text)
    def test_audit_scope(self):self.assertEqual(self.req("GET","/v1/audit",token="reader").status_code,403)
    def test_deep_disabled(self):self.assertEqual(self.req("POST","/v1/deep",{"image":self.img}).status_code,422)
    def test_deep_scope(self):self.assertEqual(self.req("POST","/v1/deep",{"image":self.img},"reader").status_code,403)
    def test_rate(self):
        c=TestClient(create_app(self.store,self.principals,self.model,DeepModels(),1));h={"Authorization":"Bearer alpha"}
        self.assertEqual(c.get("/v1/audit",headers=h).status_code,200);self.assertEqual(c.get("/v1/audit",headers=h).status_code,429)
    def test_principal_invalid(self):self.assertRaises(ValueError,load_principals,"[]")
    def test_model_manifest(self):self.assertEqual(json.loads(Path("benchmarks/results.json").read_text())["model_sha256"],self.model.digest)
    @unittest.skipUnless(shutil.which("tesseract"),"tesseract absent")
    def test_ocr(self):
        im=Image.new("RGB",(480,110),"white");d=ImageDraw.Draw(im);d.text((15,15),"VISION 123",font=ImageFont.load_default(size=55),fill="black")
        self.assertIn("VISION",ocr(im).upper())
    @unittest.skipUnless(shutil.which("ffmpeg"),"ffmpeg absent")
    def test_video(self):
        for i in range(4):scene(i).save(Path(self.tmp.name)/f"img-{i:02}.png")
        video=Path(self.tmp.name)/"clip.mp4"
        subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-framerate","2","-i",self.tmp.name+"/img-%02d.png","-c:v","libx264","-pix_fmt","yuv420p",str(video)],check=True,timeout=20)
        fs=frames(video);self.assertEqual(len(fs),4);self.assertEqual(track(fs,self.model)["tracks_created"],2)
if __name__=="__main__":unittest.main()
