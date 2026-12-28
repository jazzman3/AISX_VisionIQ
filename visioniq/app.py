import os,re,json,hashlib,hmac,time,threading
from pathlib import Path
from fastapi import FastAPI,Depends,HTTPException,Request
from fastapi.responses import JSONResponse,HTMLResponse,Response
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel,ConfigDict,Field
from .vision import *
from .store import Store
from .adapters import DeepModels
from .workflow import run
ID=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
SCOPES={"infer","gallery","audit","deep"}
class Strict(BaseModel):model_config=ConfigDict(extra="forbid")
class Img(Strict):image:str=Field(min_length=1,max_length=4_000_000)
class Ask(Img):question:str=Field(min_length=1,max_length=500);engine:str=Field(default="baseline",pattern="^(baseline|vlm)$")
class Search(Img):top_k:int=Field(default=5,ge=1,le=20);profile:str=Field(default="baseline",pattern="^(baseline|clip)$")
class Gallery(Img):id:str=Field(pattern=ID);profile:str=Field(default="baseline",pattern="^(baseline|clip)$")
class Sequence(Strict):frames:list[str]=Field(min_length=1,max_length=12)
class Deep(Img):segment:bool=False
class BodyLimit:
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":return await self.app(scope,receive,send)
        b=bytearray()
        while True:
            m=await receive()
            if m["type"]=="http.disconnect":return
            b.extend(m.get("body",b""))
            if len(b)>8_000_000:return await JSONResponse({"detail":"body limit"},413)(scope,receive,send)
            if not m.get("more_body"):break
        async def replay():
            nonlocal b
            if b is not None:
                v=bytes(b);b=None;return {"type":"http.request","body":v,"more_body":False}
            return await receive()
        await self.app(scope,replay,send)
def load_principals(raw):
    p=json.loads(raw); seen=set()
    if not isinstance(p,list) or not p:raise ValueError("principals required")
    for x in p:
        if not re.fullmatch(ID,x["tenant"]) or not re.fullmatch(ID,x["actor"]) or not set(x["scopes"])<=SCOPES or not re.fullmatch("[a-f0-9]{64}",x["sha256"]) or x["sha256"] in seen:raise ValueError("invalid principal")
        seen.add(x["sha256"])
    return p
def create_app(store=None,principals=None,model=None,deep=None,rate=0):
    store=store or Store(os.getenv("VISION_DB","visioniq.db"))
    principals=principals or load_principals(os.environ["VISION_PRINCIPALS"])
    model=model or ShapeModel(os.getenv("VISION_MODEL","models/shape-v1.json"))
    if os.getenv("VISION_MODEL_SHA256") and not hmac.compare_digest(model.digest,os.environ["VISION_MODEL_SHA256"]):raise ValueError("model digest mismatch")
    deep=deep or DeepModels();limit=rate or int(os.getenv("VISION_RATE","60"))
    slots=threading.BoundedSemaphore(int(os.getenv("VISION_CONCURRENCY","2")));deep_lock=threading.Lock()
    app=FastAPI(title="AISX VisionIQ",version="1.0.0",docs_url=None,redoc_url=None,openapi_url=None);app.add_middleware(BodyLimit)
    @app.middleware("http")
    async def headers(req,call_next):
        r=await call_next(req);r.headers["Cache-Control"]="no-store";r.headers["X-Content-Type-Options"]="nosniff";r.headers["Content-Security-Policy"]="default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'";return r
    @app.exception_handler(RequestValidationError)
    async def invalid(req,exc):return JSONResponse({"detail":"invalid request"},422)
    @app.exception_handler(Exception)
    async def err(req,exc):return JSONResponse({"detail":"service unavailable"},503)
    def auth(req:Request):
        v=req.headers.get("Authorization","")
        if not v.startswith("Bearer ") or len(v)>1024:raise HTTPException(401,"authentication required")
        d=hashlib.sha256(v[7:].encode()).hexdigest();p=next((x for x in principals if hmac.compare_digest(x["sha256"],d)),None)
        if p is None:raise HTTPException(401,"invalid credential")
        if not store.rate(d,limit):raise HTTPException(429,"rate limit")
        return p
    def execute(p,scope,action,fn):
        if scope not in p["scopes"]:store.audit(p["tenant"],p["actor"],action,"denied",0);raise HTTPException(403,"denied")
        if not slots.acquire(blocking=False):raise HTTPException(429,"busy")
        t=time.perf_counter()
        try:
            result=fn();store.audit(p["tenant"],p["actor"],action,"ok",(time.perf_counter()-t)*1000);return result
        except HTTPException:
            store.audit(p["tenant"],p["actor"],action,"denied",(time.perf_counter()-t)*1000);raise
        except (VisionError,ValueError):
            store.audit(p["tenant"],p["actor"],action,"rejected",(time.perf_counter()-t)*1000);raise HTTPException(422,"invalid input or unavailable capability")
        except Exception:
            store.audit(p["tenant"],p["actor"],action,"error",(time.perf_counter()-t)*1000);raise HTTPException(503,"operation failed")
        finally:slots.release()
    def vector(im,profile,p):
        if profile=="baseline":return embedding(im)
        if "deep" not in p["scopes"]:raise HTTPException(403,"deep scope required")
        with deep_lock:return deep.embed(im)
    @app.get("/health")
    def health():return {"status":"alive"}
    @app.get("/ready")
    def ready():
        with store.conn() as c:c.execute("SELECT 1")
        return {"status":"ready","model":model.version,"deep":deep.capabilities()}
    @app.post("/v1/analyze")
    def inspection(body:Img,p=Depends(auth)):return execute(p,"infer","analyze",lambda:analyze(decode(body.image),model))
    @app.post("/v1/ask")
    def ask(body:Ask,p=Depends(auth)):
        def op():
            im=decode(body.image)
            if body.engine=="vlm":
                with deep_lock:s=deep.ask(im,body.question)
                return {"answer":s,"method":"unverified VLM","human_review_required":True}
            return answer(body.question,analyze(im,model))
        return execute(p,"deep" if body.engine=="vlm" else "infer","ask",op)
    @app.post("/v1/workflow")
    def workflow(body:Ask,p=Depends(auth)):
        if body.engine!="baseline":raise HTTPException(422,"baseline workflow only")
        return execute(p,"infer","workflow",lambda:run(decode(body.image),model,body.question,lambda v:store.search(p["tenant"],v,"baseline",3),os.getenv("VISION_LANGGRAPH")=="1"))
    @app.post("/v1/track")
    def sequence(body:Sequence,p=Depends(auth)):
        def op():
            frames=[decode(x) for x in body.frames]
            if sum(x.width*x.height for x in frames)>12_000_000:raise VisionError("sequence pixel limit")
            if any(x.size!=frames[0].size for x in frames):raise VisionError("frame size mismatch")
            return track(frames,model)
        return execute(p,"infer","track",op)
    @app.post("/v1/ocr")
    def read_text(body:Img,p=Depends(auth)):return execute(p,"infer","ocr",lambda:{"text":ocr(decode(body.image)),"human_review_required":True})
    @app.post("/v1/deep")
    def advanced(body:Deep,p=Depends(auth)):
        def op():
            im=decode(body.image)
            with deep_lock:
                objects=deep.detect(im);masks=deep.segment(im,[o["bbox"] for o in objects]) if body.segment else []
            return {"objects":objects,"masks":masks,"human_review_required":True}
        return execute(p,"deep","deep",op)
    @app.put("/v1/gallery")
    def put(body:Gallery,p=Depends(auth)):
        def op():
            if body.profile=="clip" and "deep" not in p["scopes"]:raise HTTPException(403,"deep scope required")
            store.add(p["tenant"],body.id,vector(decode(body.image),body.profile,p),body.profile);return {"id":body.id}
        return execute(p,"gallery","gallery_write",op)
    @app.post("/v1/search")
    def search(body:Search,p=Depends(auth)):
        def op():
            if body.profile=="clip" and "deep" not in p["scopes"]:raise HTTPException(403,"deep scope required")
            return {"matches":store.search(p["tenant"],vector(decode(body.image),body.profile,p),body.profile,body.top_k)}
        return execute(p,"infer","gallery_search",op)
    @app.delete("/v1/gallery/{id}")
    def delete(id:str,p=Depends(auth)):
        if not re.fullmatch(ID,id):raise HTTPException(422,"invalid ID")
        return execute(p,"gallery","gallery_delete",lambda:{"deleted":store.delete(p["tenant"],id)})
    @app.get("/v1/audit")
    def audit(p=Depends(auth)):return execute(p,"audit","audit_read",lambda:{"events":store.events(p["tenant"])})
    @app.get("/")
    def ui():return HTMLResponse(Path(__file__).with_name("index.html").read_text())
    @app.get("/console.js")
    def js():return Response(Path(__file__).with_name("console.js").read_text(),media_type="application/javascript")
    @app.get("/console.css")
    def css():return Response(Path(__file__).with_name("console.css").read_text(),media_type="text/css")
    return app
