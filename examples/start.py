import os,hashlib,secrets,json,tempfile,uvicorn
def main():
    token=secrets.token_urlsafe(32)
    os.environ["VISION_PRINCIPALS"]=json.dumps([dict(actor="demo",tenant="demo",scopes=["infer","gallery","audit","deep"],sha256=hashlib.sha256(token.encode()).hexdigest())])
    with tempfile.TemporaryDirectory() as d:
        os.environ["VISION_DB"]=d+"/demo.db"
        print("http://127.0.0.1:8080\nDemo token:",token,flush=True)
        uvicorn.run("visioniq.app:create_app",factory=True,host="127.0.0.1",port=8080,access_log=False)
if __name__=="__main__":main()
