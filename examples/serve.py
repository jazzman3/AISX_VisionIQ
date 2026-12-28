"""Load generated KEY=VALUE config without executing it."""
import os,pathlib,uvicorn
for line in pathlib.Path(".env").read_text().splitlines():
    if line.strip():
        k,v=line.strip().split("=",1);os.environ[k]=v
uvicorn.run("visioniq.app:create_app",factory=True,host="127.0.0.1",port=8080,access_log=False)
