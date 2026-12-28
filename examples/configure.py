import argparse,os,json,hashlib,secrets
p=argparse.ArgumentParser();p.add_argument("--output",default=".env");a=p.parse_args()
token=secrets.token_urlsafe(32)
v=[dict(actor="operator",tenant="aisx",scopes=["infer","gallery","audit","deep"],sha256=hashlib.sha256(token.encode()).hexdigest())]
fd=os.open(a.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,"w") as f:f.write("VISION_PRINCIPALS="+json.dumps(v,separators=(",",":"))+"\n")
print("Store bearer token privately:",token)
