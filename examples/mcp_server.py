"""Optional stdio MCP read-only API bridge; token remains server-side."""
import os
import httpx
from mcp.server.fastmcp import FastMCP
mcp=FastMCP("AISX VisionIQ")
BASE=os.getenv("VISION_API","http://127.0.0.1:8080").rstrip("/")
TOKEN=os.environ["VISION_TOKEN"]
@mcp.tool()
def visual_question(image_base64:str,question:str)->dict:
    """Ask a bounded visual question; no writes, arbitrary URLs, or local path access."""
    with httpx.Client(timeout=25,follow_redirects=False,trust_env=False) as c:
        r=c.post(BASE+"/v1/ask",headers={"Authorization":"Bearer "+TOKEN},json={"image":image_base64,"question":question})
        r.raise_for_status();return r.json()
@mcp.tool()
def visual_inspection(image_base64:str)->dict:
    """Inspect a user-authorized image using baseline visual analysis."""
    with httpx.Client(timeout=25,follow_redirects=False,trust_env=False) as c:
        r=c.post(BASE+"/v1/analyze",headers={"Authorization":"Bearer "+TOKEN},json={"image":image_base64})
        r.raise_for_status();v=r.json();v.pop("preview_png",None)
        for obj in v["objects"]:obj.pop("mask",None)
        return v
if __name__=="__main__":mcp.run(transport="stdio")
