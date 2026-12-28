"""Optional stdio MCP client; uses explicit approved local image."""
import asyncio,sys,base64,os
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
async def main():
    p=Path(sys.argv[1]);data=p.read_bytes()
    if len(data)>3_000_000:raise ValueError("image limit")
    env=dict(os.environ)
    server=StdioServerParameters(command=sys.executable,args=["-m","examples.mcp_server"],env=env)
    async with stdio_client(server) as (r,w):
        async with ClientSession(r,w) as session:
            await session.initialize()
            print(await session.call_tool("visual_question",{"image_base64":base64.b64encode(data).decode(),"question":"How many objects?"}))
if __name__=="__main__":asyncio.run(main())
