import sqlite3,json,time,uuid
from contextlib import contextmanager
import numpy as np
class Store:
    def __init__(self,path):
        self.path=path
        with self.conn() as c:c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS gallery(tenant TEXT,id TEXT,embedding TEXT,profile TEXT,PRIMARY KEY(tenant,id));
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY,tenant TEXT,actor TEXT,action TEXT,outcome TEXT,ms REAL,ts REAL);
        CREATE INDEX IF NOT EXISTS event_tenant ON events(tenant,ts);
        CREATE TABLE IF NOT EXISTS limits(principal TEXT PRIMARY KEY,window INT,count INT);
        """)
    @contextmanager
    def conn(self):
        c=sqlite3.connect(self.path,timeout=8);c.row_factory=sqlite3.Row
        try:yield c;c.commit()
        except BaseException:c.rollback();raise
        finally:c.close()
    def rate(self,p,limit):
        w=int(time.time()//60)
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE");c.execute("INSERT INTO limits VALUES(?,?,1) ON CONFLICT(principal) DO UPDATE SET count=CASE WHEN window=excluded.window THEN count+1 ELSE 1 END,window=excluded.window",(p,w))
            return c.execute("SELECT count FROM limits WHERE principal=?",(p,)).fetchone()[0]<=limit
    def add(self,tenant,id,v,profile):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            exists=c.execute("SELECT 1 FROM gallery WHERE tenant=? AND id=?",(tenant,id)).fetchone()
            if not exists and c.execute("SELECT count(*) FROM gallery WHERE tenant=?",(tenant,)).fetchone()[0]>=1000:raise ValueError("gallery quota")
            c.execute("INSERT INTO gallery VALUES(?,?,?,?) ON CONFLICT(tenant,id) DO UPDATE SET embedding=excluded.embedding,profile=excluded.profile",(tenant,id,json.dumps(v),profile))
    def search(self,tenant,v,profile,k):
        with self.conn() as c:
            rows=c.execute("SELECT id,embedding FROM gallery WHERE tenant=? AND profile=?",(tenant,profile)).fetchall()
        return sorted([{"id":r["id"],"similarity":round(float(np.dot(v,json.loads(r["embedding"]))),6)} for r in rows],key=lambda r:(-r["similarity"],r["id"]))[:k]
    def delete(self,tenant,id):
        with self.conn() as c:return bool(c.execute("DELETE FROM gallery WHERE tenant=? AND id=?",(tenant,id)).rowcount)
    def audit(self,tenant,actor,action,outcome,ms):
        with self.conn() as c:c.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",(str(uuid.uuid4()),tenant,actor,action,outcome,ms,time.time()))
    def events(self,tenant):
        with self.conn() as c:return [dict(r) for r in c.execute("SELECT id,actor,action,outcome,ms,ts FROM events WHERE tenant=? ORDER BY ts DESC LIMIT 100",(tenant,))]
