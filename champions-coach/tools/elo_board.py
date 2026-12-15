"""Read the committed blocks once. No game histories leave this module."""
from pathlib import Path
import json,time,threading,hashlib
import numpy as np

def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def fit(w,s):
    # Newton solve on the connected comparison graph. Tiny ridge for separated early results.
    m=len(s)
    x=np.zeros(m)
    ridge=.01
    for _ in range(35):
        p=1/(1+np.exp(np.clip(x[None,:]-x[:,None],-40,40)))
        h=w*p*(1-p)
        dx=np.linalg.solve(np.diag(h.sum(1)+ridge)-h,s-(w*p).sum(1)-ridge*x)
        x+=dx/max(1,np.max(abs(dx)))
        if np.max(abs(dx))<1e-8:break
    return 1000+(x-x.mean())*400/np.log(10)

class Board:
    def __init__(self,root):
        self.root=root
        self.snapshot=None
        self.cache={}
    def read_blocks(self,run):
        cfg=read(run/'manifest.json')['config']
        size=cfg['roundSize']
        m=len(cfg['arms'])
        path=run/'checkpoint.json'
        if not path.exists():return
        done=read(path)['attempted']
        report=self.root/cfg['contract']/'ranking.json'
        guests=sorted(self.root.glob('Elo-*/elo.json'))
        key=(run.name,done,report.stat().st_mtime_ns if report.exists() else None,
             [f.stat().st_mtime_ns for f in guests])
        if self.snapshot and self.snapshot['_key']==key:return
        w=np.zeros((m,m))
        s=np.zeros(m)
        history=[]
        n=0
        for f in sorted((run/'parts').glob('*.json')):
            if n>=done:break
            if f not in self.cache:
                data=read(f)
                groups=[]
                assert data['offset']==n
                for item in data['rows']:
                    values=[]
                    for (i,j),legs in zip(item['fixtures'],item['games'],strict=True):
                        if len(legs)!=2 or any(g['score'] is None for g in legs):break
                        values.append((i,j,sum(g['score'] for g in legs)/2))
                    groups.append(values if len(values)==m//2 else [])
                self.cache[f]=(groups,int(f.stat().st_mtime))
            groups,stamp=self.cache[f]
            for group in groups:
                n+=1
                for i,j,z in group:
                    w[i,j]+=1;w[j,i]+=1;s[i]+=z;s[j]+=1-z
                if n%size==0 and n>=size*4:
                    history.append(dict(round=n//size,time=stamp,elo=fit(w,s).round(2).tolist()))
        if n!=done or not history:return
        final=None
        if report.is_file() and (run/'complete.json').exists():
            doc=read(report)
            if doc['series']==read(run/'manifest.json')['contract'] and doc['completeHash']==sha(run/'complete.json'):
                final={a['name']:a for a in doc['rows']}
        rows=[]
        for i,a in enumerate(cfg['arms']):
            name=a['name']
            total=int(w[i].sum())
            info=final[name] if final else {}
            rating=info.get('elo',history[-1]['elo'][i])
            if final:history[-1]['elo'][i]=round(rating,2)
            trained=self.root/name/'complete.json'
            rows.append(dict(name=name,index=i,elo=rating,ci=info.get('ci'),n=total,
                time=int(trained.stat().st_mtime) if a['kind']=='context' and trained.exists() else None,
                score=info.get('score',s[i]/max(total,1)),opponents=int((w[i]>0).sum())))
        if final:
            for f in guests:
                g=read(f)
                if g['anchor']==sha(report) and g['name'] not in final and g['opponents']==m:
                    rows.append(dict(name=g['name'],index=None,elo=g['elo'],ci=g['ci'],n=g['n'],
                        time=g['time'],score=g['score'],opponents=m))
        self.snapshot=dict(_key=key,id=run.name,final=bool(final),history=history,
            rows=sorted(rows,key=lambda a:-a['elo']),planned=m-1)
    def watch(self):
        while True:
            try:
                run=self.root/'Round01'
                if (run/'manifest.json').exists():self.read_blocks(run)
            except Exception as exc:print('Elo update:',type(exc).__name__,str(exc)[:150],flush=True)
            time.sleep(15)
    def start(self):
        threading.Thread(target=self.watch,daemon=True).start()
        return self
