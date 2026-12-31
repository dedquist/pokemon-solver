"""Rate a fresh CTS context checkpoint against the fixed Round01 panel."""
from pathlib import Path
import sys,json,hashlib,subprocess,re
import numpy as np
ROOT=Path('runs/cts2')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def estimate(scores,ratings):
    # Each row contains all opponents played on one independent mirrored seed.
    x=np.asarray(scores,float)
    if x.ndim!=2 or len(x)<32 or len(ratings)!=x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Need at least 32 complete seed blocks')
    values=x.mean(1)
    if x.min()<0 or x.max()>1 or not 0<values.mean()<1:raise ValueError('Unbounded Elo')
    def solve(s):
        lo=np.full_like(s,-5000.,dtype=float)
        hi=np.full_like(s,7000.,dtype=float)
        for _ in range(42):
            mid=(lo+hi)/2
            expected=(1/(1+10**((ratings-mid[:,None])/400))).mean(1)
            lo=np.where(expected<s,mid,lo)
            hi=np.where(expected>=s,mid,hi)
        return (lo+hi)/2
    means=np.random.default_rng(692301).choice(values,(10000,len(values))).mean(1)
    low,high=np.quantile(means,[.025,.975])
    if not 0<low<=high<1:raise ValueError('Unbounded interval')
    rating,l,h=solve(np.array([values.mean(),low,high]))
    return dict(elo=rating,ci=[l,h],score=values.mean(),seeds=len(x),n=x.size,opponents=x.shape[1])

def run(name,bun):
    if not re.fullmatch('[a-zA-Z0-9_-]{1,48}',name):raise ValueError('Invalid name')
    import torch
    table=ROOT/'Lock-Round01/ranking.json'
    stats=read(table)
    manifest=read(ROOT/'Round01/manifest.json')
    cfg=manifest['config']
    assert sha(ROOT/'Round01/complete.json')==stats['completeHash'] and manifest['contract']==stats['series']
    panel={a['name']:a for a in stats['rows']}
    assert len(panel)==len(cfg['arms']) and name not in panel
    model=ROOT/name/'model.pt'
    code=sha(model)
    if code!=read(model.parent/'complete.json')['hash'] or code in {a['hash'] for a in panel.values()}:
        raise ValueError('Unverified or duplicate model')
    ck=torch.load(model,map_location='cpu',weights_only=True)
    ref=torch.load(ROOT/'S27-Search/model.pt',map_location='cpu',weights_only=True)
    assert not ck.get('correction') and ck['vocabHash']==ref['vocabHash'] and ck['config']['history']==24
    candidate=dict(next(a for a in cfg['arms'] if a['name']=='S27-Search'),name=name,display=name,file=model.as_posix(),hash=code)
    bring=read(model.parent/'manifest.json').get('eloPreview')
    if bring:
        if not re.fullmatch('P[a-zA-Z0-9_-]+',bring):raise ValueError('Invalid preview ID')
        path=ROOT/bring/'model.pt'
        digest=sha(path)
        if digest!=read(path.parent/'complete.json')['hash']:raise ValueError('Invalid preview')
        candidate['bring']=dict(name=bring,file=path.as_posix(),hash=digest)
    job='Elo-'+name
    lock='Lock-'+job
    path=ROOT/job
    conf=ROOT/(job+'-config.json')
    def call(script,*args):subprocess.run([bun,'run','tools/cts2/'+script+'.ts',*args],check=True)
    if not conf.exists():
        plan=next(name for name in ('Rank13','Rank10','Rank09','Rank08','Rank05','Rank04','Rank03','Rank02','Rank01') if (ROOT/name/'schedule-index.json').exists())
        used=set()
        for f in ROOT.glob('*/manifest.json'):
            c=read(f).get('config') or {}
            if isinstance(c,dict) and c.get('plan')==plan and c.get('split')=='replication':
                used.update(range(c['offset'],c['offset']+c['count']))
        total=len(read(ROOT/plan/'replication.json'))
        offset=next(i for i in range(0,total-63,64) if used.isdisjoint(range(i,i+64)))
        test=dict(cfg,id=job,plan=plan,split='replication',offset=offset,count=64,opponent=candidate,contract=lock,
                  primary=[0,1],purpose='Fixed Elo panel vs '+name)
        del test['roundSize']
        with conf.open('x',encoding='utf8') as fp:json.dump(test,fp)
        (ROOT/(lock+'.md')).write_text('Fixed panel '+sha(table)+'; all 64 mirrored blocks. Resample complete seeds. No promotion.',encoding='ascii')
    test=read(conf)
    assert test['arms']==cfg['arms'] and test['opponent']==candidate and test['count']==64
    assert sha(table) in (ROOT/(lock+'.md')).read_text()
    if not (ROOT/lock).exists():call('contract','create',lock,sys.executable,job)
    if not (path/'complete.json').exists():call('arena',sys.executable,str(conf))
    call('contract','verify',lock,sys.executable)
    end=read(path/'complete.json')
    assert end['manifest']==sha(path/'manifest.json') and read(path/'manifest.json')['config']==test
    rows=[]
    for part in end['parts']:
        f=path/'parts'/part['file']
        assert sha(f)==part['hash']
        for r in read(f)['rows']:
            if any(g['score'] is None for legs in r['games'] for g in legs):continue
            rows.append([1-sum(g['score'] for g in legs)/2 for legs in r['games']])
    if len(rows)!=64:raise ValueError('Incomplete series, rating withheld')
    result=estimate(rows,np.array([panel[a['name']]['elo'] for a in cfg['arms']]))
    result.update(name=name,hash=code,anchor=sha(table),time=int((path/'complete.json').stat().st_mtime))
    out=path/'elo.json'
    tmp=path/'elo.tmp'
    tmp.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    tmp.replace(out)
    print(result)
if __name__=='__main__':run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'bun')
