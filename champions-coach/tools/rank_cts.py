"""Balanced mirrored CTS tournament. Read only sealed, completed round-robin runs."""
import sys
from pathlib import Path
from itertools import combinations
sys.path.insert(0,str(Path(__file__).parent/'cts2'))
from results import ROOT,read,verified,digest,save
import numpy as np

def elo(s):
    # Balanced schedule. Solve the Bradley-Terry score equations in batch.
    n=s.shape[-1]
    target=s*(n-1)+.5
    x=np.zeros_like(target)
    for _ in range(80):
        prob=1/(1+np.exp(x[...,None,:]-x[..., :,None]))
        err=target-prob.sum(-1)
        if abs(err).max()<1e-7:break
        x+=.82*err/(prob*(1-prob)).sum(-1)
        x-=x.mean(-1,keepdims=True)
    else:raise ValueError('No finite rating')
    return 1000+x*400/np.log(10)

def estimate(blocks):
    rng=np.random.default_rng(323579)
    m=len(blocks)+1
    s=np.array([b.mean(0) for b in blocks]).mean(0)
    boot=np.zeros((4000,m))
    cov=np.zeros((m,m))
    for b in blocks:
        n=len(b)
        if n<2:raise ValueError('Insufficient independent pairs')
        boot+=rng.multinomial(n,[1/n]*n,len(boot))@b/n/(m-1)
        cov+=np.cov(b.T)/n/(m-1)**2
    ratings=elo(s)
    ci=np.quantile(np.vstack([elo(x) for x in np.array_split(boot,80)]),[.025,.975],axis=0)
    i,j=np.triu_indices(m,1)
    v=cov.diagonal()
    sd=np.sqrt(np.maximum(0,v[:,None]+v[None,:]-2*cov))
    z=rng.multivariate_normal(np.zeros(m),cov,size=12000)
    maxima=[np.max(abs((a[:,i]-a[:,j])/np.maximum(sd[i,j],1e-12)),axis=1) for a in np.array_split(z,60)]
    critical=np.quantile(np.concatenate(maxima),.95)
    top=s.argmax()
    width=critical*sd[top]
    return s,ratings,ci,s[top]-s,width

def rank(job):
    run=ROOT/job
    meta=read(run/'complete.json')
    manifest=verified(run/'manifest.json',meta['manifest'])
    c=manifest['config']
    root=ROOT/c['contract']
    seal=read(root/'fingerprint.json')['sha256']
    info=verified(root/'lock.json',seal)['jobs'][job]
    assert manifest['contract']==seal and info['cfg']==c and c['id']==job
    plan=verified(ROOT/c['plan']/(c['split']+'.json'),info['schedule'])
    arms=c['arms']
    m,k=len(arms),c['roundSize']
    assert meta['attempted']==c['count']==(m-1)*k
    blocks=[[] for _ in range(m-1)]
    fixtures={}
    count=bad=0
    for part in meta['parts']:
        data=verified(run/'parts'/part['file'],part['hash'])
        assert data['offset']==count
        for row in data['rows']:
            p=plan[c['offset']+count]
            assert (p['seed'],p['id'])==(row['seed'],row['id'])
            r=count//k
            count+=1
            f=row['fixtures']
            assert sorted(sum(f,[]))==list(range(m)) and fixtures.setdefault(r,f)==f
            scores=np.full(m,np.nan)
            for (i,j),legs in zip(f,row['games'],strict=True):
                assert len(legs)==2
                if any(g['score'] is None for g in legs):
                    bad+=1
                    continue
                assert all(g['score'] in (0,.5,1) and not g.get('reason') for g in legs)
                scores[i]=sum(g['score'] for g in legs)/2
                scores[j]=1-scores[i]
            if np.isfinite(scores).all():blocks[r].append(scores)
    assert count==c['count'] and sum(map(len,blocks))==meta['complete']
    assert {tuple(sorted(pair)) for group in fixtures.values() for pair in group}==set(combinations(range(m),2))
    s,e,ci,gap,w=estimate([np.array(b) for b in blocks])
    rows=[dict(name=a['name'],job=job,index=i,kind=a['kind'],hash=info['models'][a['name']],score=s[i],
               elo=e[i],ci=ci[:,i].tolist(),gap=gap[i],gapCI=[gap[i]-w[i],gap[i]+w[i]]) for i,a in enumerate(arms)]
    rows.sort(key=lambda r:-r['elo'])
    clear=all(a['gapCI'][0]>0 for a in rows[1:])
    save(root/'ranking.json',dict(series=seal,completeHash=digest(run/'complete.json'),n=meta['complete'],
         planned=count,incompletePairs=bad,clear=clear,rows=rows))
    (root/'ranking.json.sha256').write_text(digest(root/'ranking.json'),encoding='ascii')
    print(digest(root/'ranking.json'),count,bad,clear)
    for a in rows[:8]:print(a['name'],a['elo'],a['ci'],a['gapCI'])
if __name__=='__main__':rank(sys.argv[1])
