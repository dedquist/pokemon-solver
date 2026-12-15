"""Compare four pre-existing policies on precisely the same matched pairs."""
import argparse
from pathlib import Path
import shutil
from arena_report import bootstrap, data, np
from results import ROOT,read,save,digest


def effects(y,seed,groups=None):
    if y.ndim!=3 or y.shape[1:]!=(4,2) or not np.isin(y[np.isfinite(y)],[0.,.5,1.]).all():
        raise ValueError('Need four matched games per side')
    use=np.isfinite(y).all((1,2))
    if not use.any():raise ValueError('No complete matched block')
    x=y[use].mean(2)
    res={}
    for key,c in dict(previewOld=[-1,1,0,0],previewNew=[0,0,-1,1],playOld=[-1,0,1,0],playNew=[0,-1,0,1],
                     both=[-1,0,0,1],interaction=[1,-1,-1,1]).items():
        v=x@c
        e=bootstrap(v,seed)
        if groups is not None:e['clusterSensitivity']=bootstrap(v,seed,clusters=np.asarray(groups)[use])
        # Each missing leg can be any score in [0,1].
        e['allAttemptsBounds']=[float((np.where(np.isnan(y),np.asarray(c)[None,:,None]*sign>0,y).mean(2)@c).mean())
                                 for sign in (-1,1)]
        res[key]=e
    return dict(attempted=len(y),complete=int(use.sum()),means=x.mean(0).tolist(),effects=res)


def analyze(run,ids):
    spec,meta,rows=data(run)
    cfg=spec['config']
    if len(set(ids))!=4 or min(ids)<0 or max(ids)>=len(cfg['arms']):raise ValueError('Invalid policy indices')
    arms=[cfg['arms'][i] for i in ids]
    preview=lambda s:(s['preview'],s.get('previewTemp',1),s.get('bring'))
    play=lambda s:{k:v for k,v in s.items() if k not in ('preview','previewTemp','display','bring')}
    if (preview(arms[0])==preview(arms[1]) or play(arms[0])==play(arms[2]) or
        any(preview(a)!=preview(arms[i%2]) or play(a)!=play(arms[2*(i//2)]) for i,a in enumerate(arms))):
        raise ValueError('Expected a 2 by 2 preview x play design')
    y=np.array([[[leg['score'] for leg in r['games'][i]] for i in ids] for r in rows],dtype=float)
    clusters=ROOT/cfg['plan']/(cfg['split']+'.clusters.json')
    groups=None
    if clusters.exists():
        g=read(clusters)
        if g['schedule']!=spec['schedule']:raise ValueError('Incorrect clusters')
        groups=[g['ids'][str(r['seed'])] for r in rows]
    metrics=effects(y,spec['analysisSeed'],groups)
    report=dict(**metrics,arms=arms,manifest=meta['manifest'],input=digest(run/'complete.json'),
                ids=ids,code=digest(Path(__file__)),split=cfg['split'])
    dest=run/('cross-'+'-'.join(map(str,ids)))
    dest.mkdir(exist_ok=True)
    for name in ('factorial.py','arena_report.py','results.py'):
        src=Path(__file__).with_name(name)
        if not (dest/name).exists():shutil.copyfile(src,dest/name)
        if digest(dest/name)!=digest(src):raise ValueError('Source changed')
    if (dest/'report.json').exists() and read(dest/'report.json')!=report:raise ValueError('Earlier report differs')
    save(dest/'report.json',report)
    for k,item in report['effects'].items():
        print(k,item['complete'],*[round(100*z,3) for z in [item['score'],*item['ci']]])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('arms',nargs=4,type=int)
    args=p.parse_args()
    analyze(ROOT/args.run,args.arms)
