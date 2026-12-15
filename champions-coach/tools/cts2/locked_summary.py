"""Recheck the sealed CTS design and summarize paired scores without exposing teams."""
import argparse
from collections import Counter
import json
from pathlib import Path
import math
from statistics import NormalDist
from arena_report import analyze,bootstrap,np
from results import ROOT,verified,digest,read,save


def roster_jackknife(scores,groups):
    """Descriptive leave-one-team-out uncertainty on a panel, not an iid ladder."""
    ids=sorted({i for g in groups for i in g})
    if len(ids)<4 or len(groups)!=len(scores):raise ValueError('Missing fixed roster')
    z=np.asarray(scores)
    keep=np.array([[i not in pair for pair in groups] for i in ids])
    if not keep.any(1).all():raise ValueError('Too few team clusters')
    means=keep.astype(float)@z/keep.sum(1)
    se=math.sqrt(float((len(ids)-1)/len(ids)*np.sum((means-means.mean())**2)))
    delta=NormalDist().inv_cdf(.975)*se
    return dict(rosters=len(ids),mean=float(z.mean()),lo=float(means.min()),hi=float(means.max()),
                se=se,ci=[float(z.mean()-delta),float(z.mean()+delta)])


def locked(name):
    folder=ROOT/name
    fingerprint=read(folder/'fingerprint.json')['sha256']
    reg=verified(folder/'lock.json',fingerprint)
    if reg['name']!=name or reg['version']!='cts-locked-series/1':raise ValueError('Wrong design')
    if digest(ROOT/(name+'.md'))!=reg['notes']:raise ValueError('Changed analysis plan')
    by_job={}
    for job,required in reg['jobs'].items():
        run=ROOT/job
        final=read(run/'complete.json')
        manifest=verified(run/'manifest.json',final['manifest'])
        cfg=manifest['config']
        if (cfg!=required['cfg'] or manifest.get('contract')!=fingerprint or
            cfg['contract']!=name or digest(ROOT/(job+'-config.json'))!=required['configHash'] or
            manifest['limit']!=reg['limit'] or manifest['sheets']!=reg['sheets'] or
            manifest['schedule']!=required['schedule'] or not cfg['legDraws'] or
            not all(cfg[k] for k in ('retry','projection','client','guard')) or
            {k:v['hash'] for k,v in manifest['frozen'].items()}!=required['models']):
            raise ValueError('Broken commitment for '+job)
        for file in ('arena_report.py','results.py','locked_summary.py'):
            if digest(Path(__file__).with_name(file))!=reg['files']['tools/cts2/'+file]:
                raise ValueError('Changed statistics source '+file)
        for path,h in manifest['source']['hashes'].items():
            if path in reg['files'] and reg['files'][path]!=h:raise ValueError('Different source '+path)
        plan=ROOT/cfg['plan']
        if digest(plan/'schedule-index.json')!=required['index']:raise ValueError('Changed schedule registration')
        cluster=plan/(cfg['split']+'.clusters.json')
        if (digest(cluster) if cluster.exists() else None)!=required['clusters']:raise ValueError('Changed clusters')
        report=analyze(run,write=False)
        if report!=read(run/'report.json'):raise ValueError('Recomputed report differs for '+job)
        details=collect(run,report,cfg,final,plan,required)
        by_job[job]=dict(hash=digest(run/'report.json'),attempted=report['attempted'],allComplete=report['allComplete'],
                         opponent=cfg['opponent']['name'],side=cfg['split'],**details)
    save(folder/'audit.json',dict(series=fingerprint,jobs=by_job,code=digest(Path(__file__))))
    return by_job


def collect(run,report,cfg,final,plan,required):
    n=len(report['scores'])
    points=[]
    for part in final['parts']:
        for row in verified(run/'parts'/part['file'],part['hash'])['rows']:
            points.append([[float(g['score']) if g['score'] is not None else np.nan for g in games] for games in row['games']])
    raw=np.array(points,dtype=np.float64)
    alpha=.05/cfg.get('multiplicity',1)
    schedule=verified(plan/(cfg['split']+'.json'),required['schedule'])[cfg['offset']:cfg['offset']+cfg['count']]
    def pair_ids(row):
        return tuple(json.dumps(t,sort_keys=True,separators=(',',':')) for t in row['teams'])
    groups=[pair_ids(row) for row in schedule] if cfg['split']=='rosters' else None
    def describe(arr):
        valid=np.isfinite(arr).all(axis=1)
        if not valid.any():return dict(complete=0)
        pairs=arr[valid].mean(1)
        e=bootstrap(pairs)
        if alpha!=.05:e['adjusted']=bootstrap(pairs,alpha=alpha)
        if groups:e['teamSensitivity']=roster_jackknife(pairs,[x for x,v in zip(groups,valid) if v])
        return e
    entries=[]
    for i,r in enumerate(report['scores']):
        score=describe(raw[:,i])
        if score['complete'] and abs(score['score']-r['estimate']['score'])>1e-12:raise ValueError('Score mismatch')
        timing=r['candidate']
        valid=np.isfinite(raw[:,i]).all(axis=1)
        full=raw[valid,i].flatten()
        counts=Counter(full)
        entries.append(dict(label=r['name'],score=score,wins=counts[1.],draws=counts[.5],losses=counts[0.],
            failures=r['failures'],allAttemptsBounds=r['allAttemptsBounds'],complete=int(valid.sum()),
            p95=timing['p95'],maximum=timing['max'],late=timing['late'],rejections=sum(timing['refusals'].values()),
            recovered=timing['recovered'],modes=timing['modes'],opponentLate=r['opponent']['late']))
    effects=[]
    for i,j in [cfg['primary'],*cfg.get('displayAlso',[])]:
        delta=describe(raw[:,i]-raw[:,j])
        if delta['complete']:
            reference=next(x for x in report['differences'] if set(x['indices'])=={i,j})
            sign=1 if reference['indices']==[i,j] else -1
            if abs(delta['score']-sign*reference['estimate']['score'])>1e-12:raise ValueError('Paired difference mismatch')
        effects.append(dict(indices=[i,j],difference=delta))
    return dict(scores=entries,effects=effects)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('id')
    args=parser.parse_args()
    for title,job in locked(args.id).items():
        print(title,job['allComplete'],'/',job['attempted'])
        for row in job['scores']:
            e=row['score']
            if e['complete']:
                print(row['label'],e['complete'],*[round(100*t,3) for t in (e['score'],*e.get('adjusted',e)['ci'])])
        for item in job['effects']:
            e=item['difference']
            if e['complete']:
                print(item['indices'],e['complete'],*[round(100*t,3) for t in (e['score'],*e.get('adjusted',e)['ci'])])
