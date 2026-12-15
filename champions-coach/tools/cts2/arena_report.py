"""Paired CTS analysis. An incomplete leg never becomes a win or a draw."""
from collections import Counter,defaultdict
from pathlib import Path
import math
from statistics import NormalDist
import sys
import shutil
import time

from results import ROOT,read,verified,digest,save
sys.path.insert(0,str(ROOT.parent/'vgc-bench-deps'))
import numpy as np


def bootstrap(values,seed=323579,draws=10000,alpha=.05,clusters=None):
    if not len(values):return None
    x=np.asarray(values,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('Nonfinite results')
    rng=np.random.default_rng(seed)
    if clusters is None:
        # Exact resampling of the empirical score distribution. Scores are discrete.
        p,n=np.unique(x,return_counts=True)
        sampled=rng.multinomial(len(x),n/len(x),size=draws)
        means=(sampled*p[None,:]).sum(1)/len(x)
    else:
        _,idx=np.unique(clusters,return_inverse=True)
        p=np.bincount(idx,weights=x)
        n=np.bincount(idx)
        means=[]
        for start in range(0,draws,128):
            ids=rng.integers(len(n),size=(min(128,draws-start),len(n)))
            means.extend(p[ids].sum(1)/n[ids].sum(1))
    sd=float(x.std(ddof=1)) if len(x)>1 else None
    return dict(complete=len(x),score=float(x.mean()),ci=np.quantile(means,[alpha/2,1-alpha/2]).tolist(),
        alpha=alpha,sd=sd,clusters=len(n) if clusters is not None else None)


def estimate_n(sd,effect=.02,alpha=.05,power=.8):
    if not sd:return None
    z=NormalDist()
    return math.ceil(((z.inv_cdf(1-alpha/2)+z.inv_cdf(power))*sd/effect)**2)


def data(run):
    meta=read(run/'complete.json')
    spec=verified(run/'manifest.json',meta['manifest'])
    cfg=spec['config']
    if cfg.get('teach') or cfg['id']!=run.name or spec['sheets']!='CTS':raise ValueError('Not a matched arena')
    plan=ROOT/cfg['plan']
    if (plan/'schedule-index.json').exists():
        index=read(plan/'schedule-index.json')
        if index['splits'][cfg['split']]['hash']!=spec['schedule']:raise ValueError('Changed schedule')
    schedule=verified(plan/(cfg['split']+'.json'),spec['schedule'])
    schedule=schedule[cfg['offset']:cfg['offset']+cfg['count']]
    for name,item in spec['frozen'].items():
        if digest(Path(item['path']))!=item['hash']:raise ValueError('Changed weights '+name)
    rows=[]
    for item in meta['parts']:
        part=verified(run/'parts'/item['file'],item['hash'])
        if part['offset']!=len(rows) or not part['rows']:raise ValueError('Duplicated or missing pair')
        for row in part['rows']:
            p=schedule[len(rows)]
            if p['seed']!=row['seed'] or p['id']!=row['id']:raise ValueError('Not preassigned')
            if len(row['games'])!=len(cfg['arms']) or any(len(g)!=2 for g in row['games']):
                raise ValueError('Not mirrored')
            for g in row['games']:
                for leg in g:
                    if (leg['score'] is None)!=bool(leg.get('reason')) or leg['score'] not in (0.,.5,1.,None):
                        raise ValueError('Undocumented attrition')
            rows.append(row)
    if len(rows)!=cfg['count'] or len(set(p['seed'] for p in rows))!=len(rows):
        raise ValueError('Wrong number of pairs')
    return spec,meta,rows


def timing(measures,limit):
    times=np.array([m['ms'] for m in measures])
    decision=[m for m in measures if m['phase'] not in ('preview','replacement')]
    search=[m for m in measures if 'firstMs' in m]
    estimates=[m for m in search if 'mixedWorst' in m]
    def timing_for(mode):
        x=np.array([m['ms'] for m in measures if m['mode']==mode])
        return dict(n=len(x),p95=float(np.quantile(x,.95)),max=float(x.max()))
    first=[m['firstMs'] for m in search]
    exclusions=Counter()
    for m in search:exclusions.update(m.get('rejections',{}))
    return dict(decisions=len(times),p95=float(np.quantile(times,.95)) if len(times) else None,
        max=float(times.max()) if len(times) else None,late=int((times>=limit).sum()),
        uncertain=sum(bool(m.get('uncertain')) for m in measures),
        refusals=dict(Counter(reason for m in measures for reason in m.get('refused',[]))),
        recovered=sum(bool(m.get('recovered')) for m in measures),
        singleChecks=sum(bool(m.get('guard')) for m in measures),
        timingByMode={mode:timing_for(mode) for mode in sorted({m['mode'] for m in measures})},
        attemptedSearch=sum('rejections' in m for m in search),
        firstP95=float(np.quantile(first,.95)) if first else None,firstMax=max(first) if first else None,
        excludedHypotheses=dict(exclusions),searchSummary={k:float(np.mean([m[k] for m in estimates]))
            for k in ('initialWorst','mixedWorst','initialFixed','mixedFixed','gap','forecast') if estimates},
        modes=dict(Counter(m['mode'] for m in measures)),phases=dict(Counter(m['phase'] for m in measures)),
        fallback=dict(Counter(m['fallback'] for m in measures if m.get('fallback'))),
        voluntarySwitch=sum(m['swap'] for m in decision),available=sum(m['available'] for m in decision),
        changed=sum(bool(m.get('changed')) for m in measures),
        simulations=sum(m.get('branches',0) for m in measures))


def label(s,group):
    different=[t for t in group if t['name']==s['name']]
    title=s.get('display',s['name'])
    if len(different)>1 and not s.get('display'):
        title+=(' · max' if s['temp']==0 else ' · T'+str(s['temp']))+(' · öppn. '+s['preview'] if s['preview']!='B' else '')
    return title


def analyze(run,write=True):
    spec,meta,rows=data(run)
    cfg=spec['config']
    n=len(rows)
    names=[label(a,cfg['arms']) for a in cfg['arms']]
    opponent=cfg['opponent']
    opponent_name='openVGCengine 0.3.0 · 61000' if opponent['name']=='Open' else opponent['name']
    arms=len(names)
    scores=np.full((n,arms,2),np.nan)
    results=[]
    seed=spec['analysisSeed']
    alpha=.05/int(cfg.get('multiplicity',1))
    if not (0<alpha<=.05):raise ValueError('Invalid error budget')
    dashboard={'differences':[],'scores':[]}
    primary=cfg.get('primary')
    groups=None
    cluster=ROOT/cfg['plan']/(cfg['split']+'.clusters.json')
    if cluster.exists():
        clusters=read(cluster)
        if clusters['schedule']!=spec['schedule']:raise ValueError('Wrong cluster data')
        groups=np.array([clusters['ids'][str(row['seed'])] for row in rows])
    def stats(x,valid):
        v=x[valid]
        est=bootstrap(v,seed)
        if est is None:return None
        if alpha!=.05:est['adjusted']=bootstrap(v,seed,alpha=alpha)
        if groups is not None:est['clusterSensitivity']=bootstrap(v,seed,clusters=groups[valid])
        return est
    for i,arm in enumerate(cfg['arms']):
        failed=Counter()
        roles=Counter()
        decisions=[[],[]]
        for j,row in enumerate(rows):
            for leg,g in enumerate(row['games'][i]):
                if g['score'] is not None:scores[j,i,leg]=g['score']
                else:
                    failed[g['reason']]+=1
                    detail=g.get('detail') or {}
                    for role in detail.get('roles',[detail.get('role','unknown')]):roles[str(role)]+=1
                for k,events in enumerate(g['measures']):decisions[k].extend(events)
        pair=scores[:,i].mean(1)
        valid=np.isfinite(pair)
        est=stats(pair,valid)
        lo=float(np.nan_to_num(scores[:,i],nan=0.).mean())
        hi=float(np.nan_to_num(scores[:,i],nan=1.).mean())
        result=dict(name=names[i],policy=arm,attempted=n,failedPairs=int((~valid).sum()),failures=dict(failed),failureRoles=dict(roles),
            estimate=est,allAttemptsBounds=[lo,hi],candidate=timing(decisions[0],spec['limit']),opponent=timing(decisions[1],spec['limit']))
        if est:
            dashboard['scores'].append(dict(variant=names[i]+' · '+run.name,opponent=opponent_name,modelId=names[i],
                test=cfg['purpose'],order=10+int((run/'complete.json').stat().st_mtime)/1.e8,attempted=n,
                complete=est['complete'],score=est['score'],ci=est['ci'],temperature=arm['temp'],
                preview=(arm.get('bring') or {}).get('name',arm['preview']),split=cfg['split'],replayed=0,
                openingTemp=arm.get('previewTemp',1),late=result['candidate']['late'],p95=result['candidate']['p95']))
        results.append(result)
    pairs=[]
    comparisons=([(primary[0],primary[1])] if primary else [])+cfg.get('displayAlso',[])+[(i,j) for i in range(arms) for j in range(i)]
    covered=set()
    for i,j in comparisons:
        if i==j or not (0<=i<arms and 0<=j<arms):raise ValueError('Bad contrast')
        if frozenset([i,j]) in covered:continue
        covered.add(frozenset([i,j]))
        x=scores[:,i].mean(1)-scores[:,j].mean(1)
        valid=np.isfinite(x)
        est=stats(x,valid)
        if not est:continue
        lo=float((np.nan_to_num(scores[:,i],nan=0.)-np.nan_to_num(scores[:,j],nan=1.)).mean())
        hi=float((np.nan_to_num(scores[:,i],nan=1.)-np.nan_to_num(scores[:,j],nan=0.)).mean())
        p=dict(arm=names[i],baseline=names[j],indices=[i,j],primary=[i,j]==primary,
            a=float(scores[valid,i].mean()),b=float(scores[valid,j].mean()),estimate=est,
            expectedN2pp=estimate_n(est['sd'],alpha=alpha),wins=int((x>0).sum()),ties=int((x==0).sum()),
            losses=int((x<0).sum()),allAttemptsBounds=[lo,hi])
        pairs.append(p)
        if p['primary'] or [i,j] in cfg.get('displayAlso',[]):
            dashboard['differences'].append(dict(label=p['arm'],baseline=p['baseline'],complete=est['complete'],
                test=run.name+' · '+cfg['purpose'],opponent=opponent_name,score=est['score'],ci=est['ci']))
    common=np.isfinite(scores).all(axis=(1,2))
    if int(common.sum())!=meta['complete']:raise ValueError('Count mismatch')
    analysis=dict(version='cts2-analysis/1',manifest=meta['manifest'],input=digest(run/'complete.json'),
        code=digest(Path(__file__)),opponent=opponent,attempted=n,allComplete=int(common.sum()),commonScores=scores[common].mean((0,2)).tolist() if common.any() else [],
        sheet=spec['sheets'],format=spec['format'],limit=spec['limit'],schedule=spec['schedule'],
        countRule='only complete mirrored pairs per contrast, no replacements',modelSelection=cfg['split'],
        scores=results,differences=pairs,seconds=meta['seconds'])
    if write:
        dest=run/'source'/'tools'/'cts2'
        dest.mkdir(exist_ok=True,parents=True)
        for script in ('arena_report.py','results.py'):
            path=Path(__file__).with_name(script)
            if not (dest/script).exists():shutil.copyfile(path,dest/script)
            if digest(path)!=digest(dest/script):raise ValueError('Changed analysis code')
        save(run/'report.json',analysis)
        save(run/'dashboard.json',dashboard)
    return analysis


if __name__=='__main__':
    for job in sys.argv[1:]:
        a=analyze(ROOT/job)
        print(job,'all',a['allComplete'],'/',a['attempted'])
        for arm in a['scores']:
            e=arm['estimate']
            if e:print(arm['name'],e['complete'],*[round(100*t,3) for t in (e['score'],*e['ci'])],
                       'p95',round(arm['candidate']['p95'],1),'failures',arm['failures'])
        for p in a['differences']:
            e=p['estimate']
            print('*' if p['primary'] else '-',p['arm'],p['baseline'],e['complete'],
                  *[round(100*t,3) for t in (e['score'],*e['ci'])],'N2pp',p['expectedN2pp'])
