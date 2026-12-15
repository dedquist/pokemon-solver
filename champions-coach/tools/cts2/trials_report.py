"""Independent paired rollout audit. Aggregate at the source-game level."""
from pathlib import Path
from collections import Counter,defaultdict
import math
import sys
import shutil
import statistics
from results import ROOT,read,verified,digest,save
from arena_report import np,bootstrap


def validate_trials(d,config):
    ids=d['menus']['indices']
    control=d['menus']['control']
    proposed=d['menus']['proposed']
    if (len(control)!=len(proposed) or not 1<len(control)<=4 or set(control+proposed)!=set(ids) or
        len(set(control))!=len(control) or len(set(proposed))!=len(proposed) or d['played']!=control[0] or
        control[0]!=proposed[0] or len(ids) not in (len(control),len(control)+1)):
        raise ValueError('Unmatched proposals')
    if len(d['commands'])!=len(d['p']) or d['p'][d['played']]!=d['playedProbability'] or not d['playedProbability']>0:
        raise ValueError('Wrong source policy')
    if len(d['opponents'])!=len(config['rivals']) or [x['name'] for x in d['opponents']]!=config['rivals']:
        raise ValueError('Rival mismatch')
    if len(d['fit']) not in {config['repeats'],config['repeats']+config['extra']} or len(d['audit']) not in {0,config['check']}:
        raise ValueError('Different seed count')
    seen=set()
    for trial in d['fit']+d['audit']:
        if trial['seed'] in seen:raise ValueError('Reused comparison seed')
        seen.add(trial['seed'])
        n=len(d['other'])
        for o,weights in zip(d['opponents'],trial['weights'],strict=True):
            if n<=3:
                if [w['index'] for w in weights]!=(list(range(n)) or [-1]) or [w['weight'] for w in weights]!=(o['p'] or [1]):
                    raise ValueError('Small menu not fully enumerated')
            elif len(weights)!=1 or weights[0]['weight']!=1 or not 0<=weights[0]['index']<n:
                raise ValueError('Wrong sampled reply')
            if abs(sum(w['weight'] for w in weights)-1)>1.e-6:raise ValueError('Non-normalized replies')
        if len(trial['cells'])!=len(ids):raise ValueError('Missing choice')
        for groups,recorded in zip(trial['cells'],trial['scores'],strict=True):
            total=0.;missing=False
            for values,weights in zip(groups,trial['weights'],strict=True):
                for v,w in zip(values,weights,strict=True):
                    if v is None:missing=True
                    elif v in (0.,.5,1.):total+=v*w['weight']
                    else:raise ValueError('Not a terminal score')
            if missing!=(recorded is None) or (not missing and abs(total/len(groups)-recorded)>1.e-7):
                raise ValueError('Unaccounted branch')


def items(folder,skip_empty=True):
    end=read(folder/'complete.json')
    spec=verified(folder/'manifest.json',end['manifest'])
    cfg=spec['config']
    if spec['version']!='cts-teacher-proposals/1':raise ValueError('Wrong input version')
    for s in spec['frozen'].values():
        if digest(Path(s['path']))!=s['hash']:raise ValueError('Changed rollout policy')
    src=ROOT/cfg['data']
    teacher=verified(src/'complete.json',spec['source'])
    parent=verified(src/'manifest.json',teacher['manifest'])
    if parent['schedule']!=spec['schedule'] or not parent['config']['teach']:raise ValueError('Mismatched teacher')
    offset=cfg['offset']+parent['config']['offset']
    plans=verified(ROOT/spec['plan']/(spec['split']+'.json'),spec['schedule'])[offset:offset+cfg['count']]
    seen=set()
    kept=0
    for part in end['parts']:
        data=verified(folder/'parts'/part['file'],part['hash'])
        if data['offset']!=len(seen):raise ValueError('Duplicate block')
        for row in data['rows']:
            p=plans[len(seen)]
            if p['seed']!=row['seed'] or p['id']!=row['id'] or p['seed'] in seen:raise ValueError('Unassigned trial')
            seen.add(p['seed'])
            if 'decision' in row:
                validate_trials(row['decision'],cfg)
                kept+=1
                yield row
            elif not row.get('reason'):raise ValueError('Missing reason')
            elif not skip_empty:yield row
    if len(seen)!=cfg['count'] or end['kept']!=kept:raise ValueError('Not the planned sample')


def means(d,name):
    if not d[name] or any(None in t['scores'] for t in d[name]):return {}
    return dict(zip(d['menus']['indices'],np.array([t['scores'] for t in d[name]]).mean(0).tolist()))


def summary(folder):
    end=read(folder/'complete.json')
    spec=verified(folder/'manifest.json',end['manifest'])
    elapsed=end['seconds']
    measures=defaultdict(list)
    phases=Counter();replies=Counter();retries=Counter()
    categories={'control':Counter(),'proposed':Counter()}
    timings=Counter()
    audit=kept=changed=incomplete=ties=0
    for rec in items(folder,False):
        stats=rec['stats']
        timings.update(stats['millis'])
        retries['retries']+=stats['retries']
        retries.update(stats['aborts'])
        d=rec.get('decision')
        if not d:continue
        kept+=1
        replies[str(len(d['other'])) if len(d['other'])<=3 else 'many']+=1
        phases[d['stage']]+=1
        menu=d['menus']
        modified=menu['control']!=menu['proposed']
        changed+=int(modified)
        for group in categories:
            labels=[d['categories'][menu['indices'].index(j)] for j in menu[group][1:]]
            for flag in ('mega','target','switch','focus'):
                categories[group][flag]+=int(any(r[flag] for r in labels))
            categories[group]['bothActors']+=int(any(r['actor']==3 for r in labels))
            categories[group]['teacherTop']+=int(menu['top'] in menu[group])
        fit=means(d,'fit')
        val=means(d,'audit')
        if not val:
            incomplete+=int(bool(d['audit']))
            continue
        audit+=1
        old=max(menu['control'],key=fit.get)
        new=max(menu['proposed'],key=fit.get)
        ties+=int(fit[new]==fit[old])
        measures['newMinusOld'].append(val[new]-val[old])
        measures['newMinusPlayed'].append(val[new]-val[d['played']])
        measures['controlMinusPlayed'].append(val[old]-val[d['played']])
        measures['observedInFit'].append(fit[new]-fit[old])
        if modified:
            measures['conditionalNewMinusOld'].append(val[new]-val[old])
            add=next(i for i in menu['proposed'] if i not in menu['control'])
            remove=next(i for i in menu['control'] if i not in menu['proposed'])
            measures['teacherProposalMinusReplaced'].append(val[add]-val[remove])
            measures['teacherProposalMinusPlayed'].append(val[add]-val[d['played']])
        if new!=old:
            measures['changedWinners'].append(val[new]-val[old])
        if fit[new]>fit[d['played']]:measures['predictedPositive'].append(val[new]-val[d['played']])
    def dist(x):
        return dict(**bootstrap(x),positive=sum(v>0 for v in x),tied=sum(v==0 for v in x),negative=sum(v<0 for v in x))
    s=dict(source=digest(folder/'complete.json'),config=spec['config'],attempts=end['done'],seconds=elapsed,kept=kept,
            usablePerHour=3600*kept/elapsed,branches=end['branches'],changed=changed,completeAudit=audit,incompleteAudit=incomplete,
            fitTies=ties,phases=phases,replies=replies,coverage=categories,rejected=end['rejected'],aborts=retries,
            summedWorkerMilliseconds=timings,estimates={k:dist(v) for k,v in measures.items() if v})
    for file in ('trials_report.py','results.py','arena_report.py'):
        path=Path(__file__).with_name(file)
        dest=folder/'source/tools/cts2'/file
        if not dest.exists():shutil.copyfile(path,dest)
        if digest(path)!=digest(dest):raise ValueError('Changed analysis')
    save(folder/'audit.json',s)
    print(folder.name,'kept',kept,'audit',audit,'changed',changed,'branches',s['branches'],'seconds',round(elapsed,2))
    for k,v in s['estimates'].items():print(k,v['complete'],*[round(100*t,3) for t in (v['score'],*v['ci'])])


if __name__=='__main__':
    for job in sys.argv[1:]:summary(ROOT/job)
