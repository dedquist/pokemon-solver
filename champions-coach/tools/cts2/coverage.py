"""Coverage, grouped uncertainty and inclusion diagnostics for matched decision experiments."""
from collections import Counter,defaultdict
import re
from results import ROOT,read,verified,digest,rows,switch,save,full_audit,means,preferences
from arena_report import bootstrap
import sys


def features(move):
    tokens=move.split()
    if tokens[0]!='move':return (move,0,False)
    return (' '.join(tokens[:2]),int(next((v for v in tokens[2:] if re.fullmatch(r'-?\d+',v)),'0')),'mega' in tokens)


def classes(cmd,played):
    actions=[features(slot) for slot in cmd.split(', ')]
    original=[features(slot) for slot in played.split(', ')]
    types=set()
    if switch(cmd):types.add('switch')
    if any(w[2] for w in actions):types.add('mega')
    if actions[0][1]>0 and actions[0][1]==actions[1][1]:types.add('doubleTarget')
    if any(w[1]<0 for w in actions):types.add('allyTarget')
    if any(a[0]==b[0] and a[1]!=b[1] for a,b in zip(actions,original)):types.add('retarget')
    d=[x!=y for x,y in zip(actions,original)]
    if all(d):types.add('both')
    elif any(d):types.add('left' if d[0] else 'right')
    return types


def analyze(name):
    run=ROOT/name
    meta=read(run/'complete.json')
    phases=defaultdict(Counter)
    labels=defaultdict(Counter)
    sizes=Counter()
    small=Counter()
    turns=Counter()
    failures=Counter()
    sources=Counter()
    audits=defaultdict(list)
    for part in meta['parts']:
        for rec in verified(run/'parts'/part['file'],part['hash'])['rows']:
            sources[rec['source']+'/'+rec['planned']]+=1
            for reason,n in rec['stats']['aborts'].items():failures[reason]+=n
            if 'reason' in rec:failures['source/'+rec['reason']]+=1
    for rec,r in rows(run):
        stage=r['stage']
        p=phases[stage]
        p['rows']+=1
        p['planned']+=int(stage==r['planned'])
        p['auditComplete']+=int(full_audit(r))
        p['menu']+=len(r['menu'])
        p['selected']+=len(r['indices'])
        sizes['1-8' if len(r['menu'])<=8 else '9-48' if len(r['menu'])<=48 else '49-128' if len(r['menu'])<=128 else '129+']+=1
        small[min(3,r['replies'][0]['menu'])]+=1
        turns[r['turn']]+=1
        played=r['menu'][r['selected']]
        tags=[classes(c,played) for c in r['menu']]
        for arm in ('control','expanded'):
            p[arm+'Usable']+=int(bool(preferences(r,arm)))
            p[arm+'Evaluated']+=len(r[arm])
        for kind in set.union(*tags):
            if kind=='switch' and stage=='replacement':continue
            cnt=labels[kind]
            cnt['possible']+=1
            cnt['played']+=kind in tags[r['selected']]
            for arm in ('control','expanded'):
                cnt[arm]+=any(kind in tags[i] for i in r[arm])
        if not full_audit(r):continue
        fit,test=means(r,'fit'),means(r,'audit')
        best={arm:max(r[arm],key=fit.get) for arm in ('control','expanded')}
        d=test[best['expanded']]-test[best['control']]
        audits['phase/'+stage].append(d)
        audits['refined' if len(r['fit']['seeds'])>4 else 'initial'].append(d)
        audits['changed' if r['changed']>=0 else 'unchanged'].append(d)
    value=dict(dataset=digest(run/'complete.json'),phases=phases,opponentMenuCappedAt3=small,coverage=labels,
        menuSizes=sizes,turns=turns,discarded=failures,attempts=sources,expandedVsControl={k:bootstrap(v) for k,v in audits.items()})
    save(run/'coverage.json',value)
    print(name,labels['switch'],small,failures)
    return value


if __name__=='__main__':
    for job in sys.argv[1:]:analyze(job)
