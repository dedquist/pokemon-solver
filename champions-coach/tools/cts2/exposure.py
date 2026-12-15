"""Held-out response scoring. One unit per scheduled mirrored pair.
The same hypotheses and observation net are reused. Only evolution seeds
are new. This is a local restricted game, never global exploitability.
"""
import sys
import shutil
from collections import defaultdict, Counter
from pathlib import Path
from arena_report import data,bootstrap,np
from results import ROOT,save,digest


def audit(folder):
    spec,meta,rows=data(folder)
    results=[]
    for arm,policy in enumerate(spec['config']['arms']):
        plan=policy.get('search')
        if not plan or not plan.get('auditSeeds'):continue
        reason=Counter()
        values=defaultdict(list)
        count=total=0
        for row in rows:
            matches=[]
            for g in row['games'][arm]:
                if g['score'] is None:
                    reason[g['reason']]+=1
                    continue
                turns=[]
                for m in g['measures'][0]:
                    if m.get('phase') in ('preview','replacement'):continue
                    if m.get('fallback') in ('outside-window','only-choice'):continue
                    if 'firstMs' not in m:continue
                    total+=1
                    scores=m.get('responseAudit')
                    if not scores or m['mode']=='policy-reserve':
                        reason[m.get('fallback','unavailable')]+=1
                        continue
                    if set(scores)!={'greedy','neural','mixed','counter','max','sample'}:
                        raise ValueError('Missing strategy')
                    if any(len(s['replies'])!=m['hypotheses'] for s in scores.values()):
                        raise ValueError('Wrong number of simultaneous replies')
                    count+=1
                    items={strategy+'/'+label:v[label] for strategy,v in scores.items()
                           for label in ('score','loss','entropy','fixed')}
                    for rule in ('greedy','neural','max','sample','counter'):
                        for k in ('score','fixed','loss'):
                            items['mixed-minus-'+rule+'/'+k]=scores['mixed'][k]-scores[rule][k]
                    turns.append(dict(**items,support=m['support'],gap=m['gap']))
                if turns:matches.append({k:np.mean([t[k] for t in turns]) for k in turns[0]})
            if len(matches)==2:
                for k in matches[0]:values[k].append(float((matches[0][k]+matches[1][k])/2))
        summary={}
        for name,x in values.items():
            summary[name]=bootstrap(x,seed=spec['analysisSeed'],draws=5000)
        results.append(dict(policy=policy,decisions=count,eligible=total,skipped=dict(reason),
                            n=len(values['support']),estimates=summary))
    if not results:raise ValueError('No paired out-of-sample diagnostics in this arena')
    archive=folder/'source/tools/cts2/exposure.py'
    if not archive.exists():shutil.copyfile(Path(__file__),archive)
    if digest(archive)!=digest(Path(__file__)):raise ValueError('Changed audit')
    save(folder/'exposure.json',dict(run=digest(folder/'complete.json'),source=digest(archive),results=results,
         unit='both mirrored games with an audited decision',meaning='estimated one-step payoffs in the restricted game'))
    for item in results:
        print(folder.name,item['decisions'],item['eligible'],'common',item['n'],item['skipped'])
        for key in ('support','gap','greedy/score','neural/score','mixed/score','mixed-minus-greedy/score',
                    'mixed-minus-neural/score','mixed-minus-neural/fixed','mixed-minus-max/score'):
            if key in item['estimates']:
                v=item['estimates'][key]
                print(key,*[round(x,5) for x in (v['score'],*v['ci'])])


if __name__=='__main__':
    for job in sys.argv[1:]:audit(ROOT/job)
