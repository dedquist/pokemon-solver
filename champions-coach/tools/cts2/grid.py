"""Matched 2-by-2 contrasts for training data x architecture, or a response x frozen style."""
import argparse
from pathlib import Path
import shutil
from arena_report import np,data,bootstrap
from factorial import effects
from results import ROOT,read,verified,digest,save


def matrix(values,seed):
    x=effects(values,seed)
    names=['firstAtLow','firstAtHigh','secondAtLow','secondAtHigh','joint','interaction']
    raw=x.pop('effects')
    # First factor is fast-moving: (0,0), (1,0), (0,1), (1,1).
    metrics=dict(zip(names,[raw[k] for k in ('previewOld','previewNew','playOld','playNew','both','interaction')]))
    use=values[np.isfinite(values).all((1,2))].mean(2)
    for name,c in [('meanFirst',[-.5,.5,-.5,.5]),('meanSecond',[-.5,-.5,.5,.5])]:
        metrics[name]=bootstrap(use@c,seed)
    return dict(**x,effects=metrics)


def check_architecture(arms):
    if len(arms)!=4:raise ValueError('Expected four policies')
    policy=lambda a:{k:v for k,v in a.items() if k not in ('file','name','hash','display')}
    if any(policy(a)!=policy(arms[0]) for a in arms):raise ValueError('Different inference rules')
    sources=[]
    for i,arm in enumerate(arms):
        d=ROOT/arm['name']
        result=read(d/'complete.json')
        spec=verified(d/'manifest.json',result['manifest'])
        if result['hash']!=arm['hash'] or spec['config']['duels']!=bool(i%2):
            raise ValueError('Not a matched interaction ablation')
        args=dict(spec['args'])
        args.setdefault('repertoire',False)
        sources.append(args.pop('train'))
        args.pop('id')
        args.pop('duels')
        if not i:first=args
        if args!=first:raise ValueError('Unmatched training settings')
    if sources[0]!=sources[1] or sources[2]!=sources[3] or not set(sources[0])<set(sources[2]):
        raise ValueError('Expected a strict extension in the second row')
    return sources


def prepare(first,other=None):
    spec,_,rows=data(ROOT/first)
    c=spec['config']
    y=lambda records,k:[[leg['score'] for leg in r['games'][k]] for r in records]
    if other is None:
        axes=['opponentEdges','additionalData']
        sources=check_architecture(c['arms'][:4])
        arrays=[y(rows,k) for k in range(4)]
    else:
        second,_,rivals=data(ROOT/other)
        d=second['config']
        obs=lambda a:{k:v for k,v in a.items() if k not in ('display','temp')}
        common=lambda cfg:{k:v for k,v in cfg.items() if k not in ('id','purpose','opponent')}
        if (spec['schedule']!=second['schedule'] or spec['limit']!=second['limit'] or
            common(c)!=common(d) or obs(c['opponent'])!=obs(d['opponent']) or
            c['opponent']['temp']!=0 or d['opponent']['temp']!=.45 or
            [r['seed'] for r in rows]!=[r['seed'] for r in rivals]):
            raise ValueError('Changed schedule, styles, or conditions')
        axes=['responseToMaximum','softerOpponent']
        sources=[c['opponent'],d['opponent']]
        arrays=[y(rows,0),y(rows,1),y(rivals,0),y(rivals,1)]
    metrics=matrix(np.stack(arrays,axis=1).astype(float),spec['analysisSeed'])
    if other is not None:
        metrics['alternateResponse']=matrix(
            np.stack([y(rows,0),y(rows,2),y(rivals,0),y(rivals,2)],axis=1).astype(float),spec['analysisSeed'])
    return dict(axes=axes,sources=sources,**metrics)


def main(args):
    if not all(name.replace('-','').isalnum() for name in (args.id,args.job,args.other or 'ok')):
        raise ValueError('Unsafe job ID')
    output=ROOT/args.id
    output.mkdir()
    scripts={}
    for file in ('grid.py','arena_report.py','factorial.py','results.py'):
        src=Path(__file__).with_name(file)
        shutil.copyfile(src,output/file)
        scripts[file]=digest(src)
    inputs={k:digest(ROOT/k/'complete.json') for k in (args.job,args.other) if k}
    result=prepare(args.job,args.other)
    save(output/'complete.json',dict(inputs=inputs,scripts=scripts,**result))
    print(result['axes'],result['complete'],'/',result['attempted'])
    for k,item in result['effects'].items():
        print(k,*[round(100*t,3) for t in (item['score'],*item['ci'])])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('job')
    p.add_argument('other',nargs='?')
    main(p.parse_args())
