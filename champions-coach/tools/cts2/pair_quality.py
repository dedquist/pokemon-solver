"""Frozen-model diagnostics on independently replayed Showdown alternatives.
Do not treat results under the old rollout policies as wins for the current model.
"""
import argparse
from pathlib import Path
import shutil
import time
from collections import Counter
from network import torch,np,load_net,QualityPolicy
from results import ROOT,digest,verified,read,save
from student_metrics import interval
from pair_update import records,grouped,inputs
from quality import evaluate


def rank(row,q,prob):
    # The independent seed block is never used to generate or prune an action.
    checks=row['checks']
    idx=sorted(checks)
    if len(idx)<2:return None
    outcome=np.array([checks[i] for i in idx])
    score=prob[idx]
    mass=score.sum()
    if not mass>0:raise ValueError('Missing probability on tested alternatives')
    top=idx[int(np.argmax(score))]
    playable=max(checks.values())-min(checks.values())
    result=dict(selectedScore=float(checks[top]),testedMass=float(mass),
                fullMenuTopCovered=float(int(np.argmax(prob)) in idx),
                conditionalScore=float(outcome@score/mass),
                regret=float(max(checks.values())-checks[top]),
                range=float(playable))
    original=row['selected']
    fit=row['values']
    if original in fit:
        useful=[i for i,v in fit.items() if v>fit[original]]
        if useful:result['betterMass']=float(prob[useful].sum())
    if q is not None:
        best=idx[int(np.argmax(q[idx]))]
        result['valueRankScore']=float(checks[best])
        ordered=[(i,j) for i in idx for j in idx if checks[i]>checks[j]]
        if ordered:
            result['orderAgreement']=float(np.mean([1 if q[i]>q[j] else .5 if q[i]==q[j] else 0 for i,j in ordered]))
    return result


@torch.inference_mode()
def evaluate_model(net,items,args):
    all_rows={}
    phase=Counter()
    for data in grouped(items,96,453216):
        x=inputs(data,args.device)
        if isinstance(net,QualityPolicy):
            p,_,v,q,_=evaluate(net.actor,net.quality,net.temperature,x)
            raw=p+net.beta*(q.sigmoid()-v.sigmoid()[:,None])
            val=q.cpu().numpy()
        else:
            raw=net(*x)[0]
            val=None
        probs=raw.softmax(-1).cpu().numpy()
        for i,r in enumerate(data):
            if r['key'] in all_rows:raise ValueError('Duplicate source game')
            stats=rank(r,val[i] if val is not None else None,probs[i])
            if not stats:continue
            all_rows[r['key']]=stats
            phase[r['phase']]+=1
    return all_rows,dict(phase)


def main(args):
    torch.set_num_threads(2)
    if not all(n.replace('-','').isalnum() for n in [args.id,args.data,*args.models]):raise ValueError('Invalid id')
    run=ROOT/args.id
    run.mkdir()
    folder=run/'source'
    folder.mkdir()
    files={}
    for f in ('pair_quality.py','pair_update.py','network.py','quality.py','results.py','student_metrics.py','train_pairs.py'):
        p=Path(__file__).with_name(f)
        shutil.copyfile(p,folder/f)
        files[f]=digest(p)
    spec=dict(data=digest(ROOT/args.data/'complete.json'),models={},args=vars(args),files=files)
    for n in args.models:
        d=ROOT/n
        end=read(d/'complete.json')
        verified(d/'manifest.json',end['manifest'])
        if end['hash']!=digest(d/'model.pt') or end.get('correction'):raise ValueError('Different model')
        spec['models'][n]=end['hash']
    save(run/'manifest.json',spec)
    start=time.monotonic()
    parent={}
    summary={}
    items=None
    for name in args.models:
        model,vocab,temp=load_net(ROOT/name/'model.pt',args.device)
        if items is None:
            code=vocab
            items=records(args.data,'validation',vocab)
        if code!=vocab:raise ValueError('Inconsistent dictionary')
        result,phases=evaluate_model(model,items,args)
        if not result:raise ValueError('No independent audit')
        if not parent:parent=result
        if result.keys()!=parent.keys():raise ValueError('Different games')
        metrics={}
        delta={}
        for k in sorted({k for r in result.values() for k in r}):
            metrics[k]=interval([r[k] for r in result.values() if k in r])
            differences=[r[k]-parent[s][k] for s,r in result.items() if k in r and k in parent[s]]
            if differences:delta[k]=interval(differences)
        summary[name]=dict(metrics=metrics,vsFirst=delta,phases=phases)
        print(name,len(result),*[str(k)+' '+str(round(metrics[k]['mean'],5)) for k in
            ['orderAgreement','valueRankScore','selectedScore','conditionalScore','betterMass'] if k in metrics],
            'topDelta',delta['selectedScore']['ci'],flush=True)
    save(run/'complete.json',dict(manifest=digest(run/'manifest.json'),models=summary,seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('data')
    p.add_argument('models',nargs='+')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
