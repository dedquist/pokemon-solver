"""Decompose distribution error on held player observations.

All splits apply to the same legal joint distribution. Factor order is
explicit. This measures agreement with the teacher, not action quality.
"""
import argparse
from pathlib import Path
import shutil
import time
from network import torch,np,load_net
from student_data import Records,device_data
from results import ROOT,read,verified,digest,save


def segment_mass(p,keys):
    """Sum p at every position with the same discrete key, within its menu."""
    code,idx=torch.sort(keys,dim=1,stable=True)
    offsets=torch.zeros_like(code)
    offsets[:,1:]=code[:,1:].ne(code[:,:-1]).long().cumsum(1)
    group=torch.zeros_like(offsets).scatter_(1,idx,offsets)
    return torch.zeros_like(p).scatter_add_(1,group,p).gather(1,group)


def estimate(tokens,links,teacher,logits):
    p=teacher.double()
    p=p/p.sum(1,keepdim=True)
    q=logits.double().softmax(-1)
    if not (p.isfinite().all() and q.isfinite().all() and (p[~logits.isfinite()]==0).all()):
        raise ValueError('Bad legal menu')
    _,a,target,kind,loc,mega,_,_=links.long().unflatten(-1,(2,8)).unbind(-1)
    if a.max()>=1024 or loc.max()>5 or kind.max()>4:raise ValueError('Out of range')
    option=kind*1024+a
    aimed=option*6+loc
    full=aimed*2+mega
    join=lambda key:key[...,0]*65536+key[...,1]
    def loss(k):
        x,y=(segment_mass(t,k) for t in (p,q)) if k is not None else (p,q)
        return (p*(x.clamp_min(1.e-100).log()-y.clamp_min(1.e-100).log())).sum(1)
    kl=loss(None)
    by_kind=loss(join(kind))
    by_action=loss(join(option))
    by_target=loss(join(aimed))
    if (loss(join(full))-kl).abs().max()>.00001:raise ValueError('Token collision on joint choices')
    top=p.argmax(1)
    chosen=q.argmax(1)
    def at(k,which):
        return k.gather(1,which[:,None]).squeeze(1)
    def agree(key):return at(key,top)==at(key,chosen)
    # The public token, if present, says whether an addressed slot has fainted.
    faint=tokens[:,:,14].gather(1,target.flatten(1)).reshape_as(target).ne(0)
    vacant=(((loc>=3)&(target.eq(0)|faint))&(kind==1)).any(-1)
    voluntary=kind.eq(2).any(-1)
    switch=voluntary.any(-1)
    own_swap=at(voluntary,chosen)
    ref_swap=at(voluntary,top)
    return dict(kl=kl,whichKind=by_kind,whichAction=by_action-by_kind,whichTarget=by_target-by_action,
      whichMechanic=kl-by_target,left=loss(full[...,0]),right=loss(full[...,1]),
      agreement=top.eq(chosen),kind=agree(join(kind)),action=agree(join(option)),target=agree(join(aimed)),
      leftTop=agree(full[...,0]),rightTop=agree(full[...,1]),
      teacherPeak=at(p,top),teacherAtChosen=at(p,chosen),learnerPeak=at(q,chosen),learnerAtBest=at(q,top),
      offeredEmpty=vacant.any(1),selectedEmpty=at(vacant,chosen),teacherEmpty=at(vacant,top),
      switch=switch,studentSwitch=own_swap,teacherSwitch=ref_swap,
      missedSwitch=ref_swap&~own_swap,additionalSwitch=own_swap&~ref_swap)


def summary(measures,which):
    if not which.any():return dict(n=0)
    mean={k:float(v[which].mean()) for k,v in measures.items()}
    return dict(n=int(which.sum()),**mean)


@torch.inference_mode()
def score(name,data,args):
    directory=ROOT/name
    end=read(directory/'complete.json')
    verified(directory/'manifest.json',end['manifest'])
    if digest(directory/'model.pt')!=end['hash'] or end.get('correction'):raise ValueError('Missing standalone model')
    net,vocab,_=load_net(directory/'model.pt',args.device)
    if data.vocab!=vocab:raise ValueError('Wrong features')
    chunks=[];phases=[]
    for batch in data.batches(args.batch):
        x,(p,*_)=device_data(batch,args.device)
        z=net(*x)[0]
        m=estimate(x[0],x[1],p,z)
        chunks.append(torch.stack(list(m.values()),1).cpu().numpy())
        phases.extend(r['phase'] for r in batch)
    measures=dict(zip(m,np.vstack(chunks).T))
    labels=np.array(phases)
    all_rows=np.ones(len(labels),dtype=bool)
    moves=labels!='replacement'
    return dict(hash=end['hash'],all=summary(measures,all_rows),moves=summary(measures,moves),
      phases={k:summary(measures,labels==k) for k in sorted(set(phases))},
      voluntary=summary(measures,moves&(measures['switch']==1)),
      vacant=summary(measures,moves&(measures['offeredEmpty']==1)),
      decisive=summary(measures,measures['teacherPeak']>=.75))


def main(args):
    torch.set_num_threads(2)
    if not all(s.replace('-','').isalnum() for s in [args.id,*args.models,args.val]):raise ValueError('Invalid ID')
    output=ROOT/args.id
    output.mkdir()
    folder=output/'source'
    folder.mkdir()
    sources={}
    for file in ['distribution_audit.py','network.py','student_data.py','results.py']:
        src=Path(__file__).with_name(file)
        shutil.copyfile(src,folder/file)
        sources[file]=digest(src)
    start=time.monotonic()
    data=Records([args.val],{'validation'},29371)
    contract=dict(args=vars(args),files=sources,validation=digest(ROOT/args.val/'complete.json'),
                  models={k:digest(ROOT/k/'complete.json') for k in args.models},version='joint-kl/1')
    save(output/'manifest.json',contract)
    result={}
    for name in args.models:
        result[name]=score(name,data,args)
        print(name, *(round(result[name]['all'][k],4) for k in
            ['kl','whichKind','whichAction','whichTarget','whichMechanic','agreement']),flush=True)
    save(output/'complete.json',dict(manifest=digest(output/'manifest.json'),models=result,
            games=len(data.games),rows=len(data),seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('models',nargs='+')
    p.add_argument('--val',default='C5b-data-held2')
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    main(p.parse_args())
