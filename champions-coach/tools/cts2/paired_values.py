"""Model comparison on held trajectories. Equal game weight and shared bootstrap draws."""
import argparse
from pathlib import Path
import shutil
import time
from network import torch,np,load_net,value_logit
from student_data import Records,device_data
from student_metrics import interval,match_scores
from results import ROOT,verified,digest,read,save


@torch.inference_mode()
def measure(folder,data,batchsize,device):
    end=read(folder/'complete.json')
    verified(folder/'manifest.json',end['manifest'])
    if digest(folder/'model.pt')!=end['hash'] or end.get('correction'):raise ValueError('Not verified standalone weights')
    net,vocab,temp=load_net(folder/'model.pt',device)
    if data.vocab!=vocab:raise ValueError('Wrong observation version')
    chunks=[]
    for batch in data.batches(batchsize):
        inputs,(target,y,*_)=device_data(batch,device)
        scores,critics,_,_=net(*inputs)
        logp=scores.log_softmax(-1).masked_fill(~scores.isfinite(),0.)
        best=scores.argmax(-1)
        switch=inputs[1][:,:,[3,11]].eq(2).any(-1)
        z=value_logit(critics)
        keep=torch.tensor([r['phase']!='replacement' for r in batch],device=device)&switch.any(-1)
        kl=(target*(target.clamp_min(1e-20).log()-logp)).sum(-1)
        chunks.append(torch.stack([z,y,kl,best==target.argmax(-1),keep,(switch*target).sum(-1),
          (scores.softmax(-1)*switch).sum(-1),switch.gather(1,best[:,None])[:,0]],1).cpu().numpy())
    id_list=[r['pair'] for batch in data.batches(batchsize) for r in batch]
    games,group=np.unique(id_list,return_inverse=True)
    total=np.bincount(group)
    z,y,kl,agreement,keep,mass,predicted,choice=np.vstack(chunks).astype(np.float64).T
    if not np.all(np.isfinite(z)):raise ValueError('Invalid values')
    mean=lambda value: np.bincount(group,value)/total
    b,l=match_scores(y,z,group,1.)
    c,h=match_scores(y,z,group,temp)
    stats=dict(rawBrier=b,rawLogLoss=l,calibratedBrier=c,calibratedLogLoss=h,teacherKL=mean(kl),agreement=mean(agreement))
    if keep.any():
        w=np.bincount(group,keep)
        def eligible(x):return np.bincount(group,x*keep)[w>0]/w[w>0]
        stats.update(teacherSwitch=eligible(mass),predictedSwitch=eligible(predicted),
                     chosenSwitch=eligible(choice),absoluteSwitchError=eligible(abs(mass-predicted)))
    return stats,dict(sha256=end['hash'],manifest=end['manifest'],temperature=temp,games=len(games),
                      eligible=int(keep.sum()),decisions=len(group))


def compare(args):
    torch.set_num_threads(2)
    if not all(n.replace('-','').isalnum() for n in [args.id,args.data,*args.models]):raise ValueError('Invalid identifier')
    if len(set(args.models))<2:raise ValueError('Expected different models')
    out=ROOT/args.id
    out.mkdir()
    code={}
    (out/'source').mkdir()
    for f in ['network.py','student_data.py','student_metrics.py','results.py','paired_values.py']:
        source=Path(__file__).with_name(f)
        shutil.copyfile(source,out/'source'/f)
        code[f]=digest(source)
    data=Records([args.data],{'validation'},71117)
    manifest=dict(data=data.manifests,config=vars(args),files=code,unit='match',seed=66982)
    save(out/'manifest.json',manifest)
    t0=time.monotonic()
    summary={}
    parent={}
    for name in args.models:
        stats,meta=measure(ROOT/name,data,args.batch,args.device)
        if not parent:parent=stats
        metrics={k:interval(v) for k,v in stats.items()}
        delta={k:interval(v-parent[k]) for k,v in stats.items()}
        summary[name]=dict(metrics=metrics,vsFirst=delta,**meta)
        print(name,*[(k,round(v['mean'],5),[round(x,5) for x in delta[k]['ci']]) for k,v in metrics.items()
                     if k in ('calibratedBrier','teacherKL','agreement','predictedSwitch')],flush=True)
    save(out/'complete.json',dict(manifest=digest(out/'manifest.json'),models=summary,seconds=time.monotonic()-t0))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('data')
    p.add_argument('models',nargs='+')
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    compare(p.parse_args())
