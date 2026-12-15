"""Matched CTS policy updates. R2-C and R2-K differ only in which matched actions receive gradients."""
from pathlib import Path
import argparse
import copy
import math
import random
import shutil
import statistics as stat
import time
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'runs/vgc-bench-deps'))
import torch
from torch.nn import functional as F
from results import ROOT, digest, read, save, rows, means, preferences, full_audit, switch
from score import decode, elite, load_model

PARENT_HASH = '38deb984d48b6b14d44bb045b898bab5aa7ed9ee3d6fff238efea44c74617d72'
PARENT = ROOT.parent/'elite-gpu/cts-decision-pilot-3092-noon-3/candidate.pt'


def prepare(item):
    record, r = item
    state, actions = decode(r)
    if len(actions) != len(r['menu']):
        raise ValueError('Missing menu row')
    def tensors(x):
        c = x[:, :8].long()
        return torch.stack((c%128, c//128), -1), x[:, 8:]
    out = dict(id=record['seed'], stage=r['stage'], y=r['y'], baseline=r['baseline'], example=(
        *tensors(state), *tensors(actions), r['y'], r['selected']), size=len(actions),
        swap=[] if r['stage']=='replacement' else [i for i, p in enumerate(r['menu']) if switch(p)],
        control=preferences(r, 'control'), expanded=preferences(r, 'expanded'),
        audit=means(r,'audit') if full_audit(r) else {},
        evalpairs=preferences(r,'indices','audit') if full_audit(r) else [],
        selected=r['selected'], behavior=r['logProbability'], indices=r['indices'], soft_indices=r['expanded'], values=means(r,'fit'))
    return out


def step_data(records, arm, device):
    *inputs, target, selected = elite['collate']([r['example'] for r in records])
    pairs=[[(i,j,w) for i,j,w in rec[arm]] or [(0,0,0.)] for rec in records]
    triples = torch.nn.utils.rnn.pad_sequence([torch.tensor(q) for q in pairs], batch_first=True)
    return [t.to(device) for t in inputs], target.to(device), selected.to(device), triples.to(device)


def loss_for(policy, ref, triples, normalize=True):
    winner,loser=triples[:,:,:2].long().unbind(-1)
    weights=triples[:,:,2]
    delta = (policy.gather(1,winner)-policy.gather(1,loser)
             -ref.gather(1,winner)+ref.gather(1,loser))
    if normalize:
        # A position gets one vote even when it offers many correlated action pairs.
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(.1)
    return (weights*F.softplus(-delta)).sum()/weights.sum().clamp_min(1)


def distribution(policy,ref,mask):
    safe = policy.masked_fill(~mask,-1e9).float().log_softmax(-1)
    base = ref.masked_fill(~mask,-1e9).float().softmax(-1)
    kl=F.kl_div(safe,base,reduction='batchmean')
    entropy=-(safe.exp()*safe).sum(-1).mean()
    return kl,entropy


def clipped(policy,selected,behavior,adv):
    logp=policy.float().log_softmax(-1).gather(1,selected[:,None]).squeeze(1)
    ratio=(logp-behavior).clamp(-15,15).exp()
    return -torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()


def ordered(data,batch,seed):
    indices=list(range(len(data)))
    rng=random.Random(seed)
    rng.shuffle(indices)
    indices.sort(key=lambda i:data[i]['size']//48)
    blocks=[indices[k:k+batch] for k in range(0,len(indices),batch)]
    rng.shuffle(blocks)
    return [[data[i] for i in block] for block in blocks]


@torch.inference_mode()
def evaluate(model, anchor, data, batch, device):
    model.eval()
    totals={}
    def add(key,x):
        totals.setdefault(key,[]).append(x)
    for group in ordered(data,batch,937):
        inputs,y,sel,triples=step_data(group,'evalpairs',device)
        v,pol=model(*inputs)
        _,base=anchor(*inputs)
        logs=pol.log_softmax(1)
        p=logs.exp()
        logloss=F.binary_cross_entropy_with_logits(v,y,reduction='none')
        brier=(v.sigmoid()-y).square()
        kl_each=F.kl_div(logs.masked_fill(~inputs[-1],-1e9),base.softmax(-1),reduction='none').sum(1)
        ent=-(p*logs.masked_fill(~inputs[-1],0)).sum(1)
        delta=(pol-base).masked_fill(~inputs[-1],0)
        for rec,prob,diff,vals in zip(group,p.tolist(),delta.tolist(),torch.stack([logloss,brier,kl_each,ent],1).tolist()):
            stage=rec['stage']
            for name,val in zip(('logLoss','brier','anchorKL','entropy'),vals):
                add(name,val);add(stage+'/'+name,val)
            if rec['swap']:
                add('switchMass',sum(prob[i] for i in rec['swap']))
            elif stage!='replacement':
                add('noSwitch/Brier',vals[1])
                add('noSwitch/anchorKL',vals[2])
            if not rec['audit']:
                continue
            q=rec['audit']
            denom=sum(prob[i] for i in q)
            if denom>0:
                expected=sum(q[i]*prob[i] for i in q)/denom
                add('restrictedExpected',expected)
                add(('available' if rec['swap'] else 'replacement' if stage=='replacement' else 'noSwitch')+'/restrictedExpected',expected)
            add('evaluatedMass',denom)
            if rec['evalpairs']:
                pairs=rec['evalpairs']
                add('preferenceLoss',sum(w*math.log1p(math.exp(max(-80,min(80,diff[j]-diff[i]))))
                                           for i,j,w in pairs)/sum(w for _,_,w in pairs))
                add('preferenceAccuracy',stat.fmean(1 if prob[i]>prob[j] else .5 if prob[i]==prob[j] else 0 for i,j,w in pairs))
                better={i for i,j,w in pairs if j==rec['selected']}
                if better:
                    add('betterMass',sum(prob[i] for i in better))
                if rec['swap']:
                    sg=[prob[i]-prob[j] for i,j,w in pairs if (i in rec['swap']) != (j in rec['swap'])]
                    if sg:add('pairedSwitchMargin',stat.fmean(sg))
                    changes=[i for i in q if i in rec['swap']]
                    stays=[i for i in q if i not in rec['swap']]
                    if changes and stays:
                        c,s=max(changes,key=q.get),max(stays,key=q.get)
                        preferred={(i,j) for i,j,w in pairs}
                        if (c,s) in preferred:
                            add('beneficialSwitch/mass',prob[c])
                            add('beneficialSwitch/missed',int(prob[c]<=prob[s]))
                        if (s,c) in preferred:
                            add('costlySwitch/mass',prob[c])
                            add('costlySwitch/preferred',int(prob[c]>prob[s]))
    return {k:dict(n=len(v),mean=stat.fmean(v)) for k,v in totals.items()}


def train(args):
    device='cuda'
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if digest(PARENT)!=PARENT_HASH:
        raise ValueError('Initial model changed')
    run=ROOT/args.id
    run.mkdir(exist_ok=True)
    if (run/'complete.json').exists():
        raise FileExistsError('Refusing to overwrite trained models')
    files = [Path(__file__),Path(__file__).with_name('score.py'),Path(__file__).with_name('results.py'),
             Path('tools/cts_ppo.py'),Path('tools/train-elite.py')]
    (run/'source').mkdir(exist_ok=True)
    for path in files:
        dest=run/'source'/path.name
        if not dest.exists():
            shutil.copyfile(path,dest)
        if digest(dest)!=digest(path):
            raise ValueError('Source changed on resume')
    config=dict(version='cts2-rank/2',args=vars(args),parent=PARENT_HASH,torch=str(torch.__version__),
                inputs=[digest(ROOT/d/'complete.json') for d in (args.train,args.val)],
                sources={p.name:digest(p) for p in files})
    if (run/'manifest.json').exists() and read(run/'manifest.json')!=config:
        raise ValueError('Incompatible resume')
    save(run/'manifest.json',config)
    start=time.monotonic()
    def report(phase,done,finished=False):
        status=dict(label=args.id,phase=phase,unit='epoker',done=done,total=len(args.arms)*args.epochs,
                    updated=time.time(),seconds=time.monotonic()-start,finished=finished)
        save(run/'status.json',status)
    report('Läser och verifierar beslutslägen',0)
    trainrows=[prepare(item) for item in rows(ROOT/args.train)]
    validation=[prepare(item) for item in rows(ROOT/args.val)]
    if {r['id'] for r in trainrows}&{r['id'] for r in validation}:
        raise ValueError('Leaked match')
    if not any(r['audit'] for r in validation):
        raise ValueError('Missing independent validation')
    anchor=load_model(PARENT,device).requires_grad_(False)
    before=evaluate(anchor,anchor,validation,args.batch,device)
    info={'parent':before,'count':len(trainrows),'held':len(validation),'manifest':digest(run/'manifest.json')}
    for arm_i,arm in enumerate(args.arms):
        torch.manual_seed(args.seed)
        net=copy.deepcopy(anchor).requires_grad_(True)
        opt=torch.optim.AdamW(net.parameters(),lr=args.lr,fused=True)
        informative=sum(bool(r['control' if arm=='control' else 'expanded']) for r in trainrows)
        if not informative:raise ValueError('No informative preference pairs')
        out=run/f'{arm}.pt'
        logs=[]
        rate=0.25
        if out.exists():
            saved=torch.load(out,map_location='cpu',weights_only=True)
            if saved['hparams']!=config or saved['arm']!=arm:raise ValueError('Resume mismatch')
            net.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            logs=saved['logs']
            if len(logs)!=saved['epoch']:raise ValueError('Missing metrics')
            save(run/f'{arm}-log.json',logs)
        for epoch in range(len(logs),args.epochs):
            report('Uppdaterar '+arm,arm_i*args.epochs+epoch)
            net.train()
            begin=time.monotonic()
            stats=[]
            klweight=args.kl*(1-epoch/(2*args.epochs))
            for batch in ordered(trainrows,args.batch,args.seed+epoch):
                inputs,y,sel,triples=step_data(batch,'control' if arm=='control' else 'expanded',device)
                with torch.no_grad():_,base=anchor(*inputs)
                opt.zero_grad(set_to_none=True)
                # Extreme anchor logits magnify bfloat16 rounding. Both sides
                # of a relative preference must be computed in the same precision.
                v,pol=net(*inputs)
                value=F.binary_cross_entropy_with_logits(v.float(),y)
                kl,entropy=distribution(pol,base,inputs[-1])
                policy=loss_for(pol.float(),base.float(),triples)
                if arm=='value':policy=pol.new_zeros(())
                if arm=='advantage':
                    w=torch.tensor([math.exp((rec['y']-rec['baseline'])/.5) for rec in batch],device=device)
                    policy=(w/w.mean()*F.cross_entropy(pol.float(),sel,reduction='none')).mean()
                if arm=='clipped':
                    logged=torch.tensor([rec['behavior'] for rec in batch],device=device)
                    advantage=torch.tensor([rec['y']-rec['baseline'] for rec in batch],device=device)
                    if (base.log_softmax(1).gather(1,sel[:,None])[:,0]-logged).abs().max().item()>.01:
                        raise ValueError('Behavior policy mismatch')
                    policy=clipped(pol,sel,logged,advantage)
                if arm=='soft':
                    targets=torch.zeros(pol.shape,dtype=torch.float)
                    for i,rec in enumerate(batch):
                        vals=torch.tensor([rec['values'][k] for k in rec['soft_indices']])
                        targets[i,rec['soft_indices']]=(vals/.25).softmax(0)
                    policy=-(targets.to(device)*pol.float().log_softmax(1).masked_fill(~inputs[-1],0)).sum(1).mean()
                loss=value+rate*(policy+klweight*kl)
                if epoch==0 and not stats and abs(kl.detach().item())>1e-4:
                    raise ValueError('Identical starting weights disagree before training')
                if not torch.isfinite(loss) or kl.detach().item()>2:
                    raise ValueError('Unstable update')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                stats.append(torch.stack([t.detach().float() for t in (loss,value,policy,kl,entropy,norm)]))
            metrics=dict(zip(('loss','value','policy','kl','entropy','gradientNorm'),torch.stack(stats).mean(0).tolist()))
            metrics.update(epoch=epoch+1,steps=len(stats),seconds=time.monotonic()-begin,klWeight=klweight)
            metrics['held']=evaluate(net,anchor,validation,args.batch,device)
            if metrics['held']['anchorKL']['mean']>.6:raise ValueError('KL limit exceeded')
            logs.append(metrics)
            save(run/f'{arm}-log.json',logs)
            elite['save_checkpoint'](out,dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,
                 modelConfig={},schema=elite['SCHEMA'],modelVersion=elite['CTS_VERSION'],hparams=config,arm=arm,logs=logs))
            print(arm,epoch+1,metrics['kl'],metrics['held'].get('betterMass'),flush=True)
            if (run/'STOP').exists():
                report('Pausad',arm_i*args.epochs+epoch+1)
                save(run/'status.json',{**read(run/'status.json'),'paused':True})
                return
        restored=load_model(out,device)
        if not all(torch.equal(x,y) for x,y in zip(net.parameters(),restored.parameters())):
            raise ValueError('Round trip failed')
        info[arm]=dict(hash=digest(out),file=str(out),informative=informative,metrics=logs[-1])
    save(run/'complete.json',info)
    report('Träning och modellkontroll klara',len(args.arms)*args.epochs,True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('train')
    p.add_argument('val')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--kl',type=float,default=.5)
    p.add_argument('--arms',nargs='+',choices=['control','expanded','advantage','soft','value','clipped'],default=['control','expanded'])
    args=p.parse_args()
    if not args.id.replace('-','').replace('_','').isalnum():raise ValueError('Invalid ID')
    directory=ROOT/args.id
    directory.mkdir(exist_ok=True)
    lock=directory/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        train(args)
    finally:
        lock.unlink(missing_ok=True)
