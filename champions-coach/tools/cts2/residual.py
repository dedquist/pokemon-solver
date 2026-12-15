"""Learn a bounded correction on top of a separately frozen local policy.
The output weights alone are not a stand-alone policy. No external weights are embedded.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import math
from pathlib import Path
import shutil
import time

from network import torch,np,Config,ContextNet,load_net,MODEL,SCHEMA
from results import ROOT,read,verified,digest,save
from student_data import Records,device_data
from train_student import store

OPEN='ae68af31a3de027c82a94df0f089fbee86fcb07ffbda131785aae507a7d22566'
VERSION='cts-log-policy-correction/1'


def combine(logits,prior):
    if prior.shape!=logits.shape:raise ValueError('Action alignment failed')
    allowed=prior.gt(0)
    base=prior.clamp_min(1.e-38).log()
    # Restrict the change to observed policy support. No move-specific rules.
    bias=(logits/2.).tanh()*2.
    logp=(base+bias).masked_fill(~allowed,-torch.inf).log_softmax(-1)
    safe=logp.masked_fill(~allowed,0.)
    return logp,(prior*(base-safe)).sum(-1),-(logp.exp()*safe).sum(-1)


def measure(logits,prior,chosen,y,baseline,mode):
    logp,kl,entropy=combine(logits,prior)
    old=prior.gather(1,chosen[:,None])[:,0]
    ratio=(logp.gather(1,chosen[:,None])[:,0]-old.log()).exp()
    adv=(y-baseline).detach()
    gain=(ratio-1)*adv
    clipbenefit=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
    if mode=='clipped':
        loss=-clipbenefit
    elif mode=='returns':
        loss=-gain
    else:raise ValueError('Invalid policy correction')
    return loss,kl,entropy,gain,ratio


def evidence(batch,device):
    return torch.tensor([r['teacher'] for r in batch],dtype=torch.float32,device=device)


def lambda_targets(rows,decay):
    """Undiscounted TD(lambda) over the player's actions, not simulator ticks.

    The next value is used only to construct the return. Inference still
    consumes just the pre-action observation; no step from a rival is used.
    """
    if not 0<=decay<=1:raise ValueError('Invalid lambda')
    episodes=defaultdict(list)
    for r in rows:
        episodes[r['pair'],r.get('seat')].append(r)
    for steps in episodes.values():
        steps.sort(key=lambda r:r['step'])
        if len(set(r['step'] for r in steps))!=len(steps):raise ValueError('Repeated decision')
        target=steps[-1]['y']
        for r in reversed(steps):
            if not 0<=r['teacher']<=1 or r['y']!=steps[-1]['y']:raise ValueError('Invalid value sequence')
            r['return_target']=target
            target=decay*target+(1-decay)*r['teacher']


def predict(net,inputs):
    # The frozen state encoder provides an identical reference value.
    if not net.embed.weight.requires_grad:
        with torch.no_grad():h=net.encode(inputs[0])
    else:h=net.encode(inputs[0])
    return net.actions(h,inputs[1],inputs[0],inputs[2])


@torch.inference_mode()
def validate(net,rows,args):
    net.eval()
    totals=[]
    for batch in rows.batches(args.batch):
        x,(p,y,_,_,_,selected)=device_data(batch,args.device)
        base=evidence(batch,args.device)
        z=predict(net,x)
        loss,kl,h,gain,ratio=measure(z,p,selected,y,base,args.mode)
        lp,_,_=combine(z,p)
        changed=lp.argmax(-1)!=p.argmax(-1)
        totals.append(torch.stack([kl,h,gain,ratio,ratio.square(),changed],1).cpu().numpy())
    kl,h,gain,r,r2,changed=np.concatenate(totals).astype(np.float64).mean(0)
    return dict(kl=float(kl),entropy=float(h),meanRatio=float(r),effectiveFraction=float(r*r/r2),
                oneStepAdvantage=float(gain),changedTop=float(changed),games=len(rows.games),rows=len(rows.items))


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    run=ROOT/args.id
    if (run/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    run.mkdir(exist_ok=True)
    source=ROOT/args.parent
    path=source/'model.pt'
    parent=read(source/'complete.json')
    if digest(path)!=parent['hash']:raise ValueError('Changed parent')
    train=Records(args.train,{'teacher','train','replica'},args.seed)
    val=Records([args.val],{'validation'},args.seed)
    train.check(val)
    for name in [*args.train,args.val]:
        origin=ROOT/read(ROOT/name/'manifest.json')['source']
        cfg=read(origin/'manifest.json')
        teacher=cfg['config']['arms'][0]
        meta=read(ROOT/name/'complete.json')
        if (meta['raw']!=meta['kept'] or cfg['config'].get('both') or
            teacher['kind']!='open' or teacher.get('joint') or cfg['frozen'][teacher['name']]['hash']!=OPEN or
            teacher['temp']!=1):raise ValueError('Not on policy')
    lambda_targets(train.items,args.trace)
    net,vocab,temp=load_net(path,args.device)
    if vocab!=val.vocab:raise ValueError('Incompatible vocabulary')
    code=run/'source'
    code.mkdir(exist_ok=True)
    files={}
    for s in ['network.py','student_data.py','train_student.py','results.py','residual.py','student_metrics.py']:
        src=Path(__file__).with_name(s)
        if not (code/s).exists():shutil.copyfile(src,code/s)
        files[s]=digest(src)
        if digest(code/s)!=files[s]:raise ValueError('Source changed')
    plan=dict(version=VERSION,parent=parent['hash'],base=OPEN,training=train.manifests,validation=val.manifests,
              args=vars(args),files=files,torch=str(torch.__version__))
    if (run/'manifest.json').exists():raise FileExistsError('Use a new experiment identifier')
    save(run/'manifest.json',plan)
    torch.nn.init.zeros_(net.local[-1].weight)
    torch.nn.init.zeros_(net.local[-1].bias)
    torch.nn.init.zeros_(net.pair[-1].weight)
    torch.nn.init.zeros_(net.pair[-1].bias)
    for name,p in net.named_parameters():
        p.requires_grad_(name.startswith(('local.','pair.','slot.','kind.','location.','gimmick.')))
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=args.lr,weight_decay=.01,fused=args.device=='cuda')
    start=time.monotonic()
    steps=0
    total=math.ceil(len(train.items)/args.batch)*args.epochs
    def report(phase,finished=False):
        status=dict(label=args.id,phase=phase,unit='uppdateringar',done=steps,total=total,updated=time.time(),seconds=time.monotonic()-start,
          preview='Eget nät + fryst openVGCengine 61000',finished=finished)
        save(run/'status.json',status)
    logs=[]
    before=validate(net,val,args)
    if abs(before['kl'])>1e-5 or abs(before['meanRatio']-1)>.0001:raise ValueError('Not initialized to base policy')
    print(args.id,'base',before,flush=True)
    for epoch in range(args.epochs):
        # Preserve the frozen encoder. No dropout in either policy ratio.
        net.eval()
        stats=[]
        for i,batch in enumerate(train.batches(args.batch,epoch)):
            if not (i%64):report(f'Tränar korrigering · epok {epoch+1}')
            x,(prior,_,_,_,_,selected)=device_data(batch,args.device)
            y=torch.tensor([r['return_target'] for r in batch],dtype=torch.float32,device=args.device)
            base=evidence(batch,args.device)
            opt.zero_grad(set_to_none=True)
            z=predict(net,x)
            loss,kl,h,gain,ratio=measure(z,prior,selected,y,base,args.mode)
            objective=loss.mean()+args.kl*kl.mean()
            objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            steps+=1
            stats.append(torch.stack([t.detach() for t in (gain.mean(),kl.mean(),h.mean(),norm)]))
        values=validate(net,val,args)
        if values['kl']>.10 or values['effectiveFraction']<.70:raise ValueError('Off-policy safety bound reached')
        epoch_metrics=dict(epoch=epoch+1,statistics=torch.stack(stats).mean(0).tolist(),validation=values)
        print(args.id,epoch+1,values,flush=True)
        logs.append(epoch_metrics)
        save(run/'metrics.json',logs)
        store(run/'checkpoint.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,manifest=digest(run/'manifest.json')))
    file=run/'model.pt'
    store(file,dict(model=net.state_dict(),modelVersion=MODEL,schema=SCHEMA,config=asdict(net.config),vocabHash=vocab,
                    valueTemperature=temp,correction=VERSION,base=OPEN,manifest=digest(run/'manifest.json')))
    saved,_,_=load_net(file,args.device)
    held=validate(saved,val,args)
    if abs(held['kl']-logs[-1]['validation']['kl'])>.00001:raise ValueError('Round trip failed')
    save(run/'complete.json',dict(manifest=digest(run/'manifest.json'),file=str(file),hash=digest(file),base=OPEN,
        correction=VERSION,trainingGames=len(train.games),trainingRows=len(train.items),steps=steps,initial=before,
        validation=held,seconds=time.monotonic()-start))
    report('Korrigering tränad och kontrollerad',True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('parent')
    p.add_argument('--train',nargs='+',required=True)
    p.add_argument('--val',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--seed',type=int,default=142687)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--kl',type=float,default=.25)
    p.add_argument('--trace',type=float,default=1.)
    p.add_argument('--mode',choices=['clipped','returns'],default='clipped')
    main(p.parse_args())
