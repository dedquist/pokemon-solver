"""Fit a separate Q head without altering the underlying policy, features or state critic."""
import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import shutil
import time

from network import torch,np,QualityHead,QualityPolicy,load_net,value_logit,ContextNet
from results import ROOT,digest,verified,read,save
from residual import lambda_targets,OPEN
from student_data import Records,device_data
from student_metrics import interval,match_scores
from train_student import store

VERSION='cts-action-value/1'


def freeze(run,files,config):
    src=run/'source'
    src.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in files:
        p=Path(__file__).with_name(name)
        if not (src/name).exists():shutil.copyfile(p,src/name)
        hashes[name]=digest(p)
        if digest(src/name)!=hashes[name]:raise ValueError('Different training source')
    spec=dict(files=hashes,**config)
    if (run/'manifest.json').exists():
        if read(run/'manifest.json')!=spec:raise ValueError('Cannot change design on resume')
    else:save(run/'manifest.json',spec)
    return digest(run/'manifest.json')


def evaluate(actor,head,temp,inputs):
    # Gradients stop at the frozen network. Neither selected command
    # nor a subsequent observation is an argument to the quality head.
    with torch.no_grad():
        (p,critics,_,_),root,z=actor(*inputs,components=True)
        base=value_logit(critics)/temp
    v,q,penalty=head(p,base,root,z)
    return p,base,v,q,penalty


@torch.inference_mode()
def validate(actor,head,temp,data,args):
    head.eval()
    out=[]
    keys=[]
    for batch in data.batches(args.batch):
        x,(_,y,_,_,_,selected)=device_data(batch,args.device)
        p,base,v,q,penalty=evaluate(actor,head,temp,x)
        qy=q.gather(1,selected[:,None])[:,0]
        statistics=[y,base,v,qy,penalty]
        for beta in (4,12):
            z=p+beta*(q.sigmoid()-v.sigmoid()[:,None])
            kl=(p.softmax(-1)*(p.log_softmax(-1)-z.log_softmax(-1)).masked_fill(~p.isfinite(),0.)).sum(-1)
            statistics.extend([z.argmax(-1)!=p.argmax(-1),kl])
        out.append(torch.stack(statistics,-1).cpu().numpy())
        keys.extend(r['pair'] for r in batch)
    summary=np.vstack(out).astype(np.float64)
    if not np.isfinite(summary).all():raise ValueError('Nonfinite Q estimates')
    ids,groups=np.unique(keys,return_inverse=True)
    y,base,state,chosen,var,c4,k4,c12,k12=summary.T
    result=dict(games=len(ids),rows=len(keys),penalty=float(var.mean()))
    reference={}
    for name,z in [('state',state),('chosen',chosen),('frozen',base)]:
        scores=match_scores(y,z,groups,1.)
        for metric,arr in zip(('Brier','LogLoss'),scores):
            result[name+metric]=interval(arr)
            if name=='state':reference[metric]=arr
            else:result[name+'MinusState'+metric]=interval(arr-reference[metric])
    for name,change,kl in [('4',c4,k4),('12',c12,k12)]:
        result[name]=dict(changed=float(change.mean()),kl=float(kl.mean()))
    return result


def bundle(args,job,parent,head,meta,held,beta,net,vocab,temp,sample):
    folder=ROOT/(args.id+str(beta))
    folder.mkdir(exist_ok=True)
    config=dict(version=VERSION,parent=parent['hash'],beta=beta,
                source=digest(job/'manifest.json'),checkpoint=digest(job/'checkpoint.pt'),
                config=asdict(net.config),args=vars(args))
    if (folder/'manifest.json').exists() and read(folder/'manifest.json')!=config:
        raise ValueError('Existing Q variant differs')
    if not (folder/'manifest.json').exists():save(folder/'manifest.json',config)
    info=digest(folder/'manifest.json')
    file=folder/'model.pt'
    if not file.exists():
        store(file,dict(actor=meta,quality=head.state_dict(),beta=beta,vocabHash=vocab,version=VERSION,manifest=info))
    readback,code,temperature=load_net(file,args.device)
    if code!=vocab or temperature!=temp:raise ValueError('Different Q network')
    with torch.inference_mode():
        inp,_=device_data(sample,args.device)
        expected=QualityPolicy(net,head,temp,beta).eval()(*inp)
        if any(not torch.equal(p,q) for p,q in zip(expected,readback(*inp))):
            raise ValueError('Changed prediction after saving')
    save(folder/'complete.json',dict(version=VERSION,hash=digest(file),manifest=info,validation=held,
        file=str(file),parameters=sum(p.numel() for p in readback.parameters()),beta=beta))


def main(args):
    if not all(n.replace('-','').isalnum() for n in [args.id,args.parent,args.val,*args.train]):raise ValueError('Bad path')
    if not (args.batch>0 and args.lr>0 and args.epochs>0 and 0<=args.trace<=1):raise ValueError('Bad configuration')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    root=ROOT/args.id
    if (root/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    folder=ROOT/args.parent
    actor_file=folder/'model.pt'
    parent=read(folder/'complete.json')
    if digest(actor_file)!=parent['hash'] or parent.get('correction'):raise ValueError('Invalid frozen actor')
    meta=torch.load(actor_file,map_location='cpu',weights_only=True)
    net,vocab,temp=load_net(actor_file,args.device)
    if not isinstance(net,ContextNet) or meta.get('correction'):raise ValueError('Standalone actor required')
    net.requires_grad_(False)
    head=QualityHead(net.config.width).to(args.device)
    opt=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=.01,fused=args.device=='cuda')
    start=time.monotonic()
    files=['network.py','student_data.py','train_student.py','results.py','residual.py','quality.py','student_metrics.py']
    inputs={k:digest(ROOT/k/'complete.json') for k in [*args.train,args.val]}
    seal=freeze(root,files,dict(version=VERSION,parent=parent['hash'],args=vars(args),inputs=inputs,
                device=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',torch=str(torch.__version__)))
    lock=root/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    done=0
    total=1
    elapsed=0.
    def seconds():return time.monotonic()-start+elapsed
    def report(phase,**extra):
        save(root/'status.json',dict(label=args.id,phase=phase,unit='uppdateringar',done=done,total=total,
             updated=time.time(),seconds=seconds(),preview='CTS · värde för varje dragpar',**extra))
    try:
        report('Läser färdigspelade matcher')
        train=Records(args.train,{'teacher','train','replica'},args.seed)
        val=Records([args.val],{'validation'},args.seed)
        train.check(val)
        if vocab!=val.vocab:raise ValueError('Wrong observation schema')
        for d in [*args.train,args.val]:
            src=ROOT/read(ROOT/d/'manifest.json')['source']
            source=read(src/'manifest.json')
            settings=source['config']
            end=read(ROOT/d/'complete.json')
            if end['raw']!=end['kept'] or settings.get('both') or settings['arms'][0]['kind']!='open' or \
               settings['arms'][0]['temp']!=1 or source['frozen']['Open']['hash']!=OPEN:
                raise ValueError('Invalid action-value source')
        lambda_targets(train.items,args.trace)
        steps=math.ceil(len(train)/args.batch)
        total=args.epochs*steps
        logs=[]
        ck=root/'checkpoint.pt'
        if ck.exists():
            last=torch.load(ck,map_location='cpu',weights_only=True)
            if last['manifest']!=seal:raise ValueError('Wrong checkpoint')
            head.load_state_dict(last['model'])
            opt.load_state_dict(last['optimizer'])
            logs=last['logs']
            done=last['done']
            elapsed=last['seconds']
            if done!=len(logs)*steps:raise ValueError('Missing updates')
        info=[['Beslut',len(train)],['Matcher',len(train.games)],['Träningsbara vikter',sum(p.numel() for p in head.parameters())]]
        for epoch in range(len(logs),args.epochs):
            head.train()
            last_time=0.
            losses=[]
            for batch in train.batches(args.batch,epoch):
                opt.zero_grad(set_to_none=True)
                x,(_,_,_,_,_,chosen)=device_data(batch,args.device)
                outcome=torch.tensor([r['return_target'] for r in batch],dtype=torch.float32,device=args.device)
                with torch.autocast(device_type=args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                    _,_,v,q,penalty=evaluate(net,head,temp,x)
                selected=q.gather(1,chosen[:,None])[:,0]
                bce=torch.nn.functional.binary_cross_entropy_with_logits
                # No imputed targets for unplayed choices. The regularizer
                # uses the frozen policy to bound arbitrary advantages.
                loss=bce(selected,outcome)+bce(v,outcome)+.03*penalty.mean()
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
                done+=1
                now=time.monotonic()
                if now-last_time>=5:
                    report(f'Dragvärde · epok {epoch+1} av {args.epochs}',metrics=info)
                    last_time=now
            if len(losses)!=steps:raise ValueError('Missing updates')
            held=validate(net,head,temp,val,args)
            if held['4']['kl']>.10 or held['12']['kl']>.6:raise ValueError('Large held policy drift')
            logs.append(dict(epoch=epoch+1,seconds=seconds(),loss=float(torch.stack(losses).mean()),validation=held))
            store(ck,dict(manifest=seal,done=done,logs=logs,seconds=seconds(),model=head.state_dict(),optimizer=opt.state_dict()))
            save(root/'metrics.json',logs)
            print(args.id,done,held['chosenMinusStateBrier'],held['4'],held['12'],flush=True)
            if (root/'STOP').exists():
                report('Pausad',paused=True)
                return
        held=logs[-1]['validation']
        for scale in [4,12]:
            bundle(args,root,parent,head,meta,held,scale,net,vocab,temp,val.items[:24])
        if digest(actor_file)!=parent['hash']:raise ValueError('Parent changed')
        save(root/'complete.json',dict(manifest=seal,steps=done,trainingGames=len(train.games),trainingRows=len(train),
             parent=parent['hash'],validation=held,seconds=seconds(),models={str(scale):digest(ROOT/(args.id+str(scale))/'model.pt') for scale in (4,12)}))
        report('Två styrkor för dragvärdet kontrollerade',finished=True,metrics=info)
    except BaseException:
        report('Avbruten',failed=True)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('parent')
    p.add_argument('--train',nargs='+',required=True)
    p.add_argument('--val',required=True)
    p.add_argument('--trace',type=float,required=True)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--seed',type=int,default=97341)
    p.add_argument('--lr',type=float,default=.00035)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
