"""Train an independent preview policy on held-out-family CTS labels."""
import argparse
import os
from pathlib import Path
import math
import shutil
import time
from preview_policy import PREVIEW,OPTIONS,BringPolicy,load_preview,torch,np
from results import ROOT,read,verified,digest,save
from train_student import store


def examples(names,allowed,plan=None,vocab=None):
    seeds=set()
    x=[];y=[]
    for name in names:
        folder=ROOT/name
        meta=read(folder/'complete.json')
        manifest=verified(folder/'manifest.json',meta['manifest'])
        split=manifest['split']
        extension=len(split)==7 and split.startswith('train') and split[5:].isdigit()
        if manifest['version']!=PREVIEW or split not in allowed and not (extension and 'train' in allowed):
            raise ValueError('Wrong split')
        origin=manifest['plan']
        index=read(ROOT/origin/'schedule-index.json')
        schedule=index['splits'][split]
        base=origin
        if extension:
            base=index['parent']['name']
            if (not index['verified'] or index['name']!=origin or schedule['tag']!='train' or
                digest(ROOT/origin/'manifest.json')!=index['sourceHash'] or
                digest(ROOT/base/'schedule-index.json')!=index['parent']['schedule']):
                raise ValueError('Unverified preview data extension')
        if plan not in (None,base) or vocab not in (None,manifest['vocabHash']):raise ValueError('Incompatible vocabulary or plan')
        plan=base
        vocab=manifest['vocabHash']
        raw=ROOT/manifest['args']['source']
        original=verified(raw/'complete.json',manifest['source'])
        cfg=verified(raw/'manifest.json',original['manifest'])
        if schedule['hash']!=cfg['schedule'] or cfg['split']!=split or cfg['plan']!=origin:
            raise ValueError('Invalid data partition')
        before=len(seeds)
        for part in meta['parts']:
            file=folder/'parts'/part['file']
            if digest(file)!=part['hash']:raise ValueError('Damaged team data')
            with np.load(file,allow_pickle=False) as rec:
                if not np.array_equal(rec['seeds'][::2],rec['seeds'][1::2]):raise ValueError('Missing seat')
                seeds.update(rec['seeds'][::2].tolist())
                x.append(rec['tokens']);y.append(rec['prob'])
        if (len(seeds)-before)*2!=meta['rows'] or meta['rows']!=cfg['count']*2:raise ValueError('Repeated or missing example')
    return torch.from_numpy(np.concatenate(x)),torch.from_numpy(np.concatenate(y)),seeds,plan,vocab


def statistics(z,p):
    lp=z.float().log_softmax(-1)
    kl=(p*(p.clamp_min(1.e-30).log()-lp)).sum(-1)
    return torch.stack([kl,(p.argmax(1)==lp.argmax(1)).float(),p.gather(1,lp.argmax(1,keepdim=True))[:,0],
                        (p-lp.exp()).abs().sum(1)*.5],-1)


@torch.inference_mode()
def validate(net,x,y,batch,device):
    net.eval()
    values=torch.cat([statistics(net(xx.to(device)),yy.to(device)).cpu() for xx,yy in zip(x.split(batch),y.split(batch))])
    if not values.isfinite().all():raise ValueError('Non-finite preview scores')
    avg=values.mean(0).tolist()
    return dict(kl=avg[0],argmaxAgreement=avg[1],teacherMassAtTop=avg[2],variation=avg[3],rows=len(values))


def main(args):
    out=ROOT/args.id
    if (out/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    (out/'source').mkdir(exist_ok=True,parents=True)
    files={}
    for name in ['preview_policy.py','network.py','results.py','train_student.py','preview_train.py']:
        src=Path(__file__).with_name(name);dest=out/'source'/name
        if not dest.exists():shutil.copyfile(src,dest)
        if digest(dest)!=digest(src):raise ValueError('Changed source')
        files[name]=digest(dest)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    x,y,train,plan,vocab=examples(args.train,{'teacher','train','replica'})
    vx,vy,held,_,_=examples([args.val],{'validation'},plan,vocab)
    if train & held:raise ValueError('Shared games')
    if not (0<args.strength<=6 and args.epochs>0 and args.batch>0):raise ValueError('Invalid preview settings')
    net=BringPolicy(args.width,args.layers,args.heads,args.dropout,args.condition).to(args.device)
    inputs={s:digest(ROOT/s/'complete.json') for s in [*args.train,args.val]}
    manifest=dict(args=vars(args),files=files,inputs=inputs,plan=plan,version=PREVIEW,config=net.config,vocabHash=vocab,
                  torch=str(torch.__version__),base='random')
    if (out/'manifest.json').exists():
        if read(out/'manifest.json')!=manifest:raise ValueError('Changed specification')
    else:save(out/'manifest.json',manifest)
    fingerprint=digest(out/'manifest.json')
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.98),fused=args.device=='cuda')
    start=time.monotonic()
    prior=0
    logs=[]
    steps=0
    total=math.ceil(len(x)/args.batch)*args.epochs
    lock=out/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    def report(phase,**extra):
        save(out/'status.json',dict(label=args.id,phase=phase,unit='uppdateringar',done=steps,total=total,updated=time.time(),
             seconds=time.monotonic()-start+prior,preview='Eget lagval · 90 alternativ · CTS',**extra))
    try:
        resume=out/'checkpoint.pt'
        if resume.exists():
            ck=torch.load(resume,map_location='cpu',weights_only=True)
            if ck['manifest']!=fingerprint:raise ValueError('Different resume run')
            net.load_state_dict(ck['model'])
            opt.load_state_dict(ck['opt'])
            steps=ck['steps'];logs=ck['logs'];prior=ck['seconds']
            torch.set_rng_state(ck['rng'])
            if args.device=='cuda':torch.cuda.set_rng_state(ck['cudaRng'])
        for ep in range(len(logs),args.epochs):
            if (out/'STOP').exists():
                report('Pausad',paused=True)
                return
            order=torch.randperm(len(x),generator=torch.Generator().manual_seed(args.seed+ep+1))
            net.train()
            losses=[]
            for j,idx in enumerate(order.split(args.batch)):
                if j%32==0:report(f'Tränar lagval · epok {ep+1} av {args.epochs}')
                xx=x[idx].to(args.device);yy=y[idx].to(args.device)
                if args.strength!=1.:yy=(yy.clamp_min(1.e-30).log()*args.strength).softmax(-1)
                opt.param_groups[0]['lr']=args.lr*min(1.,(steps+1)/100)*(.1+.9*(.5+.5*math.cos(steps*math.pi/total)))
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                    z=net(xx)
                loss=(yy*(yy.clamp_min(1.e-30).log()-z.log_softmax(1))).sum(-1).mean()
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                steps+=1
                losses.append(torch.stack([loss.detach(),norm]))
            kl,gn=torch.stack(losses).mean(0).tolist()
            val=validate(net,vx,vy,args.batch,args.device)
            logs.append(dict(epoch=ep+1,training=dict(kl=kl,norm=gn),validation=val))
            print(args.id,ep+1,round(kl,5),val,flush=True)
            store(resume,dict(manifest=fingerprint,model=net.state_dict(),opt=opt.state_dict(),steps=steps,logs=logs,
                              rng=torch.get_rng_state(),cudaRng=torch.cuda.get_rng_state() if args.device=='cuda' else None,
                              seconds=time.monotonic()-start+prior))
            save(out/'metrics.json',logs)
        file=out/'model.pt'
        store(file,dict(version=PREVIEW,model=net.state_dict(),config=net.config,vocabHash=vocab,options=OPTIONS,manifest=fingerprint))
        loaded,_=load_preview(file,args.device)
        held=validate(loaded,vx,vy,args.batch,args.device)
        if abs(held['kl']-logs[-1]['validation']['kl'])>1e-6:raise ValueError('Reload mismatch')
        save(out/'complete.json',dict(hash=digest(file),version=PREVIEW,steps=steps,manifest=fingerprint,params=sum(p.numel() for p in net.parameters()),
             trainingGames=len(train),trainingRows=len(x),validation=held,seconds=time.monotonic()-start+prior))
        report('Lagval tränat och verifierat',finished=True)
    except Exception:
        report('Avbruten',failed=True)
        raise
    finally:
        lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--train',nargs='+',required=True)
    p.add_argument('--val',required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--layers',type=int,default=3)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--condition',action='store_true')
    p.add_argument('--dropout',type=float,default=0.)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
