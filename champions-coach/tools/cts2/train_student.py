"""Train an independent, explicitly versioned CTS policy on complete joint-action distributions."""
import argparse
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from dataclasses import asdict

from network import Config,ContextNet,MODEL,SCHEMA,load_net,torch,np
from results import ROOT,read,verified,digest,save,commit_file
from student_data import Records,device_data,reductions
from student_metrics import validate


def store(path,payload):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        torch.save(payload,f)
        f.flush()
        os.fsync(f.fileno())
    commit_file(tmp,path)


def setup(args,run,conf):
    if (run/'complete.json').exists():raise FileExistsError('Refusing to overwrite trained model')
    code=run/'source'
    code.mkdir(exist_ok=True,parents=True)
    files={}
    for name in ['train_student.py','network.py','student_data.py','student_metrics.py','results.py']:
        path=Path(__file__).with_name(name)
        if not (code/name).exists():shutil.copyfile(path,code/name)
        if digest(code/name)!=digest(path):raise ValueError('Source changed on resume: '+name)
        files[name]=digest(path)
    config=dict(version=MODEL,schema=SCHEMA,config=asdict(conf),args=vars(args),files=files,
        parent=digest(Path(args.init)) if args.init else None,python=platform.python_version(),torch=str(torch.__version__),
        cuda=torch.version.cuda,numpy=str(np.__version__),device=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',
        inputs={name:digest(ROOT/name/'complete.json') for name in inputs_for(args)})
    if (run/'manifest.json').exists():
        if read(run/'manifest.json')!=config:raise ValueError('Changed experiment specification')
    else:save(run/'manifest.json',config)
    return digest(run/'manifest.json')


def inputs_for(args):
    return [*args.train,args.val]+[n for n in (args.cal,args.match_to) if n]


def main(args):
    if any(not name.replace('-','').replace('_','').isalnum() for name in [args.id,*inputs_for(args)]):
        raise ValueError('Invalid job ID')
    run=ROOT/args.id
    conf=Config(width=args.width,layers=args.layers,heads=args.heads,critics=args.critics,
                relations=not args.no_relations,chart=not args.no_chart,history=args.history,
                direct=args.direct,groups=args.groups,dropout=args.dropout,conditional=args.conditional,duels=args.duels,
                repertoire=args.repertoire)
    if args.repertoire and not args.groups:raise ValueError('Public move pooling requires member groups')
    if args.duels and not args.direct:raise ValueError('Pairwise evidence requires reference-standard ranges')
    if not 0<=args.teacher_value<=1:raise ValueError('Invalid value mixture')
    if args.direct:
        for data in inputs_for(args):
            if read(ROOT/data/'manifest.json').get('physics')!='cts-neutral-showdown/1':
                raise ValueError('Missing Showdown reference features')
    if args.batch<1 or args.epochs<1 or not (args.lr>0 and args.value>=0 and args.reply>=0 and args.sets>=0):
        raise ValueError('Invalid job parameters')
    device=args.device
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifest=setup(args,run,conf)
    started=time.monotonic()
    prior_seconds=0.
    total=args.epochs
    lock=run/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    done=0
    def elapsed():return time.monotonic()-started+prior_seconds
    def report(phase,finished=False,**extra):
        state=dict(label=args.id,phase=phase,unit='uppdateringar',done=done,total=total,updated=time.time(),seconds=elapsed(),
                   finished=finished,**extra)
        save(run/'status.json',state)
        # The dashboard reads this run's status directly. Never race
        # other experiments for a shared status filename.
    try:
        report('Läser och verifierar matchdata')
        if args.stream and args.match_to:raise ValueError('Pair streams before windowed training')
        train=Records(args.train,{'teacher','train','replica'},args.seed,args.history,stream=args.stream)
        if args.match_to:
            if args.match_to in args.train:raise ValueError('Cannot match a stream to itself')
            sibling=Records([args.match_to],{'teacher','train','replica'},args.seed,args.history)
            train.match_last(sibling)
            save(run/'match.json',train.match)
            del sibling
        val=Records([args.val],{'validation'},args.seed,args.history)
        train.check(val)
        cal=None
        if args.cal:
            cal=Records([args.cal],{'calibration'},args.seed,args.history)
            train.check(cal)
            cal.check(val)
        model=ContextNet(conf)
        if args.init:
            parent,vocab,_=load_net(args.init,'cpu')
            if parent.config!=conf or train.vocab!=vocab:raise ValueError('Incompatible initialization')
            model.load_state_dict(parent.state_dict(),strict=True)
        model.to(device)
        count=sum(p.numel() for p in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.01,fused=device=='cuda')
        n=math.ceil(len(train)/args.batch)
        total=args.epochs*n
        warmup=max(1,min(250,total//12))
        logs=[]
        path=run/'checkpoint.pt'
        start_epoch=0
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['manifest']!=manifest:raise ValueError('Different resume inputs')
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['rng'])
            if device=='cuda':torch.cuda.set_rng_state(ck['cudaRng'])
            start_epoch=ck['epochs']
            logs=ck['logs']
            prior_seconds=ck['seconds']
            done=n*start_epoch
            del ck
        print(args.id,'train',len(train),'games',len(train.games),'held',len(val.items),'params',count,flush=True)
        meta=dict(modelVersion=MODEL,schema=SCHEMA,config=asdict(conf),vocabHash=train.vocab,manifest=manifest)
        for epoch in range(start_epoch,args.epochs):
            model.train()
            stats=[]
            begin=time.monotonic()
            last=0.
            used=0
            for j,batch in enumerate(train.batches(args.batch,epoch)):
                used+=len(batch)
                factor=min(1.,(done+1)/warmup)*(.1+.9*(1+math.cos(math.pi*max(0.,done-warmup)/max(total-warmup,1)))/2)
                for params in opt.param_groups:params['lr']=args.lr*factor
                inputs,targets=device_data(batch,device)
                if args.teacher_value:
                    prior=torch.tensor([r['teacher'] for r in batch],dtype=torch.float32,device=device)
                    if not torch.all((prior>=0)&(prior<=1)):raise ValueError('Invalid teacher value')
                    y=torch.lerp(targets[1],prior,args.teacher_value)
                    targets=(targets[0],y,*targets[2:])
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=(device=='cuda' and not args.fp32)):
                    output=model(*inputs)
                kl,value,entropy,action,observed,setloss,usable=reductions(output,targets,inputs[3])
                policy=kl.mean()
                a=action.sum()/observed.sum().clamp_min(1)
                s=setloss.sum()/usable.sum().clamp_min(1)
                v=value.mean()
                loss=policy+args.value*v+args.reply*a+args.sets*s
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                done+=1
                stats.append(torch.stack([x.detach().float() for x in (loss,policy,v,a,s,entropy.mean(),norm)]))
                now=time.monotonic()
                if now-last>=4 or j==n-1:
                    last=now
                    recent=torch.stack(stats[-20:]).mean(0).tolist()
                    if not all(map(math.isfinite,recent)) or recent[1]>15 or recent[-1]>1000:raise ValueError('Diverging model')
                    report(f'Nätträning · epok {epoch+1} av {args.epochs}',metrics=[
                        ['Källmatcher',len(train.games)],['Beslut',len(train)],['Parametrar',count],['KL',round(recent[1],3)]])
            if used!=len(train) or len(stats)!=n:raise ValueError('Lost training examples or updates')
            avg=torch.stack(stats).mean(0).tolist()
            train_seconds=time.monotonic()-begin
            report(f'Validerar epok {epoch+1} av {args.epochs}')
            held=validate(model,val,args.batch,device)
            summary=dict(epoch=epoch+1,steps=done,trainSeconds=train_seconds,seconds=elapsed(),validation=held,
                      training=dict(zip(('loss','kl','value','reply','sets','entropy','gradientNorm'),avg)))
            logs.append(summary)
            store(path,dict(**meta,model=model.state_dict(),optimizer=opt.state_dict(),epochs=epoch+1,seconds=elapsed(),logs=logs,
                            rng=torch.get_rng_state(),cudaRng=torch.cuda.get_rng_state() if device=='cuda' else None))
            save(run/'metrics.json',logs)
            print(epoch+1,round(train_seconds,2),'s','loss',round(avg[0],4),'held KL',round(held['kl'],5),
                  'Brier',round(held['raw']['brier'],5),flush=True)
            if (run/'STOP').exists():
                report('Pausad',paused=True)
                return
        calibration=validate(model,cal,args.batch,device,fit=True,ci=True) if cal else None
        temp=calibration['valueTemperature'] if cal else 1.
        weights=run/'model.pt'
        store(weights,dict(**meta,model=model.state_dict(),valueTemperature=temp,epochs=args.epochs))
        fresh,vocab,t=load_net(weights,device)
        if vocab!=train.vocab or t!=temp or any(not torch.equal(p,q) for p,q in zip(model.parameters(),fresh.parameters())):
            raise ValueError('Scorer round trip failed')
        held=validate(fresh,val,args.batch,device,temp,ci=True)
        info=dict(hash=digest(weights),file=str(weights),manifest=manifest,steps=done,parameters=count,epochs=args.epochs,
                  trainingGames=len(train.games),trainingRows=len(train),match=train.match,calibration=calibration,validation=held,
                  trainingSeconds=sum(x['trainSeconds'] for x in logs),seconds=elapsed(),
                  gpuPeakMB=torch.cuda.max_memory_allocated()//(1024*1024) if device=='cuda' else None)
        save(run/'complete.json',info)
        report('Träning och modellkontroll klara',True,metrics=[
            ['Källmatcher',len(train.games)],['Beslut',len(train)],['Parametrar',count],['Hållen KL',round(held['kl'],3)]])
        print(args.id,info['hash'],held['raw'],flush=True)
    except BaseException:
        report('Avbruten · kontrollera logg',failed=True)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--train',nargs='+',required=True)
    p.add_argument('--stream',action='store_true',help='Shuffle verified shard windows with bounded RAM')
    p.add_argument('--match-to',help='Pair the final training stream to this independent trajectory set')
    p.add_argument('--val',required=True)
    p.add_argument('--cal')
    p.add_argument('--init')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--width',type=int,default=160)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--heads',type=int,default=5)
    p.add_argument('--history',type=int,choices=[24,64,96],default=24)
    p.add_argument('--critics',type=int,choices=[1,4],default=1)
    p.add_argument('--reply',type=float,default=.10)
    p.add_argument('--sets',type=float,default=.03)
    p.add_argument('--value',type=float,default=.5)
    p.add_argument('--no-relations',action='store_true')
    p.add_argument('--no-chart',action='store_true')
    p.add_argument('--direct',action='store_true')
    p.add_argument('--groups',action='store_true')
    p.add_argument('--duels',action='store_true')
    p.add_argument('--repertoire',action='store_true')
    p.add_argument('--conditional',action='store_true')
    p.add_argument('--dropout',type=float,default=0.)
    p.add_argument('--teacher-value',type=float,default=0.)
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
