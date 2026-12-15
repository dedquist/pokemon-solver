"""Replay the closed-sheet decision study with a newer complete-action scorer.
All comparisons use source-game clusters and refer only to a frozen continuation.
Untried commands stay in the policy and the KL reference. No outcome is imputed.
"""
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
import argparse,copy,math,os,random,shutil,time
from network import torch,np,blank,assign,decode_position,MODEL,SCHEMA,load_net,value_logit
from results import ROOT,read,verified,digest,rows,means,preferences,full_audit,switch,save
from train_pairs import loss_for
from train_student import store
from student_metrics import interval


def records(source,split,vocab):
    folder=ROOT/source
    end=read(folder/'complete.json')
    config=verified(folder/'manifest.json',end['manifest'])
    origin=ROOT/config['source']
    if (config['split']!=split or config['original']!=digest(origin/'complete.json') or
        config['version']!='cts-choices-reencoded/1' or vocab not in (config['vocabHash'],config['physicsHash'])):
        raise ValueError('Different source or dictionary')
    enriched=vocab==config['physicsHash']
    source_rows=rows(origin)
    items=[]
    for part in end['parts']:
        for delta in verified(folder/'parts'/part['file'],part['hash'])['rows']:
            record,r=next(source_rows)
            if delta['seed']!=record['seed']:raise ValueError('Wrong decision identity')
            if 'reason' in delta:continue
            menu=delta['live']
            convert=dict(zip(r['indices'],delta['mapping'],strict=True))
            if any(menu[j]!=r['menu'][i] for i,j in convert.items()):raise ValueError('Wrong action')
            obs=delta['input']
            if enriched:obs=dict(obs,vocabHash=vocab,tokens=delta['enriched'])
            t,l=decode_position(obs,vocab)
            if len(l)!=len(menu):raise ValueError('Missing logits')
            def pairs(key,group='fit'):
                return [(convert[i],convert[j],weight) for i,j,weight in preferences(r,key,group)]
            audit=full_audit(r)
            checks={convert[i]:v for i,v in means(r,'audit').items()} if audit else {}
            usable={convert[i]:v for i,v in means(r,'fit').items() if i in r['expanded']}
            items.append(dict(key=delta['seed'],tokens=t,links=l,obs=obs,phase=r['stage'],y=r['y'],
                 change=set(i for i,cmd in enumerate(menu) if switch(cmd) and r['stage']!='replacement'),
                 selected=convert[r['selected']],control=pairs('control'),expanded=pairs('expanded'),
                 audit=pairs('indices','audit') if audit else [],checks=checks,values=usable))
    if next(source_rows,None) is not None or len(items)!=end['kept']:raise ValueError('Incomplete data')
    return items


def grouped(records,size,seed):
    data=records.copy()
    rng=random.Random(seed)
    rng.shuffle(data)
    data.sort(key=lambda r:len(r['links'])//32)
    groups=[data[i:i+size] for i in range(0,len(data),size)]
    rng.shuffle(groups)
    return groups


def inputs(batch,device):
    arrays=blank(len(batch),max(len(r['tokens']) for r in batch),max(len(r['links']) for r in batch))
    for k,row in enumerate(batch):assign(arrays,k,row['tokens'],row['links'],row['obs'])
    return [torch.from_numpy(a).to(device) for a in arrays]


def signals(model,ref,x):
    # Only update the action readout: value targets come from much older
    # continuation policies and must not overwrite the new state evaluator.
    with torch.no_grad():
        h=model.encode(x[0])
        base=ref.actions(h,x[1],x[0],x[2])
    z=model.actions(h,x[1],x[0],x[2])
    mask=x[1][:,:,3].ne(0)
    kl=torch.nn.functional.kl_div(z.log_softmax(-1).masked_fill(~mask,0.),base.softmax(-1),reduction='none').sum(-1)
    return z,base,kl


def objective(key,batch,z,base,device):
    if key=='soft':
        # Conditional among the alternatives actually measured. Unmeasured
        # options are constrained by KL, never assigned a loss label of zero.
        cond=torch.zeros_like(z)
        present=torch.zeros_like(z,dtype=torch.bool)
        for i,row in enumerate(batch):
            for j,v in row['values'].items():
                cond[i,j]=v
                present[i,j]=True
        cond=(cond/.25).masked_fill(~present,-torch.inf).softmax(-1)
        logp=z.masked_fill(~present,-torch.inf).log_softmax(-1)
        return -(cond*logp.masked_fill(~present,0.)).sum(-1).mean()
    pairs=[torch.tensor(r['control' if key=='control' else 'expanded'] or [(0,0,0.)]) for r in batch]
    triples=torch.nn.utils.rnn.pad_sequence(pairs,batch_first=True).to(device)
    return loss_for(z,torch.zeros_like(base) if key=='absolute' else base,triples)


@torch.inference_mode()
def measure(model,ref,data,args):
    model.eval()
    out=defaultdict(list)
    for batch in grouped(data,args.batch,9325):
        x=inputs(batch,args.device)
        z,base,kl=signals(model,ref,x)
        for r,p,a,k in zip(batch,z.softmax(-1).tolist(),base.softmax(-1).tolist(),kl.tolist()):
            out['kl'].append(k)
            out[r['phase']+'/kl'].append(k)
            switches=r['change']
            if switches:out['switchMass'].append(sum(p[j] for j in switches))
            if not r['checks']:continue
            y=r['checks']
            mass=sum(p[i] for i in y)
            out['evaluatedMass'].append(mass)
            out['topEvaluated'].append(float(int(np.argmax(p)) in y))
            def restricted(q):return sum(q[i]*v for i,v in y.items())/max(1e-30,sum(q[i] for i in y))
            out['restricted'].append(restricted(p))
            out['restrictedDifference'].append(restricted(p)-restricted(a))
            if not r['audit']:continue
            pairs={(i,j) for i,j,w in r['audit']}
            out['rank'].append(np.mean([1 if p[i]>p[j] else .5 if p[i]==p[j] else 0 for i,j in pairs]))
            good=[i for i,j in pairs if j==r['selected']]
            if good:out['betterMass'].append(sum(p[i] for i in good))
            sw=[i for i in y if i in switches]
            stay=[i for i in y if i not in switches]
            if sw and stay:
                c,s=max(sw,key=y.get),max(stay,key=y.get)
                if (c,s) in pairs:
                    out['missedGoodSwitch'].append(float(p[c]<=p[s]))
                    out['goodSwitchMass'].append(p[c])
                if (s,c) in pairs:
                    out['preferredCostlySwitch'].append(float(p[c]>p[s]))
                    out['costlySwitchMass'].append(p[c])
    return {k:interval(np.array(v),draws=2000) for k,v in out.items()}


def train(args):
    folder=ROOT/args.id
    if (folder/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    parent=ROOT/args.parent
    info=read(parent/'complete.json')
    if digest(parent/'model.pt')!=info['hash'] or 'correction' in info:raise ValueError('Wrong parent')
    net,vocab,temp=load_net(parent/'model.pt',args.device)
    if net.config.history!=24:raise ValueError('Wrong history length')
    net.eval().requires_grad_(False)
    model=copy.deepcopy(net)
    for key in ('slot','pair','local','kind','location','gimmick','reference'):
        if (layer:=getattr(model,key,None)) is not None:layer.requires_grad_(True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=.01,fused=args.device=='cuda')
    start=time.monotonic()
    files={}
    for name in ('pair_update','results','network','student_metrics','student_data','train_pairs','train_student','score'):
        path=Path(__file__).with_name(name+'.py')
        dest=folder/'source'/path.name
        if not dest.exists():shutil.copyfile(path,dest)
        if digest(dest)!=digest(path):raise ValueError('Changed source')
        files[name]=digest(path)
    config=dict(args=vars(args),files=files,parent=info['hash'],config=asdict(net.config),
                data={n:digest(ROOT/n/'complete.json') for n in (args.train,args.val)},torch=str(torch.__version__))
    if (folder/'manifest.json').exists() and read(folder/'manifest.json')!=config:raise ValueError('Different inputs')
    save(folder/'manifest.json',config)
    manifest=digest(folder/'manifest.json')
    def progress(label,done,total,**ext):
        save(folder/'status.json',dict(label=args.id,phase=label,unit='uppdateringar',done=done,total=total,
             updated=time.time(),seconds=time.monotonic()-start,**ext))
    progress('Läser om beslut och jämförelser',0,args.epochs)
    data=records(args.train,'train',vocab)
    val=records(args.val,'validation',vocab)
    if {r['key'] for r in data}&{r['key'] for r in val}:raise ValueError('Not held out')
    total=math.ceil(len(data)/args.batch)*args.epochs
    log=[]
    done=0
    before=measure(net,net,val,args)
    print(args.parent,'before',[(k,v['n'],round(v['mean'],5)) for k,v in before.items()],flush=True)
    checkpoint=folder/'checkpoint.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['manifest']!=manifest:raise ValueError('Different checkpoint')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        done=saved['done']
        log=saved['log']
        start-=saved['seconds']
    for epoch in range(len(log),args.epochs):
        # The encoder is fixed. Keep it in eval mode (no dropout).
        stats=[]
        for i,batch in enumerate(grouped(data,args.batch,args.seed+epoch)):
            if not i%20:progress('Dragpolicy · epok '+str(epoch+1),done,total)
            opt.zero_grad(set_to_none=True)
            z,base,kl=signals(model,net,inputs(batch,args.device))
            policy=objective(args.method,batch,z,base,args.device)
            if not done and kl.max().item()>1.e-5:raise ValueError('Base mismatch')
            loss=policy+args.kl*kl.mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainable,1,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([t.detach() for t in (loss,policy,kl.mean(),norm)]))
            done+=1
        held=measure(model,net,val,args)
        result=dict(epoch=epoch+1,statistics=torch.stack(stats).mean(0).tolist(),held=held)
        log.append(result)
        save(folder/'metrics.json',log)
        print(args.id,epoch+1,*[round(held[key]['mean'],5) for key in ('kl','restrictedDifference','rank',
              'betterMass','switchMass','missedGoodSwitch','preferredCostlySwitch')],flush=True)
        if held['kl']['mean']>.15 or not math.isfinite(held['kl']['mean']):raise ValueError('Unsafe drift')
        store(checkpoint,dict(manifest=manifest,model=model.state_dict(),opt=opt.state_dict(),done=done,log=log,seconds=time.monotonic()-start))
        if (folder/'STOP').exists():
            progress('Pausad',done,total,paused=True)
            return
    out=folder/'model.pt'
    store(out,dict(model=model.state_dict(),modelVersion=MODEL,schema=SCHEMA,config=asdict(model.config),
            vocabHash=vocab,valueTemperature=temp,epochs=args.epochs,manifest=manifest))
    fresh,_,_=load_net(out,args.device)
    if any(not torch.equal(p,q) for p,q in zip(model.parameters(),fresh.parameters())):raise ValueError('Round trip')
    save(folder/'complete.json',dict(hash=digest(out),file=str(out),manifest=manifest,steps=done,
        trainable=sum(p.numel() for p in trainable),trainingRows=len(data),validationRows=len(val),before=before,
        validation=log[-1]['held'],seconds=time.monotonic()-start))
    progress('Dragpolicy kontrollerad',done,total,finished=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('parent')
    p.add_argument('method',choices=('control','expanded','soft','absolute'))
    p.add_argument('--train',default='R2-Xtrain')
    p.add_argument('--val',default='R2-Xval')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--kl',type=float,default=1.)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--seed',type=int,default=38019)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=p.parse_args()
    if any(not n.replace('-','').isalnum() for n in (args.id,args.parent,args.train,args.val)):
        raise ValueError('Bad experiment id')
    if args.lr<=0 or args.epochs<=0 or args.kl<=0 or args.batch<1:raise ValueError('Bad optimizer settings')
    directory=ROOT/args.id
    (directory/'source').mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    lock=directory/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:train(args)
    except BaseException:
        status=directory/'status.json'
        if status.exists():save(status,dict(read(status),phase='Avbruten',failed=True,updated=time.time()))
        raise
    finally:lock.unlink(missing_ok=True)
