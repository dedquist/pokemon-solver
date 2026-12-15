"""CTS actor correction on the student's own sampled decisions, with a frozen encoder.

One shuffled pass. The three arms share every example, feature, starting
weight and optimizer setting. The teacher never supplies behavior ratios.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
import platform
import random
import shutil
import time
from collections import defaultdict

from network import MODEL, SCHEMA, ContextNet, load_net, value_logit, torch, np
from results import ROOT, digest, read, save, verified
from student_data import Records, device_data, windows
from student_metrics import validate
from train_student import store


VERSION='cts-on-policy/1'
TREATMENTS={'Clone': (0.,1.),'GAE': (1.,0.),'Guided': (1.,.25)}
def treatments(args):
    return {'Response':(1.,0.)} if args.response else TREATMENTS

POLICY_LAYERS=('kind','location','gimmick','slot','local','pair','reference',
               'intention','obstacle','relative','exchange','merge')


def episodes(data, name, lam):
    """GAE, gamma=1. One sequence per game *and* player, independent of turn gaps."""
    if not 0<=lam<=1:raise ValueError('Invalid lambda')
    groups=defaultdict(list)
    for row in data:
        if row['actor']['name']==name:
            groups[row['pair'],row['seat']].append(row)
    for seq in groups.values():
        seq.sort(key=lambda r:r['step'])
        y=seq[-1]['y']
        if y not in (0.,.5,1.) or len(set(r['step'] for r in seq))!=len(seq):
            raise ValueError('Invalid episode')
        target=y
        for r in reversed(seq):
            v=r['actor']['value']
            if r['y']!=y or not 0<=v<=1 or not 0<r['actor']['probability']<=1:
                raise ValueError('Invalid actor label')
            r['advantage']=target-v
            target=lam*target+(1-lam)*v
    return [r for seq in groups.values() for r in seq]


def verify_sources(rows, args, parent_digest):
    if not rows.stream:raise ValueError('Expected complete game shards')
    for (spec,_),source in zip(rows.jobs,args.train):
        active=[spec['arms'][0]] if args.response else [spec['arms'][0],spec['opponent']]
        own=[s for s in active if s['name']==args.parent]
        info=read(ROOT/source/'complete.json')
        data=read(ROOT/source/'manifest.json')
        manifest=read(ROOT/data['source']/'manifest.json')
        origin_ok=(spec.get('actorOnly') and not spec.get('both') and 'Open' not in manifest['frozen']
                   if args.response else not spec.get('actorOnly') and spec.get('both'))
        if (not own or not origin_ok or not spec.get('projection') or not spec.get('client')
           or spec.get('retry') or info['unmatched'] or info['ambiguous'] or info['raw']!=info['kept']
           or data.get('physics')!='cts-neutral-showdown/1'
           or manifest['frozen'][args.parent]['hash']!=parent_digest):
            raise ValueError('Not a complete on-policy collection')
        for s in own:
            if (s['kind']!='context' or s.get('hash')!=parent_digest or s['temp']!=1
                or s.get('search') or s.get('joint') or not s.get('champions') or not s.get('damage')
                or bool(s.get('benchUpdates'))!=(data.get('benchUpdates')=='public-bench/1')):
                raise ValueError('Mismatched behavior or feature contract')


def scalars(row):
    return [row['actor']['probability'],row['actor']['value'],row['advantage']]


def check_behavior(reference,values,selected,meta):
    if (meta[:,0]<=0).any() or (meta[:,0]>1).any() or not meta.isfinite().all():
        raise ValueError('Invalid stored evidence')
    # Rebuild pre-action scores from the old frozen network. FP32 CPU/GPU
    # reduction order can change low bits when menu padding is different.
    logp=reference.log_softmax(-1).gather(1,selected[:,None]).squeeze(1)
    delta=torch.stack(((logp-meta[:,0].log()).abs(),(values-meta[:,1]).abs()),dim=1).amax(0)
    if not delta.isfinite().all() or delta[0]>.001 or delta[1]>.0001:
        raise ValueError('Behavior changed: log probability / value '+str(delta.tolist()))
    return delta


def objectives(z,ref,target,selected,old,adv,clip):
    """PPO-clip over the complete joint event and KL over the true legal menu."""
    valid=ref.isfinite()
    if not valid.any(1).all() or not torch.equal(z.isfinite(),valid) or not valid.gather(1,selected[:,None]).all():
        raise ValueError('Policy support changed')
    logp=z.log_softmax(-1).masked_fill(~valid,0.)
    prev=ref.log_softmax(-1).masked_fill(~valid,0.)
    ratio=(logp.gather(1,selected[:,None]).squeeze(1)-old.log()).exp()
    limited=ratio.clamp(1-clip,1+clip)
    pg=-torch.minimum(ratio*adv,limited*adv)
    forward=(ref.softmax(-1)*(prev-logp)).sum(-1)
    imitation=(target*(target.clamp_min(1.e-20).log()-logp)).sum(-1)
    entropy=-(z.softmax(-1)*logp).sum(-1)
    return torch.stack((pg,imitation,forward,entropy,(limited!=ratio).float(),ratio),-1)


def changed(parent,child):
    return [k for k,t in child.state_dict().items() if not torch.equal(t,parent.state_dict()[k])]


def actor_from(anchor):
    actor=copy.deepcopy(anchor).eval()
    # Keep dropout off even when taking gradients, as in behavior generation.
    for k,p in actor.named_parameters():
        p.requires_grad_(k.split('.')[0] in POLICY_LAYERS)
    return actor


@torch.no_grad()
def compare(anchor,members,val,size,device):
    totals={k:np.zeros(2) for k in members}
    for b in val.batches(size):
        x,_=device_data(b,device)
        h=anchor.encode(x[0])
        base=anchor.actions(h,x[1],x[0],x[2])
        for k,model in members.items():
            z=model.actions(h,x[1],x[0],x[2])
            delta=(base.log_softmax(-1)-z.log_softmax(-1)).masked_fill(~base.isfinite(),0.)
            kl=(base.softmax(-1)*delta).sum()
            moved=(base.argmax(-1)!=z.argmax(-1)).sum()
            totals[k]+=torch.stack((kl,moved)).cpu().numpy()
    return {k:dict(kl=float(x/len(val)),changed=float(y/len(val))) for k,(x,y) in totals.items()}


def sealed(run,args,version,model):
    source=run/'source'
    source.mkdir(parents=True,exist_ok=True)
    code={}
    for name in ['on_policy.py','train_student.py','network.py','student_data.py','student_metrics.py','results.py']:
        path=Path(__file__).with_name(name)
        if not (source/name).exists():shutil.copyfile(path,source/name)
        if digest(source/name)!=digest(path):raise ValueError('Source drift: '+name)
        code[name]=digest(path)
    config=dict(version=VERSION,args=vars(args),parent=version,files=code,schema=SCHEMA,config=asdict(model.config),
        treatments={k:list(v) for k,v in treatments(args).items()},python=platform.python_version(),torch=str(torch.__version__),
        cuda=torch.version.cuda,numpy=str(np.__version__),device=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',
        inputs={name:digest(ROOT/name/'complete.json') for name in [*args.train,args.val]})
    manifest=run/'manifest.json'
    if manifest.exists():
        if read(manifest)!=config:raise ValueError('Experiment changed')
    else:save(manifest,config)
    return digest(manifest)


def train(args):
    if (args.batch<1 or args.lr<=0 or not 0<args.clip<1 or args.kl<0 or args.drift<=0 or
            any(not x.replace('-','').replace('_','').isalnum() for x in [args.id,args.parent,args.val,*args.train])):
        raise ValueError('Unsafe job specification')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run=ROOT/args.id
    run.mkdir(exist_ok=True,parents=True)
    if (run/'complete.json').exists():raise FileExistsError('Refusing to overwrite results')
    device=args.device
    source=ROOT/args.parent
    info=read(source/'complete.json')
    verified(source/'manifest.json',info['manifest'])
    if digest(source/'model.pt')!=info['hash']:raise ValueError('Parent changed')
    prior,vocab,temp=load_net(source/'model.pt',device)
    if not isinstance(prior,ContextNet):raise ValueError('Expected independent policy')
    prior.requires_grad_(False)
    manifest=sealed(run,args,info['hash'],prior)
    start=time.monotonic()
    elapsed=0.
    done,total=0,1
    lock=run/'running.pid'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    def seconds():return time.monotonic()-start+elapsed
    def report(phase,finished=False,**extra):
        save(run/'status.json',dict(label=args.id,phase=phase,unit='gemensamma uppdateringar',done=done,total=total,
              updated=time.time(),seconds=seconds(),finished=finished,**extra))
    try:
        report('Läser hela matcher och kontrollerar beteendepolicyn')
        data=Records(args.train,{'train'},args.seed,prior.config.history,stream=True,actor_only=args.response)
        val=Records([args.val],{'validation'},args.seed,prior.config.history)
        data.check(val)
        if data.vocab!=vocab:raise ValueError('Dictionary changed')
        verify_sources(data,args,info['hash'])
        def rows(part):
            return episodes(data.load_part(part),args.parent,args.lam)
        games=set()
        count=0
        sum_adv,sq_adv=0.,0.
        for shard in data.shards:
            for r in rows(shard):
                games.add(r['pair'])
                count+=1
                sum_adv+=r['advantage']
                sq_adv+=r['advantage']**2
        if not count:raise ValueError('No matching recorded actions')
        mean=sum_adv/count
        std=math.sqrt(max(1.e-10,sq_adv/count-mean**2))
        if std<=1e-5:raise ValueError('No advantage variation')
        total=math.ceil(count/args.batch)
        print(args.id,'games',len(games),'decisions',count,'advantage',mean,std,flush=True)
        objectives_by_name=treatments(args)
        members={k:actor_from(prior) for k in objectives_by_name}
        params={k:[p for p in v.parameters() if p.requires_grad] for k,v in members.items()}
        opts={k:torch.optim.AdamW(p,lr=args.lr,betas=(.9,.98),weight_decay=0.,fused=device=='cuda') for k,p in params.items()}
        path=run/'checkpoint.pt'
        sums={k:[0.]*7 for k in members}
        error=[0.,0.]
        used=0
        order=hashlib.sha256()
        frozen_order=None
        drifted={}
        history=[]
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck['manifest']!=manifest:raise ValueError('Invalid checkpoint')
            for k,model in members.items():
                model.load_state_dict(ck['weights'][k],strict=True)
                opts[k].load_state_dict(ck['optim'][k])
            done,elapsed,sums,error,used,frozen_order,history,drifted=(ck[x] for x in
               ['done','elapsed','sums','error','used','order','history','drifted'])
            del ck
        iterator=windows(data.shards,rows,args.batch,random.Random(args.seed*97),True,18432)
        report('Egen policy · gemensamma matchbeslut')
        for index,b in enumerate(iterator):
            n=len(b)
            for r in b:order.update(f"{r['pair']}/{r['seat']}/{r['step']}\n".encode())
            if index<done:
                if index+1==done and frozen_order!=order.hexdigest():raise ValueError('Changed batch order')
                continue
            x,(teacher,_,_,_,_,selected)=device_data(b,device)
            labels=torch.as_tensor([scalars(r) for r in b],device=device,dtype=torch.float32)
            with torch.no_grad():
                h=prior.encode(x[0])
                ref=prior.actions(h,x[1],x[0],x[2])
                critics=torch.cat([v(h[:,0]) for v in prior.value],-1)
                values=(value_logit(critics)/temp).sigmoid()
                error=[max(v,old) for v,old in zip(check_behavior(ref,values,selected,labels).tolist(),error)]
            adv=(labels[:,2]-mean)/std
            for k,actor in members.items():
                if k in drifted:continue
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                z=actor.actions(h,x[1],x[0],x[2])
                measures=objectives(z,ref,teacher,selected,labels[:,0],adv,args.clip).mean(0)
                pg,bc=objectives_by_name[k]
                loss=pg*measures[0]+bc*measures[1]+args.kl*measures[2]
                if not measures.isfinite().all() or not loss.isfinite():raise ValueError('Non-finite objective')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params[k],1.,error_if_nonfinite=True)
                opt.step()
                sums[k]=[p+n*a for p,a in zip(sums[k],[*measures.detach().tolist(),norm.item()])]
            done=index+1
            used+=n
            if done%32==0 or done==total:
                main='Response' if args.response else 'Guided'
                report('Svarspolicy · träning' if args.response else 'Egen policy · tre jämförbara uppdateringar',metrics=[
                   ['Matcher',len(games)],['Egna beslut',used],['Kandidat KL',round(sums[main][2]/used,5)],
                   ['Högsta loggfel',round(error[0],7)]])
            if done%256==0 or done==total:
                held=compare(prior,{k:m for k,m in members.items() if k not in drifted},val,args.batch,device)
                history.append(dict(step=done,held=held))
                for k,stats in held.items():
                    if not math.isfinite(stats['kl']):raise ValueError('Invalid divergence')
                    if stats['kl']>args.drift:drifted[k]=dict(step=done,**stats)
                store(path,dict(manifest=manifest,weights={k:m.state_dict() for k,m in members.items()},
                    optim={k:v.state_dict() for k,v in opts.items()},done=done,used=used,order=order.hexdigest(),
                    elapsed=seconds(),sums=sums,error=error,drifted=drifted,history=history))
                save(run/'drift.json',history)
                if len(drifted)==len(members):raise ValueError('All candidates exceeded KL limit')
            if done%128==0 and done<total and (run/'STOP').exists():
                if done%256:continue
                report('Pausad vid fullständig sparpunkt',paused=True)
                return
        if used!=count or done!=total:raise ValueError('Incomplete training pass')
        if digest(source/'model.pt')!=info['hash']:raise ValueError('Changed starting weights')
        report('Verifierar nya policies på separata matcher')
        out={}
        for k,m in members.items():
            if k in drifted:continue
            updated=changed(prior,m)
            if not updated or any(name.split('.')[0] not in POLICY_LAYERS for name in updated):
                raise ValueError('Wrong layers updated')
            name=args.id+'-'+k
            dest=ROOT/name
            dest.mkdir(exist_ok=True)
            weights=dest/'model.pt'
            stamp=dict(version=VERSION,treatment=k,source=args.id,manifest=manifest,parent=info['hash'],
                       config=asdict(prior.config),order=order.hexdigest(),updated=updated)
            if (dest/'manifest.json').exists() and read(dest/'manifest.json')!=stamp:
                raise ValueError('Destination is already used')
            save(dest/'manifest.json',stamp)
            identity=digest(dest/'manifest.json')
            if not (dest/'complete.json').exists():
                store(weights,dict(modelVersion=MODEL,schema=SCHEMA,config=asdict(prior.config),vocabHash=vocab,
                    manifest=identity,model=m.state_dict(),valueTemperature=temp,epochs=1))
            fresh,code,t=load_net(weights,device)
            if code!=vocab or t!=temp or changed(fresh,m):raise ValueError('Checkpoint mismatch')
            validation=validate(fresh,val,args.batch,device,temp,ci=True)
            diagnostics=dict(zip(['gradientLoss','teacherKL','priorKL','entropy','clipped','ratio','gradNorm'],
                                 [x/used for x in sums[k]]))
            result=dict(hash=digest(weights),file=str(weights),manifest=identity,steps=done,parameters=sum(p.numel() for p in m.parameters()),
                       trainingRows=used,trainingGames=len(games),epochs=1,training=diagnostics,
                       order=order.hexdigest(),validation=validation,drift=history[-1]['held'][k])
            save(dest/'complete.json',result)
            out[name]=dict(hash=result['hash'],training=diagnostics,drift=result['drift'])
        save(run/'complete.json',dict(manifest=manifest,models=out,drifted=drifted,order=order.hexdigest(),
           maxLogProbabilityError=error[0],maxValueError=error[1],advantageMean=mean,advantageStd=std,
           games=len(games),decisions=used,updates=done,seconds=seconds()))
        report('Egen policy · validering klar',True,metrics=[
            ['Matcher',len(games)],['Egna beslut',used],['Godkända modeller',len(out)],['Stoppade',len(drifted)]])
        print(args.id,used,error,out,drifted,flush=True)
    except BaseException:
        report('Avbruten · kontrollera logg',failed=True)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('id')
    parser.add_argument('--train',nargs='+',required=True)
    parser.add_argument('--response',action='store_true',help='Use only independent actor trajectories, without an external teacher')
    parser.add_argument('--parent',default='E7-Edge')
    parser.add_argument('--val',default='C5b-data-held2')
    parser.add_argument('--seed',type=int,default=809413)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--batch',type=int,default=192)
    parser.add_argument('--lr',type=float,default=.00002)
    parser.add_argument('--clip',type=float,default=.15)
    parser.add_argument('--kl',type=float,default=.25)
    parser.add_argument('--lam',type=float,default=.9)
    parser.add_argument('--drift',type=float,default=.05)
    train(parser.parse_args())
