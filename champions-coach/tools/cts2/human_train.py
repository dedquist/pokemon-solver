"""Head-only adaptation from disjoint public players, with a sealed comparison on unseen games."""
import argparse
import base64
import collections
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import time

from network import torch,np,blank,assign,load_net,SCHEMA,MODEL,value_logit
from student_data import reductions
from student_metrics import match_scores,calibrate,interval
from results import ROOT,read,verified,digest,save
from train_student import store


def subset(path,section,vocab):
    counts=read(path/'complete.json')
    spec=verified(path/'manifest.json',counts['manifest'])
    if spec['vocabHash']!=vocab or spec['version']!=SCHEMA:raise ValueError('Different entities')
    meta=counts['results'][section]
    file=path/(section+'.jsonl')
    if digest(file)!=meta['hash']:raise ValueError('Public targets changed')
    games=collections.defaultdict(list)
    for line in file.read_bytes().splitlines():
        r=json.loads(line)
        if 'links' in r or 'selected' in r or 'actions' in r:raise ValueError('No guessed choices')
        r['x']=np.frombuffer(base64.b64decode(r.pop('tokens'),validate=True),dtype='<i2').reshape(-1,40)
        games[r['pair']].append(r)
    if set(games)!=set(spec['groups'][section]) or not games:raise ValueError('Wrong held matches')
    if section!='legacyDev' and meta['open']:raise ValueError('Open sheet found')
    return games


def tensors(batch,device):
    n=len(batch)
    inputs=blank(n,max(len(r['x']) for r in batch),1)
    # A dummy "pass" is used only to size the output. There is deliberately
    # no policy loss or imitation objective on public replay records.
    pad=np.zeros((1,16),np.int16)
    pad[:,3]=3
    nxt=np.zeros((n,2),np.int64)
    compatible=np.zeros((n,6,7),np.bool_)
    for i,r in enumerate(batch):
        assign(inputs,i,r['x'],pad,r)
        nxt[i]=r['next']
        for k,options in enumerate(r['compatible']):
            if options:compatible[i,k,:len(options)-1]=options[:-1]
    variable=lambda a:torch.from_numpy(a).to(device)
    inputs=tuple(map(variable,inputs))
    targets=(torch.ones(n,1,device=device),torch.tensor([row['y'] for row in batch],dtype=torch.float32,device=device),
             variable(nxt),variable(compatible),torch.ones(n,4,device=device),None)
    return inputs,targets


def extract(model,rows,device):
    inputs,y=tensors(rows,device)
    out=model(*inputs)
    _,v,_,moves,ok,sets,known=reductions(out,y,inputs[3])
    return value_logit(out[1]),y[1],v,moves,ok,sets,known,(out[2].argmax(-1)==y[2])&ok


def fit_heads(net,games,seed,device,epochs=5):
    trainable=('value.','next_move.','set_adjust.')
    unchanged={k:x.detach().clone() for k,x in net.named_parameters() if not k.startswith(trainable)}
    for k,p in net.named_parameters():p.requires_grad_(k.startswith(trainable))
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.0003,weight_decay=.01)
    rng=random.Random(seed)
    keys=sorted(games)
    logs=[]
    for epoch in range(epochs):
        net.train()
        rng.shuffle(keys)
        progress=[]
        for i in range(0,len(keys),8):
            group=keys[i:i+8]
            rows=[r for k in group for r in games[k]]
            scale=torch.tensor([1/(len(group)*len(games[r['pair']])) for r in rows],device=device)
            opt.zero_grad(set_to_none=True)
            _,_,v,moves,ok,sets,known,_=extract(net,rows,device)
            reply=(moves.sum(1)/ok.sum(1).clamp_min(1))
            hidden=(sets.sum(1)/known.sum(1).clamp_min(1))
            loss=((v+.15*reply+.03*hidden)*scale).sum()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            progress.append([loss.item(),norm.item()])
        logs.append(dict(epoch=epoch+1,loss=float(np.mean(progress,axis=0)[0])))
    if any(not torch.equal(p,unchanged[k]) for k,p in net.named_parameters() if k in unchanged):
        raise ValueError('Action policy was modified')
    return logs


@torch.inference_mode()
def measure(net,games,device,temp=None):
    rows=[r for k in sorted(games) for r in games[k]]
    net.eval()
    parts=[]
    for i in range(0,len(rows),96):
        logp,y,_,moves,ok,sets,known,correct=extract(net,rows[i:i+96],device)
        parts.append(torch.stack([y,logp,moves.sum(-1),ok.sum(-1),sets.sum(-1),known.sum(-1),correct.sum(-1)],-1).cpu().numpy())
    y,l,loss,count,setloss,labels,hits=np.concatenate(parts).astype(np.float64).T
    _,group=np.unique([r['pair'] for r in rows],return_inverse=True)
    if temp is None:temp=calibrate(y,l,group)
    raw=match_scores(y,l,group,1.)
    adjusted=match_scores(y,l,group,temp)
    def by_game(sums,counts):
        x=np.bincount(group,sums)
        n=np.bincount(group,counts)
        return x[n>0]/n[n>0]
    unit=dict(rawBrier=raw[0],rawLogLoss=raw[1],brier=adjusted[0],logLoss=adjusted[1],replyNLL=by_game(loss,count),
        accuracy=by_game(hits,count),setNLL=by_game(setloss,labels))
    summary=dict(matches=len(games),rows=len(rows),replies=int(count.sum()),sets=int(labels.sum()),temperature=temp,
                 **{k:interval(x) for k,x in unit.items() if len(x)})
    return summary,unit


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device=args.device
    source=ROOT/args.parent
    data=ROOT/args.data
    run=ROOT/args.id
    if (run/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    run.mkdir(exist_ok=True)
    parent=read(source/'complete.json')
    path=source/'model.pt'
    if digest(path)!=parent['hash']:raise ValueError('Parent weights changed')
    before,vocab,t=load_net(path,device)
    after,v,_=load_net(path,device)
    code=run/'source'
    code.mkdir(exist_ok=True)
    started=time.monotonic()
    files={}
    for name in ['human_train.py','network.py','student_data.py','student_metrics.py','results.py','train_student.py']:
        script=Path(__file__).with_name(name)
        if not (code/name).exists():shutil.copyfile(script,code/name)
        files[name]=digest(script)
        if digest(code/name)!=files[name]:raise ValueError('Changed code')
    plan=dict(source=files,parent=parent['hash'],data=digest(data/'complete.json'),training='fixed-encoder-heads-only',
              args=vars(args),metric='equally weighted games / mirrored player views / paired game bootstrap')
    if (run/'manifest.json').exists() and read(run/'manifest.json')!=plan:raise ValueError('Analysis changed')
    save(run/'manifest.json',plan)
    def report(step,message,finished=False):
        status=dict(label=args.id,phase=message,unit='steg',done=step,total=3,updated=time.time(),seconds=time.monotonic()-started,
            preview='CTS · värde och synliga motdrag',finished=finished)
        save(run/'status.json',status)
    report(0,'Läser spelargrupper')
    train=subset(data,'train',vocab)
    calibration=subset(data,'calibration',vocab)
    dev=subset(data,'legacyDev',vocab)
    if set(train)&set(calibration) or set(dev)&(set(train)|set(calibration)):raise ValueError('Player split changed')
    report(1,'Anpassar värde och hjälphuvuden')
    history=fit_heads(after,train,args.seed,device,args.epochs)
    raw_before,_=measure(before,calibration,device)
    raw_after,_=measure(after,calibration,device)
    t0=raw_before['temperature']
    t1=raw_after['temperature']
    model=run/'model.pt'
    store(model,dict(modelVersion=MODEL,schema=SCHEMA,config=asdict(after.config),vocabHash=vocab,
                     model=after.state_dict(),valueTemperature=t1,manifest=digest(run/'manifest.json')))
    fresh,_,t2=load_net(model,device)
    if t1!=t2:raise ValueError('Wrong value head')
    report(2,'Kontrollerar fryst modell')
    def compare(rows):
        a,x=measure(before,rows,device,t0)
        b,y=measure(fresh,rows,device,t1)
        return dict(parent=a,heads=b,difference={k:interval(y[k]-v) for k,v in x.items() if len(v)})
    result=dict(manifest=digest(run/'manifest.json'),hash=digest(model),file=str(model),policyChanged=False,
                trainGames=len(train),epochs=history,calibration=dict(parent=raw_before,heads=raw_after),
                legacyDev=compare(dev))
    if args.evaluate:
        held=subset(data,'held',vocab)
        if set(held)&(set(train)|set(dev)|set(calibration)):raise ValueError('Held match leaked')
        result['held']=compare(held)
    result['seconds']=time.monotonic()-started
    save(run/'complete.json',result)
    report(3,'Hjälphuvuden utvärderade',True)
    print(args.id,result['hash'])
    for k in ('legacyDev','held'):
        if k not in result:continue
        print(k,result[k]['parent']['matches'],{m:(round(z['mean'],5),[round(a,5) for a in z['ci']])
              for m,z in result[k]['difference'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('parent')
    p.add_argument('data')
    p.add_argument('--seed',type=int,default=91998)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--evaluate',action='store_true')
    main(p.parse_args())
