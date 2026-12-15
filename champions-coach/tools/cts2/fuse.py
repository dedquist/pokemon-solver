"""Bundle independently trained local policies with an explicit equal vote."""
import argparse
from pathlib import Path
import math
import shutil
import time
from results import ROOT,verified,digest,save,read
from network import torch,load_net,Vote
from train_student import store
from student_data import Records
from student_metrics import validate


def main(args):
    out=ROOT/args.id
    if not all(n.replace('-','').isalnum() for n in [args.id,*args.models]):raise ValueError('Invalid job')
    if not 2<=len(set(args.models))==len(args.models)<=6:raise ValueError('Invalid models')
    if out.exists():raise FileExistsError('Refuse to replace an existing bundle')
    torch.set_num_threads(2)
    torch.manual_seed(51213)
    start=time.monotonic()
    weights=args.weights or [1]*len(args.models)
    if len(weights)!=len(args.models) or not all(math.isfinite(w) and w>0 for w in weights):
        raise ValueError('Invalid weights')
    weights=[w/sum(weights) for w in weights]
    versions={}
    # The corrected Champions HP interval changes public features. It
    # cannot be reconstructed by clearing move range columns in older nets.
    for file in (('C5b-data-held2',) if args.champions else ('V2-data-held2','D3-data-held2')):
        d=ROOT/file
        m=verified(d/'manifest.json',read(d/'complete.json')['manifest'])
        versions[file]=m['vocabHash']
    if args.champions:
        plain=enhanced=versions['C5b-data-held2']
    else:
        plain=versions['V2-data-held2']
        enhanced=versions['D3-data-held2']
    members=[];parents={}
    for label in args.models:
        folder=ROOT/label
        end=read(folder/'complete.json')
        info=verified(folder/'manifest.json',end['manifest'])
        path=folder/'model.pt'
        if digest(path)!=end['hash']:raise ValueError('Altered model')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck.get('manifest')!=end['manifest'] or ck.get('correction') or ck['vocabHash'] not in (plain,enhanced):
            raise ValueError('Incompatible model')
        if ck['config']['history']!=24:raise ValueError('Wrong history length')
        aux=info['args']
        parents[label]=dict(hash=end['hash'],manifest=end['manifest'])
        members.append(dict(net=ck,reply=bool(aux.get('reply')),sets=bool(aux.get('sets'))))
    use_damage=any(m['net']['vocabHash']==enhanced for m in members)
    vocab=enhanced if use_damage else plain
    for m in members:m['strip']=m['net']['vocabHash']!=vocab
    val='C5b-data-held2' if args.champions else 'D3-data-held2' if use_damage else 'V2-data-held2'
    out.mkdir()
    (out/'source').mkdir()
    files={}
    for f in ('fuse.py','results.py','network.py','student_data.py','train_student.py','student_metrics.py'):
        path=Path(__file__).with_name(f)
        shutil.copyfile(path,out/'source'/f)
        files[f]=digest(path)
    config=dict(history=24,damage=use_damage,average=args.average,champions=args.champions)
    spec=dict(args=vars(args),config=config,files=files,parents=parents,weights=weights,
              validation=val,data=digest(ROOT/val/'complete.json'),vocabHash=vocab,version='cts-vote/1')
    save(out/'manifest.json',spec)
    manifest=digest(out/'manifest.json')
    file=out/'model.pt'
    store(file,dict(members=members,weights=weights,manifest=manifest,vocabHash=vocab,plain=plain,version=spec['version'],**config))
    model,code,t=load_net(file,args.device)
    if not isinstance(model,Vote) or code!=vocab:raise ValueError('Bundle verification failed')
    held=Records([val],{'validation'},51213)
    model.config=model.nets[0].config
    if held.vocab!=vocab:raise ValueError('Invalid features')
    metrics=validate(model,held,128,args.device,t,ci=True)
    total=sum(p.numel() for p in model.parameters())
    save(out/'complete.json',dict(hash=digest(file),manifest=manifest,validation=metrics,parameters=total,config=config,
                                  seconds=time.monotonic()-start,version=spec['version']))
    save(out/'status.json',dict(label=args.id,phase='Kombinerade nät verifierade',unit='nät',done=len(members),total=len(members),
                                 finished=True,updated=time.time(),seconds=time.monotonic()-start))
    print(args.id,'KL',metrics['kl'],'accuracy',metrics['argmaxAgreement'],'Brier',metrics['raw']['brier']['mean'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--weights',nargs='+',type=float)
    p.add_argument('--champions',action='store_true')
    p.add_argument('--average',choices=('logit','probability'),default='logit')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    main(p.parse_args())
