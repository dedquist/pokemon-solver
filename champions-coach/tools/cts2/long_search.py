"""S27. Select a matched pair by held search cross-entropy, without arena feedback."""
from distill_search import (ROOT,collect,load_net,torch,read,digest,verified,save,store,
    copy,time,inputs,signals,grouped,asdict,MODEL,SCHEMA,Path,shutil)

def main():
    parent=ROOT/'S17-Search'
    h=digest(parent/'model.pt')
    assert h==read(parent/'complete.json')['hash']
    ref,vocab,temp=load_net(parent/'model.pt','cuda')
    ref.eval().requires_grad_(False)
    plan=ROOT/'S27-01'
    hashes={}
    def dataset(name,split,count):
        src=ROOT/name
        end=read(src/'complete.json')
        hashes[name]=digest(src/'complete.json')
        spec=verified(src/'manifest.json',end['manifest'])
        cfg=spec['config']
        assert cfg['plan']=='S27-01' and cfg['split']==split and cfg['offset']==0 and end['attempted']==count
        schedule=verified(plan/(split+'.json'),spec['schedule'])[:count]
        teams={r['seed']:{tuple(sorted(m['species'] for m in t)) for t in r['teams']} for r in schedule}
        return collect(src,vocab,h),teams
    rows,teams=dataset('S27-source','train01',16384)
    val,held=dataset('S27-validation','train02',512)
    used=set().union(*teams.values())
    assert not teams.keys()&held.keys()
    val=[r for r in val if held[r['seed']].isdisjoint(used)]
    assert len(val)>200 and len(rows)>10000
    seed=782693
    epochs=10
    size=128
    steps=(len(rows)+size-1)//size
    folder=ROOT/'S27'
    folder.mkdir()
    files={}
    for script in ('long_search','distill_search','pair_update','network','results','train_student'):
        f=Path(__file__).with_name(script+'.py')
        shutil.copyfile(f,folder/f.name)
        files[script]=digest(f)
    spec=dict(parent=h,source=hashes,config=asdict(ref.config),seed=seed,code=files,
              batch=size,epochs=epochs,patience=3,lr=.00008,kl=.25,trainingRows=len(rows),validationRows=len(val))
    save(folder/'manifest.json',spec)
    fingerprint=digest(folder/'manifest.json')
    start=time.time()
    models={}
    for name in ['Control','Search']:
        net=copy.deepcopy(ref)
        for layer in ('slot','pair','local','kind','location','gimmick','reference','intention','obstacle','relative','exchange','merge'):
            if (m:=getattr(net,layer,None)) is not None:m.requires_grad_(True)
        params=[p for p in net.parameters() if p.requires_grad]
        models[name]=(net,params,torch.optim.AdamW(params,lr=spec['lr'],weight_decay=0))
    def loss(net,x,b,key):
        z,_,kl=signals(net,ref,x)
        width=max(len(r['indices']) for r in b)
        def padded(field,fill):
            return torch.tensor([list(r[field])+[fill]*(width-len(r[field])) for r in b],device='cuda')
        idx=padded('indices',-1)
        logits=z.gather(1,idx.clamp_min(0)).masked_fill(idx<0,-1e9)
        ce=-(padded(key,0.)*logits.log_softmax(1)).sum(1)
        return ce,kl
    def report(done,finished=False):
        save(folder/'status.json',dict(label='S27',phase='Klar' if finished else 'S27 CTS dragpolicy',
            done=done,total=done if finished else steps*epochs,unit='uppdateringar per modell',
            updated=time.time(),seconds=time.time()-start,finished=finished,
            metrics=[['Träningsbeslut',len(rows)],['Validering',len(val)],['Bästa epok',best]]))
    best=0
    score=float('inf')
    history=[]
    for epoch in range(1,epochs+1):
        for j,b in enumerate(grouped(rows,size,seed+epoch),1):
            if (folder/'STOP').exists():return
            x=inputs(b,'cuda')
            for name,(net,params,opt) in models.items():
                ce,kl=loss(net,x,b,'prior' if name=='Control' else 'prob')
                opt.zero_grad()
                (ce.mean()+spec['kl']*kl.mean()).backward()
                torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
                opt.step()
            if j%10==1:report((epoch-1)*steps+j)
        with torch.no_grad():
            metrics={}
            for name,(net,_,_) in models.items():
                a=torch.cat([torch.stack(loss(net,inputs(b,'cuda'),b,'held'),1) for b in grouped(val,size,seed)]).mean(0)
                metrics[name]=a.tolist()
        history.append(metrics)
        save(folder/'history.json',history)
        print(epoch,metrics,flush=True)
        ce,kl=metrics['Search']
        if kl>.15:break
        if ce<score-.0001:
            best,score=epoch,ce
            for name,(net,_,_) in models.items():
                store(folder/(name+'.pt'),dict(model=net.state_dict(),modelVersion=MODEL,schema=SCHEMA,
                    config=asdict(net.config),vocabHash=vocab,valueTemperature=temp,epochs=best,manifest=fingerprint))
        if epoch-best>=spec['patience']:break
    if not best:raise ValueError('No valid epoch')
    for name in models:
        dest=ROOT/('S27-'+name)
        dest.mkdir()
        shutil.copyfile(folder/'manifest.json',dest/'manifest.json')
        path=dest/'model.pt'
        shutil.copyfile(folder/(name+'.pt'),path)
        load_net(path,'cuda')
        save(dest/'complete.json',dict(hash=digest(path),manifest=fingerprint,steps=steps*best,trainingRows=len(rows)))
    save(folder/'complete.json',dict(manifest=fingerprint,best=best,epochs=len(history),steps=steps*best,seconds=time.time()-start))
    report(steps*len(history),True)

if __name__=='__main__':main()
