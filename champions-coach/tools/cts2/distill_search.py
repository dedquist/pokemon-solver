"""Paired CTS pilot. Fit conditional policies only on simulated alternatives."""
from dataclasses import asdict
from pathlib import Path
import argparse, copy, shutil, time
from network import torch, load_net, decode_position, MODEL, SCHEMA
from pair_update import grouped, inputs, signals
from results import ROOT, verified, read, digest, save
from train_student import store


def collect(source, vocab, parent_hash):
    final = read(source/'complete.json')
    meta = verified(source/'manifest.json', final['manifest'])
    cfg = meta['config']
    valid_split=(cfg['plan'],cfg['split']) in {('S6-01','train12'),('S27-01','train01'),('S27-01','train02')}
    if (not valid_split or meta['sheets'] != 'CTS' or
        meta['frozen'][cfg['arms'][0]['name']]['hash'] != parent_hash or
        not cfg['arms'][0]['search']['distill']):
        raise ValueError('Wrong source')
    data = []
    for part in final['parts']:
        for pair in verified(source/'parts'/part['file'], part['hash'])['rows']:
            games = pair['games'][0]
            if len(games)!=2 or any(g['score'] is None for g in games):
                continue
            for game in games:
                for d in game['measures'][0]:
                    if d['mode'] not in ('estimated-search','verified-search') or d.get('refused'):
                        continue
                    r = d['target']
                    t,l = decode_position(r['input'],vocab)
                    idx = r['indices']
                    if (len(l)!=len(r['menu']) or len(set(idx))!=len(idx) or
                        min(idx)<0 or max(idx)>=len(l) or d['hypotheses']<2):
                        raise ValueError('Invalid support')
                    for key in ('prior','prob'):
                        q = torch.tensor(r[key])
                        if len(q)!=len(idx) or not (q>=0).all() or abs(q.sum().item()-1)>1e-5:
                            raise ValueError('Invalid target')
                    data.append(dict(tokens=t,links=l,obs=r['input'],indices=idx,
                                     prior=r['prior'],prob=r['prob'],branches=d['branches'],
                                     held=d.get('heldPolicy'),seed=pair['seed']))
    return data


def train(series='S16'):
    seed,offset,count={'S16':(71354,0,512),'S17':(496283,512,8192),'S18':(731845,8768,2048),
                       'S24':(841237,10912,1376),'S25':(841237,10912,1376)}[series]
    source = ROOT/(('S24' if series=='S25' else series)+'-source')
    cfg=read(source/'manifest.json')['config']
    if (cfg['plan'],cfg['offset'],cfg['count'])!=('S6-01',offset,count) or read(source/'complete.json')['attempted']!=count:
        raise ValueError('Unexpected schedule or incomplete collection')
    parent = ROOT/('S17-Search' if series in ('S18','S24','S25') else 'S15-Both')
    h = digest(parent/'model.pt')
    if h!=read(parent/'complete.json')['hash']:
        raise ValueError('Parent changed')
    ref,vocab,temp = load_net(parent/'model.pt','cuda')
    ref.eval().requires_grad_(False)
    rows = collect(source,vocab,h)
    if not rows:
        raise ValueError('No eligible searches')
    print(len(rows),sum(r['branches'] for r in rows),flush=True)
    for name,key in [(series+'-Control','prior'),(series+'-Search','prob')]:
        folder = ROOT/name
        folder.mkdir()
        start = time.time()
        code = {}
        for script in ('distill_search','pair_update','network','results','train_student'):
            f = Path(__file__).with_name(script+'.py')
            shutil.copyfile(f,folder/f.name)
            code[script]=digest(f)
        save(folder/'manifest.json',dict(parent=h,source=digest(source/'complete.json'),
             code=code,config=asdict(ref.config),target=key,seed=seed))
        fingerprint = digest(folder/'manifest.json')
        model = copy.deepcopy(ref)
        for layer in ('slot','pair','local','kind','location','gimmick','reference'):
            if (m:=getattr(model,layer,None)) is not None:
                m.requires_grad_(True)
        if series=='S25':
            for layer in ('intention','obstacle','relative','exchange','merge'):
                getattr(model,layer).requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,lr=.00008,weight_decay=0)
        batches = grouped(rows,64,seed)
        for step,b in enumerate(batches,1):
            x = inputs(b,'cuda')
            z,base,kl = signals(model,ref,x)
            losses=[]
            for i,r in enumerate(b):
                ind=r['indices']
                target=torch.tensor(r[key],device='cuda')
                losses.append(-(target*z[i,ind].log_softmax(0)).sum())
            loss=torch.stack(losses).mean()+kl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            opt.step()
            save(folder/'status.json',dict(label=name,phase='CTS policy',done=step,
                 total=len(batches),updated=time.time(),unit='batch',finished=False))
        path=folder/'model.pt'
        store(path,dict(model=model.state_dict(),modelVersion=MODEL,schema=SCHEMA,
              config=asdict(model.config),vocabHash=vocab,valueTemperature=temp,epochs=1,manifest=fingerprint))
        loaded,_,_=load_net(path,'cuda')
        if any(not torch.equal(p,q) for p,q in zip(model.parameters(),loaded.parameters())):
            raise ValueError('Checkpoint mismatch')
        save(folder/'complete.json',dict(hash=digest(path),manifest=fingerprint,trainingRows=len(rows),
             steps=len(batches),seconds=time.time()-start))
        save(folder/'status.json',dict(label=name,phase='Klar',done=len(batches),
             total=len(batches),updated=time.time(),unit='batch',finished=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--series',choices=('S16','S17','S18','S24','S25'),default='S16')
    train(parser.parse_args().series)
