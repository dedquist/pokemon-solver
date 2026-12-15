"""Compare policies with a second solve on independent simulation draws."""
import sys
from pathlib import Path
import numpy as np
from distill_search import ROOT,load_net,collect,inputs,digest,read,save,torch


@torch.no_grad()
def measure(net, rows):
    results=[]
    for start in range(0,len(rows),64):
        batch=rows[start:start+64]
        z=net(*inputs(batch,'cuda'))[0].cpu()
        for i,r in enumerate(batch):
            ids=r['indices']
            q=z[i,ids].softmax(0).numpy()
            best=int(z[i,:len(r['links'])].argmax())
            results.append([abs(q-r['held']).sum()/2,best==ids[np.argmax(r['held'])],
                            best not in ids,abs(q-r['prob']).sum()/2,
                            best!=ids[np.argmax(r['prior'])]])
    return dict(zip(('heldTV','heldTop','outside','fitTV','changed'),np.mean(results,axis=0).tolist()))


def main(series):
    folder=ROOT/series
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():raise FileExistsError(folder)
    parent='S17-Search'
    names=[parent,'S24-Control','S24-Search']+sys.argv[2:]
    hashes={n:digest(ROOT/n/'model.pt') for n in names}
    for n,h in hashes.items():
        if h!=read(ROOT/n/'complete.json')['hash']:raise ValueError(n)
    _,vocab,_=load_net(ROOT/parent/'model.pt','cpu')
    seen=set()
    out={}
    for src in ('S24-pilot','S24-source'):
        rows=collect(ROOT/src,vocab,hashes[parent])
        seeds={r['seed'] for r in rows}
        if seen&seeds:raise ValueError('Repeated pair')
        seen.update(seeds)
        metrics={'n':len(rows),'pairs':len(seeds)}
        for n in names:
            model,v,_=load_net(ROOT/n/'model.pt','cuda')
            if v!=vocab:raise ValueError(n)
            metrics[n]=measure(model.eval(),rows)
        fit=np.array([r['prob'] for r in rows])
        held=np.array([r['held'] for r in rows])
        metrics['solver']={'heldTV':float(abs(fit-held).sum(1).mean()/2),
                           'heldTop':float((fit.argmax(1)==held.argmax(1)).mean())}
        out[src]=metrics
        print(src,metrics)
    save(folder/'complete.json',dict(models=hashes,metrics=out,code=digest(Path(__file__))))


if __name__=='__main__':main(sys.argv[1])
