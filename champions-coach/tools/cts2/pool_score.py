"""Score several frozen local networks in one CUDA context. Each query has its own model key."""
from collections import defaultdict
import hashlib
from pathlib import Path
import json
import sys
from network import torch,load_net,value_logit,decode_position,blank,assign
from score import load_model,decode,tensors
from preview_policy import load_preview,apply_preview


class Pool:
    def __init__(self,path,device):
        config=json.loads(Path(path).read_bytes())
        self.models={}
        self.bring={}
        self.device=device
        for name,cfg in config['frozen'].items():
            if cfg['kind']=='open':continue
            path=Path(cfg['path'])
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=cfg['hash']:raise ValueError('Unverified frozen policy')
            if cfg['kind']=='preview':
                self.bring[name]=load_preview(path,device)
            elif cfg['kind']=='legacy':
                self.models[name]=(load_model(path,device),None,1.)
            else:
                ck=torch.load(path,map_location='cpu',weights_only=True)
                if (cfg['kind']=='residual')!=bool(ck.get('correction')):raise ValueError('Wrong policy mode')
                self.models[name]=load_net(path,device)

    @torch.inference_mode()
    def apply(self,name,rows):
        if name in self.bring:
            return apply_preview(*self.bring[name],rows,self.device)
        net,vocab,t=self.models[name]
        if vocab is None:
            inputs,lengths=tensors(rows)
            value,logits=net(*(a.to(self.device) for a in inputs))
            y=value.sigmoid().tolist()
            return [dict(logits=z[:n],value=v) for v,z,n in zip(y,logits.tolist(),lengths)]
        decoded=[decode_position(r,vocab) for r in rows]
        inputs=blank(len(rows),max(len(t) for t,l in decoded),max(len(l) for t,l in decoded))
        for i,((tokens,links),row) in enumerate(zip(decoded,rows)):assign(inputs,i,tokens,links,row)
        z,values,replies,posterior=net(*(torch.from_numpy(a).to(self.device) for a in inputs))
        y=(value_logit(values)/t).sigmoid().tolist()
        policies=z.tolist()
        pred=posterior.softmax(-1).tolist() if any(r.get('belief') for r in rows) else None
        out=[]
        for i,r in enumerate(rows):
            item=dict(logits=policies[i][:len(decoded[i][1])],value=y[i])
            if r.get('belief'):
                item['posterior']=[pred[i][k][:len(s)] for k,s in enumerate(r['sets'])]
                item['reply']=replies[i].softmax(-1).tolist()
            out.append(item)
        return out

    def choose(self,rows):
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            # A requested numerical tie-break must have a fixed batch shape.
            tag=i if r['position'].get('singleton') else -1
            groups[(r['network'],tag)].append((i,r['position']))
        answers=[None]*len(rows)
        for (name,_),batch in groups.items():
            idx,positions=zip(*batch)
            out=self.apply(name,positions)
            if len(out)!=len(batch):raise ValueError('Wrong result count')
            for i,res in zip(idx,out):answers[i]=res
        return answers


if __name__=='__main__':
    torch.set_num_threads(1)
    pool=Pool(sys.argv[2],sys.argv[sys.argv.index('--device')+1])
    for line in sys.stdin:
        data=json.loads(line)
        print(json.dumps(dict(id=data['id'],rows=pool.choose(data['rows'])),allow_nan=False,separators=(',',':')),flush=True)
