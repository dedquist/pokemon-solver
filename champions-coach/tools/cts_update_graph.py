"""Fixed-shape CUDA replay for Long15 training. One optimizer update per original batch."""
import numpy as np
import torch

class ActorGraph:
    def __init__(self,net,opt,vocab,weight):
        self.net=net
        self.opt=opt
        self.vocab=vocab
        self.weight=weight
        self.graphs={}
        self.captured=0
        self.direct=0
        self.stream=torch.cuda.Stream()

    def backward(self,tokens,links,foe,sets,meta):
        from network import value_logit
        self.opt.zero_grad(set_to_none=False)
        # Frozen auxiliary objectives have no gradients. Keep the same encoder,
        # actor and critics, masks and normalization as the eager trainer.
        h=self.net.encode(tokens)
        v=torch.cat([head(h[:,0]) for head in self.net.value],-1).float()
        z=self.net.actions(h,links,tokens,foe)
        mask=torch.arange(z.size(1),device=z.device)[None,:]>=meta[:,0,None]
        z=z.masked_fill(mask,-torch.inf)
        y,adv,old=meta[:,1],meta[:,2],meta[:,3]
        pick=meta[:,4].long()
        logp=z.log_softmax(-1).gather(1,pick[:,None]).flatten()
        ratio=logp.exp()/old.clamp_min(1.e-12)
        value_loss=torch.nn.functional.binary_cross_entropy_with_logits(value_logit(v).flatten(),y)
        cols=meta[:,5:9].long()
        q=meta[:,9:13]
        logits=z.gather(1,cols).masked_fill(q<0,-1.e4)
        teacher=(logits.detach()+q/.1).softmax(-1)
        # Rows without targets contribute zero and stay in the denominator.
        search=-(teacher*logits.log_softmax(-1)).sum(1).masked_fill(q[:,0]<0,0.).mean()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.25*value_loss+self.weight*search
        loss.backward()

    def step(self,rows):
        from network import assign,blank,decode_position
        decoded=[decode_position(r['position'],self.vocab) for r in rows]
        m=max(len(x) for x,y in decoded)
        n=max(len(y) for x,y in decoded)
        size=len(rows)
        capture=size==32 and m<=112 and n<=384
        if capture:
            m=112
            n=192 if n<=192 else 256 if n<=256 else 384
        shape=(size,m,n)
        arr=blank(*shape)
        meta=np.zeros((size,13),dtype=np.float32)
        meta[:,9:]=-1.e4
        for i,((tokens,links),r) in enumerate(zip(decoded,rows)):
            assign(arr,i,tokens,links,r['position'])
            meta[i,:5]=len(links),r['score'],r['gae'],r['probability'],r['action']
            t=r.get('target')
            if t:
                w=len(t['actions'])
                if not 2<=w<=4 or len(t['values'])!=w:raise ValueError('Bad label width')
                meta[i,5:5+w]=t['actions']
                meta[i,9:9+w]=t['values']
        data=tuple(torch.from_numpy(a) for a in (*arr,meta))
        if not capture:
            self.backward(*(a.to('cuda',non_blocking=True) for a in data))
            self.direct+=1
        else:
            if shape not in self.graphs:
                static=tuple(a.to('cuda') for a in data)
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    for _ in range(2):self.backward(*static)
                torch.cuda.current_stream().wait_stream(self.stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=self.stream):self.backward(*static)
                self.graphs[shape]=(graph,static)
            graph,static=self.graphs[shape]
            for a,x in zip(static,data):a.copy_(x,non_blocking=True)
            graph.replay()
            self.captured+=1
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
