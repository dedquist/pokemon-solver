"""Long15 only. Preserve the frozen arena scorer and expose inference batch sizes."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'cts2'))
from pool_score import Pool,torch
from network import ContextNet,decode_position,blank,assign,value_logit

class PlayPool(Pool):
    def __init__(self,path,device,fast,graph=False):
        super().__init__(path,device)
        self.fast=fast
        self.stats=dict(calls=0,groups=0,positions=0,small=0,ms=0,replays=0)
        self.graphs={}
        self.stream=torch.cuda.Stream() if graph else None

    @staticmethod
    def predict(net,temp,tokens,links,foe):
        h=net.encode(tokens)
        v=torch.cat([head(h[:,0]) for head in net.value],-1).float()
        y=(value_logit(v)/temp).sigmoid()
        z=net.actions(h,links,tokens,foe)
        return torch.cat((y[:,None],z),1)

    def replay(self,key,net,temp,args):
        if key not in self.graphs:
            static=tuple(a.to(self.device) for a in args)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(2):self.predict(net,temp,*static)
            torch.cuda.current_stream().wait_stream(self.stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=self.stream):output=self.predict(net,temp,*static)
            self.graphs[key]=(static,graph,output)
        static,graph,output=self.graphs[key]
        for dst,src in zip(static,args):dst.copy_(src,non_blocking=True)
        graph.replay()
        self.stats['replays']+=1
        return output

    @torch.inference_mode()
    def apply(self,name,rows):
        self.stats['groups']+=1
        self.stats['positions']+=len(rows)
        self.stats['small']+=int(len(rows)<=8)
        if not self.fast or name not in self.models or any(r.get('belief') or r.get('singleton') for r in rows):
            return super().apply(name,rows)
        net,vocab,temp=self.models[name]
        if type(net) is not ContextNet:return super().apply(name,rows)
        decoded=[decode_position(r,vocab) for r in rows]
        size,m,n=len(rows),max(len(t) for t,l in decoded),max(len(l) for t,l in decoded)
        capture=self.stream is not None and m<=112 and n<=192 and size<=(64 if name=='actor' else 8)
        if capture:
            size=8 if size<=8 else 32 if size<=32 else 64
            m,n=112,192
        inputs=blank(size,m,n)
        for i,((tokens,links),row) in enumerate(zip(decoded,rows)):assign(inputs,i,tokens,links,row)
        args=tuple(torch.from_numpy(a) for a in inputs[:3])
        if capture:out=self.replay((name,size),net,temp,args)
        else:out=self.predict(net,temp,*(a.to(self.device,non_blocking=True) for a in args))
        # One synchronization for both outputs. No reply or set predictions requested.
        packed=out[:len(rows),:max(len(l) for t,l in decoded)+1].tolist()
        return [dict(logits=x[1:1+len(l)],value=x[0]) for x,(_,l) in zip(packed,decoded)]

def main():
    torch.set_num_threads(1)
    path=Path(sys.argv[2])
    opts=json.loads(path.read_bytes())['localPerf']
    pool=PlayPool(path,sys.argv[sys.argv.index('--device')+1],opts.get('fast'),opts.get('graph'))
    for line in sys.stdin:
        data=json.loads(line)
        start=time.perf_counter()
        answers=pool.choose(data['rows'])
        stats=pool.stats
        stats['calls']+=1
        stats['ms']+=(time.perf_counter()-start)*1000
        if opts.get('profile') and stats['calls']%40==0:
            (path.parent/'batch-profile.json').write_text(json.dumps(stats))
        print(json.dumps(dict(id=data['id'],rows=answers),allow_nan=False,separators=(',',':')),flush=True)
if __name__=='__main__':main()
