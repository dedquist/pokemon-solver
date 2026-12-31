"""Local binary inference endpoint for the U19 replay harness only."""
import sys,struct,json,time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'cts2'))
from pool_score import Pool
from network import torch,ContextNet,blank,assign,value_logit
from network import SCHEMA,np
from preview_policy import PREVIEW
import os

from u19_slots import compact,actions

def forward(net,t,tokens,links,foe,*packed):
    h=net.encode(tokens)
    v=(value_logit(torch.cat([head(h[:,0]) for head in net.value],-1).float())/t).sigmoid()[:,None]
    return v,actions(net,h,links,tokens,foe,*packed) if packed else net.actions(h,links,tokens,foe)

def inference(pool,name,net,t,b):
    shape=(len(b),max(len(x[1]) for x in b),max(len(x[2]) for x in b))
    use=os.environ.get('U19_CAPTURE')=='1' and shape[0]<=128 and shape[1]<=112 and shape[2]<=192
    if use:
        sizes=(2,4,8,16,32,48,64,96,128) if os.getenv('U19_BUCKETS')=='1' else (8,32,64,128)
        shape=(next(n for n in sizes if n>=shape[0]),112,192)
    inputs=blank(*shape)
    for j,(_,tokens,links,row) in enumerate(b):assign(inputs,j,tokens,links,row)
    packed=compact(inputs[1],os.environ.get('U19_TIGHT')=='1') if os.environ.get('U19_SLOTS')=='1' else ()
    if getattr(pool,'trace',None):
        sizes=[len(x[1]) for x in b]
        pool.trace.write(json.dumps([name,len(b),sum(sizes),sum(n*n for n in sizes),sum(len(x[2]) for x in b),*shape,
            len(packed[2]) if len(packed)==4 else shape[0]*shape[2],net.config.width,net.config.layers])+'\n')
    payload=[torch.from_numpy(a) for a in (*inputs[:3],*packed)]
    if not use:
        return forward(net,t,*(a.to(pool.device,non_blocking=True) for a in payload))
    key=(name,shape,tuple(a.shape for a in packed))
    if key not in pool.graphs:
        static=[a.to(pool.device) for a in payload]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):forward(net,t,*static)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            result=forward(net,t,*static)
        pool.graphs[key]=(static,graph,result)
    static,graph,result=pool.graphs[key]
    for dst,src in zip(static,payload):dst.copy_(src,non_blocking=True)
    graph.replay()
    return result[0][:len(b)],result[1][:len(b)]

@torch.inference_mode()
def evaluate(pool,meta,raw):
    groups=defaultdict(list)
    offset=0
    for i,(net,version,vocab,n,m,foe,sets) in enumerate(meta):
        if n<=0 or n%80 or m<0 or m%32:raise ValueError('Shape')
        tokens=np.frombuffer(raw,'<i2',n//2,offset).reshape(-1,40)
        links=np.frombuffer(raw,'<i2',m//2,offset+n).reshape(-1,16)
        offset+=n+m
        preview=net in pool.bring
        if version!=(PREVIEW if preview else SCHEMA) or vocab!=(pool.bring if preview else pool.models)[net][1]:
            raise ValueError('Feature contract')
        if preview and (m or len(tokens)!=36):raise ValueError('Preview')
        groups[net].append((i,tokens,links,dict(foe=foe,sets=sets)))
    if offset!=len(raw):raise ValueError('Incomplete frame')
    results=[None]*len(meta)
    pending=[]
    for name,b in groups.items():
        preview=name in pool.bring
        if preview:
            net,_=pool.bring[name]
            tokens=torch.from_numpy(np.stack([x[1] for x in b])).to(pool.device,non_blocking=True)
            z=net(tokens)[:,net.order]
            v=z.new_full((len(b),1),.5)
        else:
            net,_,t=pool.models[name]
            if type(net) is not ContextNet:raise ValueError('Expected CTS actor')
            v,z=inference(pool,name,net,t,b)
        pending.append((b,preview,torch.cat([v,z],1).contiguous()))
    for b,preview,x in pending:
        arr=x.cpu().numpy()
        if arr.dtype!=np.float32:raise ValueError('Precision')
        for (i,_,links,_),row in zip(b,arr):
            n=len(row)-1 if preview else len(links)
            results[i]=struct.pack('<I',n)+row[:n+1].tobytes()
    return b''.join(results)

if __name__=='__main__':
    torch.set_num_threads(1)
    pool=Pool(sys.argv[1],sys.argv[2])
    pool.graphs={}
    if os.environ.get('U19_SHAPES')=='1':
        from pathlib import Path
        pool.trace=Path(sys.argv[1]).with_name('shapes.jsonl').open('x',buffering=1)
    f=sys.stdin.buffer
    def frame():
        prefix=f.read(12)
        if not prefix:return None
        idx,h,n=struct.unpack('<III',prefix)
        if h>4e6 or n>64e6:raise ValueError('Bad size')
        meta=json.loads(f.read(h))
        raw=f.read(n)
        if len(raw)!=n:raise EOFError('Short frame')
        return idx,meta,raw
    def frames():
        if os.environ.get('U19_PIPELINE')!='1':
            yield from iter(frame,None)
            return
        from queue import Queue
        from threading import Thread
        q=Queue(1)
        def read():
            try:
                for item in iter(frame,None):q.put(item)
                q.put(None)
            except Exception as e:q.put(e)
        Thread(target=read,daemon=True).start()
        while (item:=q.get()) is not None:
            if isinstance(item,Exception):raise item
            yield item
    for idx,meta,raw in frames():
        start=time.perf_counter()
        values=evaluate(pool,meta,raw)
        sys.stdout.buffer.write(struct.pack('<IId',16+len(values),idx,1000*(time.perf_counter()-start))+values)
        sys.stdout.buffer.flush()
