"""One local worker, durable FIFO. Only predefined self-play jobs, never shell commands."""
import argparse,sys,sqlite3,json,os,time,subprocess,hashlib,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
Q=ROOT/'runs'/'training-queue'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_bytes())
def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
    os.replace(tmp,f)

def train(path,cfg,device):
    sys.path.insert(0,str(ROOT/'tools/cts2'))
    from network import torch,load_net,decode_position,blank,assign,value_logit
    from preview_policy import load_preview,decode
    import numpy as np
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    games=[g for i in range(0,cfg['count'],16) for g in load(path/f'block-{i}.json')['games'] if g]
    if len(games)<cfg['count']*.9:raise ValueError('Too many rejected games')
    results=dict(games=len(games),rejected=cfg['count']-len(games),mode=cfg['mode'],seed=cfg['seed'])
    for key in ['P2','actor']:
        source=Path(cfg['frozen'][key]['path'])
        assert sha(source)==cfg['frozen'][key]['hash']
        ck=torch.load(source,map_location='cpu',weights_only=True)
        preview=key=='P2'
        if preview:net,vocab=load_preview(source,device)
        else:net,vocab,_=load_net(source,device)
        # Keep dropout disabled so the first probability matches the behavior distribution.
        net.eval()
        opt=torch.optim.AdamW(net.parameters(),lr=1.e-5)
        rows=[r for g in games for r in g if r['preview']==preview]
        random.shuffle(rows)
        if not rows:raise ValueError('No decisions')
        steps=0
        for start in range(0,len(rows),32):
            if (Q/'PAUSE').exists():return False
            batch=rows[start:start+32]
            data=[r['position'] for r in batch]
            value_loss=0
            if preview:
                h=net(torch.from_numpy(np.stack([decode(r,vocab) for r in data])).to(device))
                z=h[:,net.order]
            else:
                decoded=[decode_position(r,vocab) for r in data]
                inputs=blank(len(batch),max(len(t) for t,l in decoded),max(len(l) for t,l in decoded))
                for i,((tokens,links),row) in enumerate(zip(decoded,data)):assign(inputs,i,tokens,links,row)
                z,v,_,_=net(*(torch.from_numpy(a).to(device) for a in inputs))
                mask=torch.arange(z.size(1),device=device)[None,:]>=torch.tensor([len(l) for t,l in decoded],device=device)[:,None]
                z=z.masked_fill(mask,-torch.inf)
                y=torch.tensor([r['score'] for r in batch],device=device,dtype=torch.float32)
                value_loss=torch.nn.functional.binary_cross_entropy_with_logits(value_logit(v).flatten(),y)
            pick=torch.tensor([r['action'] for r in batch],device=device)
            logp=z.log_softmax(-1).gather(1,pick[:,None]).flatten()
            advantage=torch.tensor([r['score']-r['value'] for r in batch],device=device)
            old=torch.tensor([r['probability'] for r in batch],device=device)
            ratio=logp.exp()/old.clamp_min(1.e-12)
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()+.25*value_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            steps+=1
        updated={k:ck[k] for k in ('modelVersion','schema','config','vocabHash','options','valueTemperature','version') if k in ck}
        updated['model']={k:t.detach().cpu() for k,t in net.state_dict().items()}
        target=path/(key+'.pt')
        torch.save(updated,target)
        (load_preview if preview else load_net)(target,'cpu')
        results[key]=dict(hash=sha(target),steps=steps,rows=len(rows))
    save(path/'complete.json',results)
    return True

def execute(job,args):
    number,mode,count,seed,offset,parent=job
    path=Q/str(number);path.mkdir(exist_ok=True)
    spec=path/'job.json'
    if not spec.exists():
        frozen={}
        for key,label in [('actor','S27-Search'),('P2','P2')]:
            if parent:
                base=Q/str(parent)
                ref=load(base/'complete.json')
                assert ref['mode']==mode
                source=base/(key+'.pt')
                code=ref[key]['hash']
            else:
                base=ROOT/'runs/cts2'/label
                source=base/'model.pt'
                code=load(base/'complete.json')['hash']
            assert sha(source)==code
            frozen[key]=dict(path=str(source),hash=code,kind='preview' if key=='P2' else 'context')
        save(spec,dict(version=1,frozen=frozen,mode=mode,seed=seed,offset=offset,count=count,parent=parent))
    cfg=load(spec)
    with (path/'run.log').open('ab') as log:
        subprocess.run([args.bun,'run','tools/ots_play.ts',sys.executable,str(path),args.device],check=True,cwd=ROOT,stdout=log,stderr=log)
    if (Q/'PAUSE').exists():return False
    return train(path,cfg,args.device)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['add','work','pause','resume','status','retry'])
    parser.add_argument('--mode',choices=['OTS','CTS'],default='OTS')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--count',type=int,default=128)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--parent',type=int)
    parser.add_argument('--id',type=int)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--bun',default='bun')
    a=parser.parse_args()
    Q.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(Q/'queue.sqlite',timeout=10,isolation_level=None)
    db.execute("CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY,mode TEXT,count INTEGER,seed INTEGER,offset INTEGER,parent INTEGER,state TEXT DEFAULT 'queued',UNIQUE(mode,seed))")
    if a.action=='add':
        if not a.seed or not 1<=a.seed<2**31 or a.offset<0 or a.count<1:parser.error('Invalid seed, count or offset')
        if a.parent and not db.execute('SELECT id FROM jobs WHERE id=? AND mode=?',(a.parent,a.mode)).fetchone():parser.error('Unknown parent')
        print(db.execute('INSERT INTO jobs(mode,count,seed,offset,parent) VALUES (?,?,?,?,?)',(a.mode,a.count,a.seed,a.offset,a.parent)).lastrowid)
    elif a.action=='pause':(Q/'PAUSE').touch()
    elif a.action=='status':
        print('paused' if (Q/'PAUSE').exists() else 'enabled',db.execute('SELECT * FROM jobs ORDER BY id').fetchall())
    else:
        import msvcrt
        with (Q/'worker.lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if a.action=='retry':
                db.execute("UPDATE jobs SET state='queued' WHERE id=? AND state='failed'",(a.id,))
                return
            if a.action=='resume':(Q/'PAUSE').unlink(missing_ok=True)
            db.execute("UPDATE jobs SET state='queued' WHERE state='running'")
            while not (Q/'PAUSE').exists():
                if (ROOT/'runs/cts2/Round01/running.pid').exists():
                    time.sleep(20)
                    continue
                job=db.execute("SELECT id,mode,count,seed,offset,parent FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
                if not job:return
                if job[-1] and not (Q/str(job[-1])/'complete.json').exists():raise RuntimeError('Parent not completed')
                db.execute("UPDATE jobs SET state='running' WHERE id=?",(job[0],))
                try:
                    done=execute(job,a)
                except BaseException:
                    db.execute("UPDATE jobs SET state='failed' WHERE id=?",(job[0],))
                    raise
                db.execute('UPDATE jobs SET state=? WHERE id=?',('done' if done else 'queued',job[0]))
                if not done:return
if __name__=='__main__':main()
