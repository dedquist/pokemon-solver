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
    for attempt in range(10):
        try:os.replace(tmp,f);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.025*(attempt+1))

def actor_gae(game,lam):
    """Undiscounted returns, next decision of the same seat, terminal reward once."""
    if not 0 <= lam <= 1:raise ValueError('Invalid lambda')
    future={}
    for row in reversed(game):
        if row['preview']:continue
        side=row['side']
        value=row['value']
        if not 0<=value<=1:raise ValueError('Expected probability')
        nxt,adv=future.get(side,(row['score'],0.))
        row['gae']=nxt-value+lam*adv
        future[side]=(value,row['gae'])

def balance(rows,enabled):
    counts=dict(behind=0,level=0,ahead=0)
    for r in rows:
        if r['regular']:counts[r['phase']]+=1
    n=sum(counts.values())
    if min(counts.values())<=0:raise ValueError('Need samples from all three phases')
    w={k:max(2/3,min(1.5,n/(3*c))) if enabled else 1. for k,c in counts.items()}
    norm=sum(w[k]*c for k,c in counts.items())/n
    w={k:x/norm for k,x in w.items()}
    for r in rows:
        if r['regular']:r['gae']*=w[r['phase']]
    return dict(counts=counts,weights=w)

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
    if 'gae_lambda' in cfg:
        results['gae_lambda']=cfg['gae_lambda']
        for game in games:actor_gae(game,cfg['gae_lambda'])
    if cfg.get('phase_balance'):
        if 'gae_lambda' not in cfg:raise ValueError('Phase balance requires GAE')
        results['phase_balance']=balance([r for g in games for r in g if not r['preview']],True)
    results['reply_weight']=cfg.get('reply_weight',0)
    if cfg.get('opposition')=='long':
        labels=[r['target'] for g in games for r in g if r.get('target')]
        if len(labels)<len(games)*.15:raise ValueError('Too few fully matched simulator targets')
        results.update(labels=len(labels),branches=sum(len(x['outcomes']) for x in labels),search_weight=cfg['search_weight'])
    results['observed']=sum(sum(bool(t) for t in r.get('next',[])) for g in games for r in g)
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
        if cfg.get('budget'):
            limit=cfg['budget'][key]
            if not 0<limit<=len(rows):raise ValueError('Bad matched budget')
            rows=rows[:limit]
        if not rows:raise ValueError('No decisions')
        steps=0
        for start in range(0,len(rows),32):
            if (Q/'PAUSE').exists():return False
            batch=rows[start:start+32]
            data=[r['position'] for r in batch]
            value_loss=reply_loss=search_loss=0
            if preview:
                h=net(torch.from_numpy(np.stack([decode(r,vocab) for r in data])).to(device))
                z=h[:,net.order]
            else:
                decoded=[decode_position(r,vocab) for r in data]
                inputs=blank(len(batch),max(len(t) for t,l in decoded),max(len(l) for t,l in decoded))
                for i,((tokens,links),row) in enumerate(zip(decoded,data)):assign(inputs,i,tokens,links,row)
                z,v,reply,_=net(*(torch.from_numpy(a).to(device) for a in inputs))
                if cfg.get('reply_weight'):
                    label=torch.tensor([r['next'] for r in batch],device=device)
                    if label.any():
                        reply_loss=torch.nn.functional.cross_entropy(reply.flatten(0,1),label.flatten(),ignore_index=0)
                mask=torch.arange(z.size(1),device=device)[None,:]>=torch.tensor([len(l) for t,l in decoded],device=device)[:,None]
                z=z.masked_fill(mask,-torch.inf)
                # Restricted policy improvement over jointly legal commands. Targets are never model features.
                selected=[(j,r['target']) for j,r in enumerate(batch) if r.get('target')]
                if selected:
                    width=max(len(t['actions']) for _,t in selected)
                    indices=torch.tensor([j for j,_ in selected],device=device)
                    cols=torch.tensor([t['actions']+[0]*(width-len(t['actions'])) for _,t in selected],device=device)
                    quality=torch.tensor([t['values']+[-1.e4]*(width-len(t['actions'])) for _,t in selected],device=device,dtype=torch.float32)
                    logits=z[indices].gather(1,cols).masked_fill(quality<0,-1.e4)
                    # Tilt the detached policy by the measured score, leaving ties neutral.
                    teacher=(logits.detach()+quality/.1).softmax(-1)
                    search_loss=-(teacher*logits.log_softmax(-1)).sum()/len(batch)
                y=torch.tensor([r['score'] for r in batch],device=device,dtype=torch.float32)
                value_loss=torch.nn.functional.binary_cross_entropy_with_logits(value_logit(v).flatten(),y)
            pick=torch.tensor([r['action'] for r in batch],device=device)
            logp=z.log_softmax(-1).gather(1,pick[:,None]).flatten()
            advantage=torch.tensor([r.get('gae',r['score']-r['value']) for r in batch],device=device)
            old=torch.tensor([r['probability'] for r in batch],device=device)
            ratio=logp.exp()/old.clamp_min(1.e-12)
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()+.25*value_loss+cfg.get('reply_weight',0)*reply_loss+cfg.get('search_weight',0)*search_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            steps+=1
            if cfg.get('live') and steps%64==1:
                save(Path(cfg['live'])/'status.json',dict(cfg['status'],phase='Tr\u00e4ning '+key,updated=time.time(),done=cfg['before']+cfg['count'],stageBranches=results['branches'],metrics=[['Pass',cfg['stage']],['Steg',steps],['M\u00e5l',(len(rows)+31)//32],['Simulerade grenar',results['branches']]]))
        updated={k:ck[k] for k in ('modelVersion','schema','config','vocabHash','options','valueTemperature','version') if k in ck}
        updated['model']={k:t.detach().cpu() for k,t in net.state_dict().items()}
        target=path/(key+'.pt')
        torch.save(updated,target)
        (load_preview if preview else load_net)(target,'cpu')
        results[key]=dict(hash=sha(target),steps=steps,rows=len(rows))
    save(path/'complete.json',results)
    return True

def execute(job,args):
    number,mode,count,seed,offset,parent,opposition,plan,lam=job
    path=Q/str(number);path.mkdir(exist_ok=True)
    spec=path/'job.json'
    if opposition not in ('self','panel','control'):raise ValueError('Unsupported queue job')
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
        rivals=[]
        if opposition=='panel':
            arena=load(ROOT/'runs/cts2/Round01/manifest.json')
            for label in ('S27-Search','S25-Search','S24-Control','S18-Control'):
                entry=arena['frozen'][label]
                assert sha(Path(entry['path']))==entry['hash']
                frozen[label]=entry
                rivals.append(label)
            frozen['originalP2']=arena['frozen']['P2']
        split='replica' if plan=='S2-01' and offset>=15000 else 'train'
        save(spec,dict(version=4,trainingPlan=plan,trainingSplit=split,splitOffset=offset%15000 if plan=='S2-01' else offset,**({} if lam is None else {'gae_lambda':lam}),frozen=frozen,mode=mode,seed=seed,offset=offset,count=count,parent=parent,opposition=opposition,rivals=rivals))
    cfg=load(spec)
    with (path/'run.log').open('ab') as log:
        subprocess.run([args.bun,'run','tools/ots_play.ts',sys.executable,str(path),args.device],check=True,cwd=ROOT,stdout=log,stderr=log)
    if (Q/'PAUSE').exists():return False
    if not train(path,cfg,args.device):return False
    return True

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['add','work','pause','resume','status','retry'])
    parser.add_argument('--mode',choices=['OTS','CTS'],default='OTS')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--count',type=int,default=128)
    parser.add_argument('--offset',type=int,default=0,help='S2-01 train 0-14999, replica 15000-29999')
    parser.add_argument('--plan',choices=['S2-01','Train13'],default='S2-01')
    parser.add_argument('--gae-lambda',type=float)
    parser.add_argument('--parent',type=int)
    parser.add_argument('--opposition',choices=['self','control','panel'],default='self')
    parser.add_argument('--id',type=int)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--bun',default='bun')
    a=parser.parse_args()
    Q.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(Q/'queue.sqlite',timeout=10,isolation_level=None)
    db.execute("CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY,mode TEXT,count INTEGER,seed INTEGER,offset INTEGER,parent INTEGER,state TEXT DEFAULT 'queued',UNIQUE(mode,seed))")
    if 'opposition' not in [r[1] for r in db.execute('PRAGMA table_info(jobs)')]:
        db.execute("ALTER TABLE jobs ADD COLUMN opposition TEXT DEFAULT 'self'")
    if 'UNIQUE(mode,seed)' in db.execute("SELECT sql FROM sqlite_master WHERE name='jobs'").fetchone()[0]:
        db.execute('BEGIN IMMEDIATE')
        db.execute("ALTER TABLE jobs RENAME TO jobs_v1")
        db.execute("CREATE TABLE jobs(id INTEGER PRIMARY KEY,mode TEXT,count INTEGER,seed INTEGER,offset INTEGER,parent INTEGER,state TEXT DEFAULT 'queued',opposition TEXT DEFAULT 'self',UNIQUE(mode,seed,opposition))")
        db.execute("INSERT INTO jobs SELECT * FROM jobs_v1")
        db.commit()
    cols={r[1] for r in db.execute('PRAGMA table_info(jobs)')}
    if 'plan' not in cols:db.execute("ALTER TABLE jobs ADD COLUMN plan TEXT DEFAULT 'S2-01'")
    if 'gae_lambda' not in cols:db.execute("ALTER TABLE jobs ADD COLUMN gae_lambda REAL")
    if a.action=='add':
        if a.gae_lambda is not None and not 0<=a.gae_lambda<=1:parser.error('Invalid lambda')
        if a.plan=='Train13' and a.offset+a.count>20000:parser.error('Train13 has 20000 training pairs')
        if not a.seed or not 1<=a.seed<2**31 or a.offset<0 or a.count<1:parser.error('Invalid seed, count or offset')
        if a.plan=='S2-01' and (a.offset>=30000 or a.offset%15000+a.count>15000):parser.error('Use offsets 0-14999 for train or 15000-29999 for replica, without crossing splits')
        if a.parent and not db.execute('SELECT id FROM jobs WHERE id=? AND mode=?',(a.parent,a.mode)).fetchone():parser.error('Unknown parent')
        print(db.execute('INSERT INTO jobs(mode,count,seed,offset,parent,opposition,plan,gae_lambda) VALUES (?,?,?,?,?,?,?,?)',(a.mode,a.count,a.seed,a.offset,a.parent,a.opposition,a.plan,a.gae_lambda)).lastrowid)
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
                job=db.execute("SELECT id,mode,count,seed,offset,parent,opposition,plan,gae_lambda FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
                if not job:return
                if job[5] and not (Q/str(job[5])/'complete.json').exists():raise RuntimeError('Parent not completed')
                db.execute("UPDATE jobs SET state='running' WHERE id=?",(job[0],))
                try:
                    done=execute(job,a)
                except BaseException:
                    db.execute("UPDATE jobs SET state='failed' WHERE id=?",(job[0],))
                    raise
                db.execute('UPDATE jobs SET state=? WHERE id=?',('done' if done else 'queued',job[0]))
                if not done:return
if __name__=='__main__':main()
