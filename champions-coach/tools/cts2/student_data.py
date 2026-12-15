"""Read sealed Showdown replay shards. Metadata used as labels never enters the network."""
import hashlib
import mmap
import random
from collections import defaultdict,Counter

from network import np,torch,blank,assign,SCHEMA
from results import ROOT,read,verified,digest


def masks(seed,pair):
    """Fixed bootstrap subsamples entire games, including both slots."""
    bits=hashlib.sha256(f'{seed}/{pair}'.encode()).digest()
    mask=[int(b<192) for b in bits[:4]]
    if not any(mask):mask[bits[4]%4]=1
    return mask


def paired_subset(left,right,seed):
    """Same schedule, phase mix, volume and sorting keys, different trajectories.
    No row is selected by its label, outcome, length or behavior probability.
    """
    def group(rows):
        groups=defaultdict(list)
        seen=set()
        for r in rows:
            k=r['pair'],r['step']
            if k in seen:raise ValueError('Duplicate decision in matched arm')
            seen.add(k)
            groups[(r['pair'],r['phase'])].append(r)
        def rank(r):
            return hashlib.sha256(f"{seed}/sample/{r['pair']}/{r['step']}".encode()).digest()
        for rr in groups.values():rr.sort(key=rank)
        return groups
    a,b=group(left),group(right)
    phases=Counter()
    common=[]
    idx=hashlib.sha256()
    for pair,phase in sorted(a.keys() & b.keys()):
        for i,(l,r) in enumerate(zip(a[pair,phase],b[pair,phase])):
            size=max(l['m'],r['m'])//16,max(l['n'],r['n'])
            idx.update(f'{pair}/{phase}/{i}/{size}\n'.encode())
            common.append(dict(l,bucket=size))
            phases[phase]+=1
    if not common:raise ValueError('No common in-phase decisions')
    return common,dict(rows=len(common),games=len({r['pair'] for r in common}),
                       phases=dict(phases),order=idx.hexdigest(),ownExcluded=len(left)-len(common),
                       otherExcluded=len(right)-len(common))


def check_decisions(rows,dual):
    """Keep the two player views of a game together. The labels must agree."""
    seen=set()
    outcomes={}
    for r in rows:
        # Older one-sided streams were keyed by the actor, without an
        # absolute player ID. Never infer the missing ID for a dual stream.
        seat=r.get('seat',None if dual else 'actor')
        key=r['pair'],seat if dual else 'actor',r['step']
        if key in seen or not (seat in ('p1','p2') or not dual and seat=='actor'):
            raise ValueError('Duplicate or malformed decision')
        seen.add(key)
        p1=r['y'] if not dual or seat=='p1' else 1-r['y']
        if p1 not in (0,.5,1) or outcomes.setdefault(r['pair'],p1)!=p1:raise ValueError('Conflicting results')
        if dual:
            actor=r.get('actor')
            if not actor or not 0<actor['probability']<=1 or not 0<=actor['value']<=1:
                raise ValueError('Invalid two-seat label')
    return outcomes.keys()


def bucket(data,size,rng,shuffle):
    """Use one bucketing rule for resident training and bounded windows."""
    if shuffle:rng.shuffle(data)
    batches=[]
    for i in range(0,len(data),size*24):
        chunk=data[i:i+size*24]
        chunk.sort(key=lambda r:r.get('bucket',(r['m']//16,r['n'])))
        batches.extend(chunk[j:j+size] for j in range(0,len(chunk),size))
    if shuffle:rng.shuffle(batches)
    return batches


def windows(parts,load,size,rng,shuffle,limit):
    """Avoid a global, randomly accessed mapping of tens of GB.
    Never truncate a game shard or silently drop a short final batch.
    """
    order=list(parts)
    if shuffle:rng.shuffle(order)
    rows=[]
    for part in order:
        rows.extend(load(part))
        if len(rows)<limit:continue
        # Carry at most one batch across windows, limited to a recent
        # shard so its memory can be released with the rest of the window.
        n=len(rows)//size*size
        current,rows=rows[:n],rows[n:]
        yield from bucket(current,size,rng,shuffle)
        del current
    if rows:yield from bucket(rows,size,rng,shuffle)


class Records:
    def __init__(self,names,splits,seed,history=24,stream=False,actor_only=False):
        self.items=[]
        self.stream=stream
        self.shards=[]
        self.count=0
        self.manifests=[]
        self.buffers=[]
        self.games=set()
        self.ranges=[]
        self.jobs=[]
        self.match=None
        self.vocab=None
        self.plan=None
        self.seed=seed
        for name in names:
            folder=ROOT/name
            complete=read(folder/'complete.json')
            config=verified(folder/'manifest.json',complete['manifest'])
            extension=(len(config['split'])==7 and config['split'].startswith('train') and config['split'][5:].isdigit())
            if (config['split'] not in splits and not (extension and 'train' in splits)) or config['version']!=SCHEMA or config['history']!=history:
                raise ValueError(f'Incompatible split, schema or history: {name}')
            if self.vocab not in (None,config['vocabHash']):raise ValueError('Different dictionary')
            self.vocab=config['vocabHash']
            self.manifests.append((name,digest(folder/'complete.json')))
            origin=ROOT/config['source']
            parent=verified(origin/'complete.json',complete['source'])
            source=verified(origin/'manifest.json',config['manifest'])
            if parent['manifest']!=config['manifest'] or len(parent['parts'])!=len(complete['parts']):
                raise ValueError('Broken data lineage')
            spec=source['config']
            if bool(spec.get('actorOnly'))!=actor_only:
                raise ValueError('Keep actor-only data separate from teacher distributions')
            self.jobs.append((spec,source['schedule']))
            base=spec['plan']
            if extension:
                root=ROOT/base
                extension_plan=read(root/'schedule-index.json')
                parent_info=extension_plan['parent']
                if (not extension_plan['verified'] or extension_plan['splits'][spec['split']]['tag']!='train' or
                    digest(ROOT/parent_info['name']/'schedule-index.json')!=parent_info['schedule'] or
                    digest(root/'manifest.json')!=extension_plan['sourceHash']):
                    raise ValueError('Unverified expansion')
                base=parent_info['name']
            if self.plan not in (None,base) or spec['split']!=config['split'] or not spec['teach']:
                raise ValueError('Inconsistent source')
            self.plan=base
            plan=ROOT/spec['plan']
            if (plan/'schedule-index.json').exists() and read(plan/'schedule-index.json')['splits'][spec['split']]['hash']!=source['schedule']:
                raise ValueError('Wrong schedule')
            prior=self.count
            game_masks={}
            for part,original in zip(complete['parts'],parent['parts']):
                fid=part['name']
                meta=verified(folder/'parts'/(fid+'.json'),part['meta'])
                binary=folder/'parts'/(fid+'.bin')
                if (meta['binary']!=part['data'] or part['data']!=digest(binary) or
                    meta['sourceHash']!=part['source'] or part['source']!=original['hash'] or original['file']!=fid+'.json'):
                    raise ValueError('Shard fingerprint mismatch')
                if not meta['index']:continue
                keys=check_decisions(meta['index'],spec.get('both'))
                if game_masks.keys() & keys:raise ValueError('Split or duplicated game')
                if stream:
                    self.shards.append((folder/'parts'/(fid+'.json'),binary,part['meta'],part['data']))
                else:
                    with open(binary,'rb') as f:
                        buf=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
                    self.buffers.append(buf)
                offset=0
                for row in meta['index']:
                    pair=row['pair']
                    if pair in self.games:raise ValueError('Reused training game')
                    if pair not in game_masks:game_masks[pair]=masks(seed,pair)
                    n,m=row['n'],row['m']
                    if not (0<n<1024 and 0<m<=1024 and 0<=row['selected']<m and row['at']==offset):
                        raise ValueError('Invalid record')
                    offset+=80*n+36*m
                    if not stream:
                        row['mask']=game_masks[pair]
                        row['buffer']=buf
                        self.items.append(row)
                    self.count+=1
                if offset!=binary.stat().st_size:raise ValueError('Unexpected trailing bytes')
            if self.count-prior!=complete['kept'] or len(game_masks)!=complete['games']:
                raise ValueError('Missing games or labels')
            self.games.update(game_masks)
            self.ranges.append((prior,self.count))
        if not self.games:raise ValueError('No decisions')

    def __len__(self):return self.count

    def load_part(self,part):
        path,binary,meta_hash,data_hash=part
        rows=verified(path,meta_hash)['index']
        buf=binary.read_bytes()
        if hashlib.sha256(buf).hexdigest()!=data_hash:raise ValueError('Changed stream after verification')
        assigned={}
        for r in rows:
            key=r['pair']
            if key not in assigned:assigned[key]=masks(self.seed,key)
            r.update(buffer=buf,mask=assigned[key])
        return rows

    def match_last(self,other):
        # Only the last stream is a treatment. All preceding data are shared.
        if self.stream or other.stream or self.match or other.match or len(other.jobs)!=1 or self.plan!=other.plan or self.vocab!=other.vocab:
            raise ValueError('Unmatched representations')
        (a,sa),(b,sb)=self.jobs[-1],other.jobs[0]
        fields=('plan','split','offset','count','opponent','previewer','projection','client','retry')
        if sa!=sb or any(a.get(k)!=b.get(k) for k in fields):
            raise ValueError('Different game schedule or opponent')
        if any(a['arms'][0].get(k)!=b['arms'][0].get(k) for k in ('preview','previewTemp')):
            raise ValueError('Different preview policy')
        start,stop=self.ranges[-1]
        if any(r['pair'] in other.games for r in self.items[:start]):
            raise ValueError('Unpaired data overlaps shared data')
        matched,self.match=paired_subset(self.items[start:stop],other.items,self.seed)
        self.items[start:stop]=matched
        self.count=len(self.items)
        self.ranges[-1]=start,len(self.items)
        self.games={r['pair'] for r in self.items}
        self.match.update(sharedRows=start,other=other.manifests[0][0])

    def check(self,other):
        if self.games & other.games or self.vocab!=other.vocab or self.plan!=other.plan:
            raise ValueError('Overlapping games or incompatible inputs')

    def batches(self,size,epoch=None):
        # Shuffle bounded groups before bucketing by menu size. All treatments
        # see the same rows in the same order, independent of model size.
        rng=random.Random(self.seed*97+(epoch or 0))
        if self.stream:return windows(self.shards,self.load_part,size,rng,epoch is not None,18432)
        return bucket(self.items.copy(),size,rng,epoch is not None)


def batch_arrays(batch):
    n=len(batch)
    a=max(r['m'] for r in batch)
    inputs=blank(n,max(r['n'] for r in batch),a)
    target=np.zeros((n,a),np.float32)
    y=np.empty(n,np.float32)
    nxt=np.zeros((n,2),np.int64)
    compatible=np.zeros((n,6,7),np.bool_)
    critic=np.zeros((n,4),np.float32)
    chosen=np.empty(n,np.int64)
    for i,r in enumerate(batch):
        stream,count,m,offset=r['buffer'],r['n'],r['m'],r['at']
        tokens=np.frombuffer(stream,'<i2',count*40,offset).reshape(count,40)
        links=np.frombuffer(stream,'<i2',m*16,offset+80*count).reshape(m,16)
        assign(inputs,i,tokens,links,r)
        target[i,:m]=np.frombuffer(stream,'<f4',m,offset+80*count+32*m)
        y[i]=r['y']
        nxt[i]=r['next']
        critic[i]=r['mask']
        chosen[i]=r['selected']
        for k,options in enumerate(r['compatible']):
            if options:
                if len(options)!=len(r['sets'][k]) or not options[-1]:raise ValueError('Bad observation mask')
                compatible[i,k,:len(options)-1]=options[:-1]
    if not np.allclose(target.sum(-1),1,atol=2e-5) or np.any(target<0) or not np.isfinite(y).all():
        raise ValueError('Invalid training targets')
    return inputs,(target,y,nxt,compatible,critic,chosen)


def device_data(batch,device):
    inputs,targets=batch_arrays(batch)
    transfer=lambda tensors:tuple(torch.from_numpy(x).to(device,non_blocking=True) for x in tensors)
    return transfer(inputs),transfer(targets)


def reductions(outputs,labels,sets):
    logits,values,reply,posterior=outputs
    target,y,nxt,compatible,critic,_=labels
    log_policy=logits.log_softmax(-1).masked_fill(~logits.isfinite(),0.)
    entropy=-(logits.softmax(-1)*log_policy).sum(-1)
    kl=(target*(target.clamp_min(1.e-20).log()-log_policy)).sum(-1)
    v=torch.nn.functional.binary_cross_entropy_with_logits(values,y[:,None].expand_as(values),reduction='none')
    if values.shape[1]==4:v=(v*critic).sum(1)/critic.sum(1)
    else:v=v[:,0]
    observed=nxt.ne(0)
    action=torch.nn.functional.cross_entropy(reply.transpose(1,2),nxt,ignore_index=0,reduction='none')
    # Public evidence excludes incompatible known sets. Cases with zero
    # surviving represented hypotheses have no within-catalog target.
    known=torch.arange(sets.shape[2],device=sets.device)<sets.ne(0).sum(-1,keepdim=True)-1
    usable=compatible.any(-1)
    logmass=posterior.masked_fill(~known,-1e9).logsumexp(-1)
    compatible_mass=posterior.masked_fill(~compatible,-1e9).logsumexp(-1)
    set_loss=(logmass-compatible_mass).masked_fill(~usable,0.)
    return kl,v,entropy,action,observed,set_loss,usable
