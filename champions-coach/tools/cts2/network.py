"""CTS actor-critic with action-conditioned entity references and optional auxiliary losses."""
import base64
import math
from pathlib import Path
import sys
import json
from dataclasses import dataclass,asdict

ROOT=Path(__file__).resolve().parents[2]/'runs'
sys.path.insert(0,str(ROOT/'vgc-bench-deps'))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA='regmd-cts-context/2'
MODEL='cts-entities/2'
TOKEN_WIDTH=40
LINK_WIDTH=16


@dataclass(frozen=True)
class Config:
    width:int=160
    layers:int=4
    heads:int=5
    critics:int=1
    relations:bool=True
    chart:bool=True
    history:int=24
    direct:bool=False
    groups:bool=False
    dropout:float=0.
    conditional:bool=False
    duels:bool=False
    repertoire:bool=False


class Block(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.heads=heads
        self.qkv=nn.Linear(width,3*width)
        self.proj=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*4),nn.GELU(),nn.Linear(width*4,width))

    def forward(self,x,valid):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        attended=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        x=x+self.proj(attended.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)


def gather(state,indices):
    b=state.shape[0]
    return state.gather(1,indices.reshape(b,-1,1).expand(-1,-1,state.shape[-1])).view(*indices.shape,-1)


def conditional_logits(left,right,links):
    """Log P(left) + log P(right|left) up to one state-wide constant.
    Segment the *actual* menu. A left action never earns extra probability
    simply because the partner happens to have more legal completions.
    """
    a=links[:,:,0]
    valid=a[...,3].ne(0)
    # Distinct indices within one request. The actor is always slot A and
    # the target pointer is determined by the signed target location.
    code=(((a[...,3].long()*1024+a[...,1])*6+a[...,4])*2+a[...,5])
    keys,order=code.sort(dim=1,stable=True)
    offset=torch.zeros_like(keys)
    offset[:,1:]=(keys[:,1:]!=keys[:,:-1]).long().cumsum(1)
    group=torch.zeros_like(offset).scatter_(1,order,offset)
    z=right.float().masked_fill(~valid,0.)
    mx=torch.full_like(z,-torch.inf).scatter_reduce_(1,group,z.detach(),'amax').gather(1,group)
    centered=z-mx
    mass=torch.zeros_like(z).scatter_add_(1,group,centered.exp()).gather(1,group)
    return (left.float()+centered-mass.log()).masked_fill(~valid,-torch.inf)


class ContextNet(nn.Module):
    def __init__(self,config:Config):
        super().__init__()
        self.config=config
        d=config.width
        if d%config.heads or config.critics not in (1,4) or not 0<=config.dropout<1:
            raise ValueError('Invalid network shape')
        if config.repertoire and not config.groups:raise ValueError('Missing member grouping')
        self.embed=nn.Embedding(8192,32,padding_idx=0)
        self.token=nn.Sequential(nn.Linear(12*32+28,d),nn.LayerNorm(d))
        self.blocks=nn.ModuleList(Block(d,config.heads) for _ in range(config.layers))
        self.final=nn.LayerNorm(d)
        self.kind=nn.Embedding(5,16,padding_idx=0)
        self.location=nn.Embedding(6,16)
        self.gimmick=nn.Embedding(2,8)
        self.slot=nn.Sequential(nn.Linear(d*4+44,d),nn.GELU(),nn.LayerNorm(d),nn.Linear(d,d))
        self.local=nn.Sequential(nn.GELU(),nn.Linear(d,1))
        self.pair=nn.Sequential(nn.Linear(3*d+2,d),nn.GELU(),nn.Linear(d,1))
        self.value=nn.ModuleList(nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1)) for _ in range(config.critics))
        self.next_move=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Linear(d,1024))
        self.set_adjust=nn.Sequential(nn.Linear(d*2,d//2),nn.GELU(),nn.Linear(d//2,1))
        nn.init.zeros_(self.set_adjust[-1].weight)
        nn.init.zeros_(self.set_adjust[-1].bias)
        # Optional extensions are constructed last. The inherited weights
        # and random stream used to initialise them stay identical.
        if config.direct:
            self.reference=nn.Sequential(nn.Linear(100,d),nn.GELU(),nn.Linear(d,d))
        if config.groups:
            self.group=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Linear(d,d))
            self.raw=nn.Linear(28,d,bias=False)
        if config.duels:
            # A shared edge function for each declared action (including
            # incoming reserves) and each publicly visible active opponent.
            self.intention=nn.Linear(2*d,d)
            self.obstacle=nn.Linear(d,d)
            self.relative=nn.Linear(7,d,bias=False)
            self.exchange=nn.Sequential(nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d))
            self.merge=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,d,bias=False))
        if config.repertoire:
            # Share the move representation between announced moves, the
            # player's menu, and unordered catalog hypotheses.
            self.move_id=nn.Sequential(nn.Linear(32,d,bias=False),nn.GELU(),nn.Linear(d,d,bias=False))
            self.revealed=nn.Linear(d,d,bias=False)
            self.plausible=nn.Linear(d,d,bias=False)

    def move_facts(self,tokens,tag,same):
        # Schema /2. Set rows store up to four IDs, a public prior, and
        # no indicator of the actual set. Unknown weight is never reassigned.
        one=tag.eq(4)
        hypothesis=tag.eq(5)
        member=tag.eq(2)|tag.eq(3)
        observed=self.move_id(self.embed(tokens[:,:,2].long()))*one.unsqueeze(-1)
        options=tokens[:,:,5:9].long()*hypothesis.unsqueeze(-1)
        imagined=self.move_id(self.embed(options)).sum(-2)
        weight=tokens[:,:,12:13].float().clamp(0,4096)/4096.
        known=self.revealed(same.to(observed.dtype)@observed)
        prior=self.plausible(same.to(imagined.dtype)@(imagined*weight.to(imagined.dtype)))
        return observed+imagined+(known+prior)*member.unsqueeze(-1)

    def encode(self,tokens):
        x=self.embed(tokens[:,:,:12].long()).flatten(-2)
        nums=tokens[:,:,12:].to(x.dtype)/4096.
        if self.config.dropout:
            # Mask categorical embeddings, never the numerical evidence, legal menu or labels.
            x=F.dropout(x,p=self.config.dropout,training=self.training)
        h=self.token(torch.cat((x,nums),-1))
        valid=tokens[:,:,0].ne(0)
        if self.config.groups:
            h=h+self.raw(nums)
            # In schema /2, own, foe, move, set, unknown and effect tokens
            # carry the member key in column 1. Pool only genuine members.
            tag=tokens[:,:,0]
            grouped=((tag>=2)&(tag<=6))|tag.eq(8)
            keys=tokens[:,:,1]
            same=keys[:,:,None].eq(keys[:,None,:])&grouped[:,None,:]&grouped[:,:,None]
            average=same.to(h.dtype)/same.sum(2,keepdim=True).clamp_min(1).to(h.dtype)
            pooled=average@h
            h=h+self.group(torch.cat((h,pooled),-1))*grouped.unsqueeze(-1)
            if self.config.repertoire:h=h+self.move_facts(tokens,tag,same)
        for block in self.blocks:h=block(h,valid)
        return self.final(h)

    def evidence(self,tokens,foe,q):
        # Raw public quantities, not proposed scores. These channels are
        # valid for the D3 neutral Showdown reference vocabulary only.
        role,action,target,kind,loc,mega=q[:,:,:,:6].unbind(-1)
        linked=gather(tokens,torch.stack((role,action,target),-1))
        actual=torch.stack((role,action,target),-1).ne(0)
        numeric=linked[...,12:].float()/4096.
        numeric=numeric*actual.unsqueeze(-1)
        moving=kind.eq(1)
        same_type=linked[...,0,3:5].eq(linked[...,1,3:4]).any(-1)&moving&linked[...,1,3].ne(0)
        lowhigh=numeric[...,1,-4:].reshape(*kind.shape,2,2)*moving[...,None,None]
        selected=torch.stack((loc.eq(3),loc.eq(4)),-1)
        bars=gather(tokens[:,:,12:14],foe.long()).float()/4096.
        bars=bars[:,None,None].expand_as(lowhigh)*foe.ne(0)[:,None,None,:,None]
        effect=q[...,6:].float()/4 if self.config.chart else torch.zeros_like(q[...,6:],dtype=torch.float32)
        matchup=torch.cat((lowhigh,bars,effect.unsqueeze(-1),selected.float().unsqueeze(-1)),-1)
        as_target=(lowhigh*selected.unsqueeze(-1)).sum(-2)
        direct=torch.cat((numeric.flatten(-2),matchup.flatten(-2),as_target,
                          (effect*selected).sum(-1,keepdim=True),same_type.float().unsqueeze(-1)),-1)
        return self.reference(direct)

    def interactions(self,z,choice,h,tokens,foe,q):
        # Pool over both targets, even on a switch or a spread move.
        # Exchangeable under a joint swap of opponent pointers and columns.
        # No outcome, future event, actual hidden set or tactical rule.
        valid=foe.ne(0)
        opposing=gather(h,foe.long())
        bars=gather(tokens[:,:,12:14],foe.long()).float()/4096.
        actor,action,target,kind,loc,mega=q[:,:,:,:6].unbind(-1)
        is_attack=kind.eq(1)
        aims=target.unsqueeze(-1).eq(foe[:,None,None,:])
        endpoints=gather(tokens[:,:,36:],action).float().unflatten(-1,(2,2))/4096.
        endpoints=endpoints*is_attack[...,None,None]
        evidence=q[...,6:].float()/4 if self.config.chart else torch.zeros_like(q[...,6:],dtype=torch.float32)
        raw=torch.cat((bars[:,None,None].expand_as(endpoints),endpoints,evidence.unsqueeze(-1),
                       aims.unsqueeze(-1),is_attack[...,None,None].expand_as(endpoints[...,:1])),-1)
        query=self.intention(torch.cat((z,choice),-1))
        obstacle=self.obstacle(opposing)
        edges=self.exchange(query.unsqueeze(-2)+obstacle[:,None,None]+self.relative(raw))
        edges=edges*valid[:,None,None,:,None]
        pooled=edges.sum(-2)
        aimed=(edges*aims.unsqueeze(-1)).sum(-2)
        return self.merge(torch.cat((pooled,aimed),-1))*valid.any(-1)[:,None,None,None]

    def actions(self,h,links,tokens=None,foe=None,components=False):
        # Each side of the joint action looks up actor, move or bench, and target.
        b,a=links.shape[:2]
        q=links.long().reshape(b,a,2,8)
        role,action,target,kind,loc,mega=q[:,:,:,:6].unbind(-1)
        actor=gather(h,role)
        choice=gather(h,action)
        dest=gather(h,target)
        root=h[:,None,None,0,:].expand_as(actor)
        chart=q[:,:,:,6:].float()/4 if self.config.chart else torch.zeros_like(q[:,:,:,6:],dtype=torch.float32)
        # Counterfactual control has the same width, data and optimizer. It sees
        # the action and global context but has no explicit actor/target readout.
        if not self.config.relations:
            actor=dest=torch.zeros_like(actor)
        inputs=torch.cat((actor,choice,dest,root,self.kind(kind),self.location(loc),self.gimmick(mega),
                          chart,action.ne(0).float().unsqueeze(-1),target.ne(0).float().unsqueeze(-1)),-1)
        z=self.slot(inputs)
        if self.config.direct:
            if tokens is None or foe is None:raise ValueError('Missing public evidence')
            z=z+self.evidence(tokens,foe,q)
        if self.config.duels:
            if tokens is None or foe is None:raise ValueError('Missing matchup information')
            z=z+self.interactions(z,choice,h,tokens,foe,q)
        left,right=z.unbind(2)
        same=(target[:,:,0].eq(target[:,:,1]) & target[:,:,0].ne(0)).float().unsqueeze(-1)
        both=kind.eq(2).all(-1).float().unsqueeze(-1)
        pair=self.pair(torch.cat((left+right,left*right,root[:,:,0],same,both),-1)).squeeze(-1)
        local=self.local(z)
        if self.config.conditional:
            valid=conditional_logits(local[:,:,0,0],local[:,:,1,0].float()+pair.float(),q)
        else:
            logits=local.sum(2).squeeze(-1)+pair
            valid=logits.float().masked_fill(links[:,:,3].eq(0),-torch.inf)
        return (valid,z) if components else valid

    def forward(self,tokens,links,foe,sets,components=False):
        h=self.encode(tokens)
        root=h[:,0]
        critics=torch.cat([v(root) for v in self.value],-1).float()
        logits=self.actions(h,links,tokens,foe,components)
        opponents=gather(h,foe.long())
        reply=self.next_move(torch.cat((root[:,None,:].expand_as(opponents),opponents),-1)).float()
        candidates=gather(h,sets.long())
        correction=self.set_adjust(torch.cat((root[:,None,None,:].expand_as(candidates),candidates),-1)).squeeze(-1)
        prior=gather(tokens[:,:,12:13],sets.long()).squeeze(-1).float()/4096
        # A later reveal can rule out a catalog entry but cannot prove the
        # unknown bucket wrong. Keep that mass fixed and reweight only known
        # entries. This prevents a degenerate always-unknown predictor.
        index=torch.arange(sets.shape[-1],device=sets.device)
        known=index < (sets.ne(0).sum(-1,keepdim=True)-1)
        initial=prior.clamp_min(1.e-5).log()
        scores=(initial+correction.float()).masked_fill(~known,-1e9)
        mass=(prior*known).sum(-1,keepdim=True).clamp_min(1.e-5)
        posterior=torch.where(known,scores.log_softmax(-1)+mass.log(),initial).masked_fill(sets.eq(0),-1e9)
        if components:
            return (logits[0],critics,reply,posterior),root,logits[1]
        return logits,critics,reply,posterior


def decode_position(row,dictionary_hash):
    if row['version']!=SCHEMA or row['vocabHash']!=dictionary_hash:
        raise ValueError('Wrong features')
    tokens=np.frombuffer(base64.b64decode(row['tokens'],validate=True),dtype='<i2').reshape(-1,TOKEN_WIDTH)
    links=np.frombuffer(base64.b64decode(row['links'],validate=True),dtype='<i2').reshape(-1,LINK_WIDTH)
    return tokens,links


def blank(n,length,choices):
    return (np.zeros((n,length,TOKEN_WIDTH),dtype=np.int16),np.zeros((n,choices,LINK_WIDTH),dtype=np.int16),
            np.zeros((n,2),dtype=np.int16),np.zeros((n,6,7),dtype=np.int16))


def assign(inputs,i,tokens,links,row):
    inputs[0][i,:len(tokens)]=tokens
    inputs[1][i,:len(links)]=links
    inputs[2][i]=row['foe']
    for k,s in enumerate(row['sets']):inputs[3][i,k,:len(s)]=s


def decode_net(ck,device):
    if ck['modelVersion']!=MODEL or ck['schema']!=SCHEMA:raise ValueError('Invalid CTS checkpoint')
    model=ContextNet(Config(**ck['config']))
    model.load_state_dict(ck['model'],strict=True)
    temp=float(ck.get('valueTemperature',1.))
    if not (.1<=temp<=10):raise ValueError('Bad calibration')
    return model.eval().to(device),ck['vocabHash'],temp


class Vote(nn.Module):
    """Frozen networks can vote on the same full menu without a teacher at inference."""
    def __init__(self,members,weights,average):
        super().__init__()
        if average not in ('probability','logit') or len(members)<2 or len(members)!=len(weights):
            raise ValueError('Invalid combination')
        self.nets=nn.ModuleList(m for m,_,_,_,_ in members)
        self.config=members[0][0].config
        self.extra=[(t,plain,reply,sets) for _,t,plain,reply,sets in members]
        if not all(0<w<=1 for w in weights) or not abs(sum(weights)-1.)<1.e-6:
            raise ValueError('Bad ensemble weights')
        self.weights=weights
        self.average=average

    def forward(self,tokens,links,foe,sets):
        plain=None
        rows=[]
        for i,(net,(t,strip,_,_)) in enumerate(zip(self.nets,self.extra)):
            if strip and plain is None:
                # Only Showdown's neutral endpoints in move tokens differ.
                plain=tokens.clone()
                plain[:,:,36:40].masked_fill_(tokens[:,:,0].eq(4).unsqueeze(-1),0)
            p,v,r,s=net(plain if strip else tokens,links,foe,sets)
            v=(value_logit(v)/t).sigmoid()
            rows.append((p,v,r,s))
        def pool(index):
            enabled=[i for i in range(len(rows)) if index<2 or self.extra[i][index]]
            if not enabled:
                # All untrained set heads return the catalog prior. For
                # replies prefer uniform to random initialised parameters.
                return rows[0][index] if index==3 else torch.zeros_like(rows[0][index])
            total=sum(self.weights[i] for i in enabled)
            if index==1:
                p=sum(rows[i][1]*self.weights[i] for i in enabled)/total
                return torch.logit(p,eps=1.e-6)[:,None]
            if self.average=='logit' and index==0:
                return sum(rows[i][0]*self.weights[i] for i in enabled)/total
            return torch.logsumexp(torch.stack([rows[i][index].log_softmax(-1)+math.log(self.weights[i]/total)
                for i in enabled]),dim=0)
        return tuple(pool(i) for i in range(4))


class QualityHead(nn.Module):
    """Action value from an observed state and an uncommitted joint choice.
    No hidden information and no command index or hand-coded strategy.
    """
    def __init__(self,width):
        super().__init__()
        d=width
        self.state=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        self.action=nn.Sequential(nn.LayerNorm(3*d),nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d//2),
                                  nn.GELU(),nn.Linear(d//2,1))
        for layer in (self.state[-1],self.action[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,prior,base,root,z):
        a,b=z.unbind(2)
        state=base+self.state(root).float().squeeze(-1)
        terms=torch.cat([a+b,a*b,root[:,None,:].expand_as(a)],-1)
        raw=self.action(terms).squeeze(-1).float()
        mass=prior.float().softmax(-1)
        centered=(raw-(mass*raw).sum(-1,keepdim=True)).masked_fill(~prior.isfinite(),0.)
        return state,state[:,None]+centered,(mass*centered.square()).sum(-1)


class QualityPolicy(nn.Module):
    def __init__(self,actor,quality,temperature,beta):
        super().__init__()
        if not math.isfinite(beta) or not 0<=beta<=12:raise ValueError('Bad Q scale')
        self.config=actor.config
        self.actor=actor
        self.quality=quality
        self.temperature=temperature
        self.beta=beta

    def forward(self,*inputs):
        (prior,critics,r,s),root,z=self.actor(*inputs,components=True)
        v,q,_=self.quality(prior,value_logit(critics)/self.temperature,root,z)
        adjusted=prior+self.beta*(q.sigmoid()-v.sigmoid()[:,None])
        # Keep the original value head for comparison and search.
        return adjusted,critics,r,s


def load_net(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('version')=='cts-action-value/1':
        if ck['actor'].get('correction'):raise ValueError('External actor not supported')
        actor,vocab,t=decode_net(ck['actor'],device)
        if ck['vocabHash']!=vocab:raise ValueError('Mismatched action values')
        quality=QualityHead(actor.config.width)
        quality.load_state_dict(ck['quality'],strict=True)
        return QualityPolicy(actor,quality.to(device),t,float(ck['beta'])).eval(),vocab,t
    if ck.get('version')!='cts-vote/1':return decode_net(ck,device)
    members=[]
    for spec in ck['members']:
        base=spec['net']
        if base.get('correction'):raise ValueError('Residual needs an external policy')
        net,code,t=decode_net(base,device)
        if code!=ck['vocabHash'] and not (spec['strip'] and code==ck['plain']):
            raise ValueError('Incompatible vote dictionary')
        if net.config.history!=ck['history']:raise ValueError('Different history')
        members.append((net,t,spec['strip'],spec['reply'],spec['sets']))
    return Vote(members,ck['weights'],ck['average']).eval(),ck['vocabHash'],1.


def value_logit(critics):
    return torch.logit(critics.sigmoid().mean(-1),eps=1.e-6)


@torch.inference_mode()
def score():
    device=sys.argv[sys.argv.index('--device')+1]
    torch.set_num_threads(1)
    net,vocab,temp=load_net(sys.argv[2],device)
    for line in sys.stdin:
        data=json.loads(line)
        rows=data['rows']
        decoded=[decode_position(r,vocab) for r in rows]
        inputs=blank(len(rows),max(len(t) for t,l in decoded),max(len(l) for t,l in decoded))
        for i,((t,l),row) in enumerate(zip(decoded,rows)):assign(inputs,i,t,l,row)
        p,values,replies,posterior=net(*(torch.from_numpy(x).to(device) for x in inputs))
        score=(value_logit(values)/temp).sigmoid().tolist()
        policies=p.tolist()
        pred=posterior.softmax(-1).tolist() if any(r.get('belief') for r in rows) else None
        out=[]
        for i,r in enumerate(rows):
            item=dict(logits=policies[i][:len(decoded[i][1])],value=score[i])
            if r.get('belief'):
                item['posterior']=[pred[i][k][:len(s)] for k,s in enumerate(r['sets'])]
                item['reply']=replies[i].softmax(-1).tolist()
            out.append(item)
        print(json.dumps(dict(id=data['id'],rows=out),separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':score()
