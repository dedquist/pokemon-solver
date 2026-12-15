"""Local read-only adapter for MIT-licensed openVGCengine v0.3.0.
All policy inputs come from one player's request and the public log. Showdown
plays the games. No remote battle client or native battle simulation is used.
"""
from collections import OrderedDict
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]/'runs'
BUNDLE = ROOT/'openvgc-v030/openVGCengine'
sys.path[:0] = [str(ROOT/'vgc-bench-deps'), str(ROOT/'openvgc-v030/native'), str(BUNDLE/'trainer')]
import numpy as np
import torch
from vgc_trainer.canonical import Framed, relabel_actions
from vgc_trainer.model import slot_a_mask, slot_a_gimmick, slot_b_mask, slot_b_gimmick
from vgc_trainer.showdown.agent import Agent
from vgc_trainer.showdown.sheets import handed_sheet, playable_sheet, to_id
from vgc_trainer.showdown.requests import RequestMasks, SLOT_ACTIONS, team_choice
from vgc_trainer.showdown.tracker import Tracker

SHA = 'ae68af31a3de027c82a94df0f089fbee86fcb07ffbda131785aae507a7d22566'
REPLY = '6b89675c892550e513be49bd54182f277897e7252a53f1eb7f60c2c7828c063a'


def select(state, ids):
    return type(state)(**{f.name: x[ids] if (x:=getattr(state,f.name)) is not None else None
                          for f in fields(state)})


def logits_for_slot(net, state, slot, mask, cond=None):
    logits, m = net.slot_logits(state,slot,cond)
    return logits.float().masked_fill(~mask,-torch.inf), m


def choose_one(logits, u, temp):
    if temp==0:return logits.argmax(-1)
    prob=(logits/temp).softmax(-1)
    # First cumulative mass strictly above the supplied uniform. Clamp roundoff
    # to the last legal action, never an illegal padded index.
    cum=prob.double().cumsum(-1)
    idx=(cum>u[:,None]*cum[:,-1:]).long().argmax(-1)
    return idx


def use_mega(logit, allowed, forced, u, temp):
    return (((logit>0) if temp==0 else (u<(logit/temp).sigmoid())) & allowed) | forced


def sensitive(logits, mega, allowed, draws, temp):
    free,forced=allowed
    active=free&(~forced)
    if temp==0:
        largest=logits.topk(2,dim=-1).values
        return (largest[:,0]-largest[:,1]<5.e-4)|(active&(mega.abs()<5.e-4))
    cum=(logits/temp).softmax(-1).double().cumsum(-1)
    edge=((cum-draws[:,0:1]*cum[:,-1:]).abs()<3.e-5).any(-1)
    return edge|(active&(((mega/temp).sigmoid()-draws[:,1]).abs()<3.e-5))


def sample(frame, st, minimum, draws, temp, guard=False):
    """Same conditional policy and legality masks as PolicyNet.act.
    Uniforms are per decision, never shared across games or dependent on batches.
    """
    codes, bits, net = frame.codes, frame.bits, frame.net
    l0,m0=logits_for_slot(net,st,0,slot_a_mask(bits[:,0],codes))
    a=choose_one(l0,draws[:,0],temp)
    mega0=net.gimmick_logit(st,0,a,m0)
    allowed0=slot_a_gimmick(codes,a)
    ga=use_mega(mega0,*allowed0,draws[:,1],temp)
    mask,same=slot_b_mask(bits[:,1],codes,a,ga,minimum)
    l1,m1=logits_for_slot(net,st,1,mask,net.condition(st,a,ga))
    b=choose_one(l1,draws[:,2],temp)
    mega1=net.gimmick_logit(st,1,b,m1)
    allowed1=slot_b_gimmick(codes,b,same)
    gb=use_mega(mega1,*allowed1,draws[:,3],temp)
    actions=torch.stack((torch.stack((a,ga.long()),1),torch.stack((b,gb.long()),1)),1)
    result=frame.actions_to_engine(actions)
    if guard:
        check=sensitive(l0,mega0,allowed0,draws,temp)|sensitive(l1,mega1,allowed1,draws[:,2:],temp)
        return result,check
    return result


def expand_slot(net,st,slot,logits,mg,allowed):
    idx,act=torch.where(torch.isfinite(logits))
    if not len(idx):
        raise ValueError('No valid actions')
    prob=logits.softmax(-1)[idx,act]
    free,forced=allowed(idx,act)
    rate=net.gimmick_logit(select(st,idx),slot,act,mg[idx]).float().sigmoid()
    rate=torch.where(free,rate,forced.float())
    weights=torch.stack((prob*(1-rate),prob*rate),1)
    h,flag=torch.where(weights>0)
    return idx[h],act[h],flag.bool(),weights[h,flag]


def joint(frame, st, minimum):
    """Exact joint probabilities for teaching. Enumerate legal conditional slots."""
    codes,bits,net=frame.codes,frame.bits,frame.net
    l0,m0=logits_for_slot(net,st,0,slot_a_mask(bits[:,0],codes))
    i,a,ga,pa=expand_slot(net,st,0,l0,m0,lambda i,a:slot_a_gimmick(codes[i],a))
    sub=select(st,i)
    mask,same=slot_b_mask(bits[i,1],codes[i],a,ga,minimum[i])
    l1,m1=logits_for_slot(net,sub,1,mask,net.condition(sub,a,ga))
    j,b,gb,pb=expand_slot(net,sub,1,l1,m1,lambda j,b:slot_b_gimmick(codes[i[j]],b,same[j]))
    actions=torch.stack((torch.stack((a[j],ga[j].long()),1),torch.stack((b,gb.long()),1)),1)
    owners=i[j]
    if frame.on:
        actions=relabel_actions(actions,frame.own[owners],frame.foe[owners])
    return owners,actions,pa[j]*pb


def protocol(mask,act):
    cmd=mask.choice(act)
    if mask.request.get('forceSwitch'):
        parts=iter(cmd.split(', '))
        cmd=', '.join(next(parts) if forced else 'pass' for forced in mask.request['forceSwitch'])
    return cmd


class Bridge:
    def __init__(self,path,device):
        with open(path,'rb') as f:
            fingerprint=hashlib.file_digest(f,'sha256').hexdigest()
            if fingerprint not in (SHA,REPLY):
                raise ValueError('Unverified external checkpoint')
        self.agent=Agent(str(path),device=device,seed=1)
        self.reply=fingerprint==REPLY
        if not self.reply and not self.agent.use_value_brings(1.):raise ValueError('Wrong bring model')
        self.dev=self.agent.dev
        self.games=OrderedDict()
        self.pending=OrderedDict()
        self.checked=False

    def preview(self,q):
        req,side=q['request'],q['side']
        own=handed_sheet(req['side']['pokemon'],None)
        for mon,p in zip(own,req['side']['pokemon']):
            mon['name']=p['ident'].split(': ',1)[1]
        foe=[dict(name=s,species=s,item='',moves=[],ability='') for line in q['log']
             if line.startswith('|poke|') and line.split('|')[2]!=side
             for s in [line.split('|')[3].split(',')[0].removesuffix('-*')]]
        if len(own)!=6 or len(foe)!=6:raise ValueError('Incomplete preview')
        foe=playable_sheet(foe)
        if q.get('forced'):
            bring=[int(ch)-1 for ch in q['forced'].split()[1]]
            if len(bring)!=4 or len(set(bring))!=4 or any(not 0<=i<6 for i in bring):raise ValueError('Bad bring')
        else:
            if self.reply:raise ValueError('The held-out reply policy requires a separate bring rule')
            self.agent.gen.manual_seed(q['seed'])
            self.agent.rng=np.random.default_rng(q['seed'])
            preview_temp=float(q.get('previewTemperature',1.))
            if not (0<=preview_temp<=4) or not self.agent.use_value_brings(preview_temp):
                raise ValueError('Missing a valid preview policy')
            bring=self.agent.choose_bring(own,foe,closed=True)
        tracker=Tracker(side,own,foe,closed=True)
        tracker.feed(q['log'])
        self.games[q['uid']]=(tracker,bring,[to_id(own[i]['name']) for i in bring])
        self.pending.pop(q['uid'],None)
        self.games.move_to_end(q['uid'])
        if len(self.games)>512:self.games.popitem(last=False)
        return team_choice(bring)

    def update(self,q):
        tracker,bring,names=self.games[q['uid']]
        self.games.move_to_end(q['uid'])
        if q.get('previous'):
            tracker.note_choice(q['previous'])
        for line in q['log']:
            parts=line.split('|')
            if len(parts)>=4 and parts[1] in ('switch','drag','replace'):
                ident,details=parts[2:4]
                name,species=to_id(ident.split(': ',1)[1]),to_id(details.split(',')[0])
                known=tracker.names[ident[:2]]
                if name not in known and known.count(species)==1:
                    known[known.index(species)]=name
            tracker.feed([line])
        tracker.set_request(q['request'])
        return tracker,bring,RequestMasks(q['request'],names,tracker),tracker.observe()

    @torch.inference_mode()
    def choose(self,rows):
        replies=[None]*len(rows)
        groups={}
        for i,q in enumerate(rows):
            if q.get('recheck'):
                # Reuse the consumed player observation, not the mutable log.
                # A deferred joint query has not recorded an action yet.
                seed,side,record=self.pending.pop(q['uid'])
                if seed!=q['seed'] or side!=q['side'] or not (q.get('teach') and q.get('deferred')):
                    raise ValueError('Stale distribution recheck')
                groups[(1.,True,i)]=[(i,*record)]
                continue
            if any(line.startswith(('|showteam|','|split|','|request|')) for line in q['log']):
                raise ValueError('Wrong observation channel')
            if q['side']!=q['request']['side']['id']:raise ValueError('Wrong seat')
            if q['request'].get('teamPreview'):
                replies[i]=dict(value=0.5,logits=list(map(ord,self.preview(q))))
            else:
                try:
                    record=self.update(q)
                    self.pending.pop(q['uid'],None)
                    if q.get('cacheJoint'):
                        if not (q.get('teach') and q.get('deferred')):raise ValueError('Cannot replay a submitted choice')
                        self.pending[q['uid']]=(q['seed'],q['side'],record)
                        if len(self.pending)>256:self.pending.popitem(last=False)
                    groups.setdefault((q.get('temperature',1.),bool(q.get('teach')),-1),[]).append((i,*record))
                except (ValueError, KeyError, IndexError):
                    replies[i]=dict(value=0.5,logits=[],error='tracker')
        for (temp,teach,_),group in groups.items():
            idx,trackers,brings,masks,obs=zip(*group)
            inputs=tuple(torch.from_numpy(np.stack(arr)).to(self.dev) for arr in zip(*obs)) + (torch.tensor(brings,device=self.dev),)
            bits=torch.tensor([[[bool(m.actions[s]>>a&1) for a in range(SLOT_ACTIONS)] for s in (0,1)] for m in masks],device=self.dev)
            codes=torch.tensor([m.gimmick_codes() for m in masks],dtype=torch.int8,device=self.dev)
            mins=torch.tensor([m.min_switches for m in masks],device=self.dev)
            frame=Framed(self.agent.policy,inputs,bits,codes)
            st=frame.net.encode(*frame.inputs)
            draws=torch.tensor([random.Random(rows[i]['seed']).sample(range(2**32),4) for i in idx],device=self.dev,dtype=torch.double)/(2**32)
            if not self.checked:
                expected=self.agent.policy.act(inputs,bits,codes,mins,self.agent.gen,temperature=0)['actions']
                if not torch.equal(expected.long(),sample(frame,st,mins,draws,0)):
                    raise ValueError('External canonical policy check failed')
                self.checked=True
            guarded=[False]*len(group)
            # A teaching run can also play its own draws. Reuse the
            # singleton guard and its matching policy/value in that case.
            strict={}
            if len(group)>1 and any(rows[i].get('guard') and not (teach and rows[i].get('deferred')) for i in idx):
                initial,flag=sample(frame,st,mins,draws,temp,True)
                act=initial.tolist()
                for k,near in enumerate(flag.tolist()):
                    if not near or not rows[idx[k]].get('guard') or teach and rows[idx[k]].get('deferred'):continue
                    guarded[k]=True
                    # The tracker has already consumed this observation once.
                    # Re-evaluate the exact tensors, never feed the turn again.
                    single=Framed(self.agent.policy,tuple(x[k:k+1] for x in inputs),bits[k:k+1],codes[k:k+1])
                    enc=single.net.encode(*single.inputs)
                    act[k]=sample(single,enc,mins[k:k+1],draws[k:k+1],temp)[0].tolist()
                    if teach:
                        _,single_actions,weights=joint(single,enc,mins[k:k+1])
                        mass={}
                        for item,weight in zip(single_actions.tolist(),weights.tolist()):
                            key=protocol(masks[k],item)
                            mass[key]=mass.get(key,0.)+weight
                        strict[k]=(mass,float(enc.value.item()))
            else:
                act=sample(frame,st,mins,draws,temp).tolist()
            probs=[{} for _ in group]
            if teach:
                owners,actions,p=joint(frame,st,mins)
                for k,ac,rate in zip(owners.tolist(),actions.tolist(),p.tolist()):
                    cmd=protocol(masks[k],ac)
                    probs[k][cmd]=probs[k].get(cmd,0.)+rate
                for k,(mass,_) in strict.items():probs[k]=mass
                if any(abs(sum(v.values())-1)>1.e-4 for v in probs):
                    raise ValueError('Invalid joint probability mass')
            for k,(i,tracker,m,action,v) in enumerate(zip(idx,trackers,masks,act,st.value.flatten().tolist())):
                if k in strict:v=strict[k][1]
                raw=m.choice(action)
                cmd=protocol(m,action)
                if not rows[i].get('deferred'):tracker.note_choice(raw)
                replies[i]=dict(value=max(0.,min(1.,(v+1)/2)),logits=list(map(ord,cmd)))
                if guarded[k]:replies[i]['guarded']=True
                if teach:
                    if cmd not in probs[k]:raise ValueError('Draw outside computed support')
                    replies[i]['policy']=probs[k]
        return replies


if __name__=='__main__':
    torch.set_num_threads(1)
    client=Bridge(sys.argv[2],sys.argv[sys.argv.index('--device')+1])
    for line in sys.stdin:
        data=json.loads(line)
        print(json.dumps(dict(id=data['id'],rows=client.choose(data['rows'])),allow_nan=False,separators=(',',':')),flush=True)
