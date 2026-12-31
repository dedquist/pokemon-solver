"""U19. Share only identical single-slot rows within the same decision.
Every joint action still has its own pair score and original menu index.
"""
import numpy as np
import torch
from network import gather,conditional_logits


def compact(links,pack_pairs=False):
    if links.ndim!=3 or links.shape[2]!=16 or links.dtype!=np.int16 or not links.flags.c_contiguous:
        raise ValueError('Expected contiguous int16 joint commands')
    b,n,_=links.shape
    # Compare ALL 16 bytes, including both chart columns. No hashing or
    # assumption about target aliases. Each row has an independent dictionary.
    raw=links.view('V16').reshape(b,2*n)
    table=np.zeros((b,48,8),dtype=np.int16)
    inverse=np.empty((b,2*n),dtype=np.int16)
    for i,codes in enumerate(raw):
        keys,idx=np.unique(codes,return_inverse=True)
        if len(keys)>48:
            # Very wide menus use the original exact path.
            return ()
        table[i,:len(keys)]=keys.view(np.int16).reshape(-1,8)
        inverse[i]=idx.reshape(-1)
    if not pack_pairs:return table,inverse
    # Keep one entry for every real pair. Padding uses distinct sinks
    # outside the menu so every scatter destination is unique.
    live=np.flatnonzero(links[:,:,3]).astype(np.int32)
    if not live.size:return ()
    limit=min(n,96)*b
    if len(live)>limit:limit=min(n,160)*b
    if len(live)>=limit or limit>=b*n:return table,inverse
    keep=np.zeros(limit,dtype=np.int32)
    keep[:len(live)]=live
    # Gather a valid example on unused slots, discard its outputs afterwards.
    dest=keep.copy()
    dest[len(live):]=np.arange(b*n,b*n+limit-len(live),dtype=np.int32)
    return table,inverse,keep,dest


def actions(net,h,links,tokens,foe,table,inverse,*packed):
    if net.training:raise ValueError('Evaluation-mode actor required')
    batch,n=links.shape[:2]
    q=table.long().unsqueeze(2)
    role,action,target,kind,loc,mega=q[...,:6].unbind(-1)
    actor,choice,dest=gather(h,role),gather(h,action),gather(h,target)
    root=h[:,None,None,0,:].expand_as(actor)
    chart=q[...,6:].float()/4 if net.config.chart else torch.zeros_like(q[...,6:],dtype=torch.float32)
    if not net.config.relations:
        actor=dest=torch.zeros_like(actor)
    x=torch.cat((actor,choice,dest,root,net.kind(kind),net.location(loc),net.gimmick(mega),
                 chart,action.ne(0).float().unsqueeze(-1),target.ne(0).float().unsqueeze(-1)),-1)
    z=net.slot(x)
    if net.config.direct:z=z+net.evidence(tokens,foe,q)
    if net.config.duels:z=z+net.interactions(z,choice,h,tokens,foe,q)
    idx=inverse.long().reshape(batch,n,2)
    local=gather(net.local(z.squeeze(2)),idx).squeeze(-1)
    full=links.view(batch,n,2,8)
    target=full[...,2]
    same=(target[:,:,0].eq(target[:,:,1]) & target[:,:,0].ne(0)).float().unsqueeze(-1)
    both=full[...,3].eq(2).all(-1).float().unsqueeze(-1)
    if packed:
        keep,dest=packed
        rows=keep.long()//n
        ptr=idx.reshape(-1,2).index_select(0,keep)+rows[:,None]*table.shape[1]
        left,right=z.reshape(-1,z.size(-1)).index_select(0,ptr.flatten()).view(len(keep),2,-1).unbind(1)
        root=h[:,0].index_select(0,rows)
        same=same.view(-1,1).index_select(0,keep)
        both=both.view(-1,1).index_select(0,keep)
        reduced=net.pair(torch.cat((left+right,left*right,root,same,both),-1)).flatten()
        pair=reduced.new_zeros(batch*n+len(keep)).scatter(0,dest.long(),reduced)[:batch*n].reshape(batch,n)
    else:
        left,right=gather(z.squeeze(2),idx).unbind(2)
        pair=net.pair(torch.cat((left+right,left*right,h[:,0:1].expand_as(left),same,both),-1)).squeeze(-1)
    if net.config.conditional:
        return conditional_logits(local[:,:,0],local[:,:,1].float()+pair.float(),full.long())
    return (local.sum(2)+pair).float().masked_fill(links[:,:,3].eq(0),-torch.inf)


def training_forward(net,tokens,links,foe,sets,*packed):
    # Same value and set losses as ContextNet.forward. Reply loss is disabled
    # in this experiment, so leave the disconnected next_move head untouched.
    h=net.encode(tokens)
    root=h[:,0]
    critics=torch.cat([v(root) for v in net.value],-1).float()
    logits=actions(net,h,links,tokens,foe,*packed) if packed else net.actions(h,links,tokens,foe)
    candidates=gather(h,sets.long())
    correction=net.set_adjust(torch.cat((root[:,None,None,:].expand_as(candidates),candidates),-1)).squeeze(-1)
    prior=gather(tokens[:,:,12:13],sets.long()).squeeze(-1).float()/4096
    known=torch.arange(sets.shape[-1],device=sets.device)<sets.ne(0).sum(-1,keepdim=True)-1
    initial=prior.clamp_min(1.e-5).log()
    scores=(initial+correction.float()).masked_fill(~known,-1e9)
    mass=(prior*known).sum(-1,keepdim=True).clamp_min(1.e-5)
    posterior=torch.where(known,scores.log_softmax(-1)+mass.log(),initial).masked_fill(sets.eq(0),-1e9)
    return logits,critics,None,posterior
