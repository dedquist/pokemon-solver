"""Independent, equally game-weighted diagnostics, including out-of-sample calibration."""
from collections import defaultdict
from network import torch,np,value_logit
from student_data import device_data,reductions


def match_scores(outcomes,logits,group,temperature):
    scaled=logits/temperature
    probs=1/(1+np.exp(-scaled))
    loss=np.logaddexp(0.,scaled)-outcomes*scaled
    weight=np.bincount(group)
    return (np.bincount(group,(probs-outcomes)**2)/weight,np.bincount(group,loss)/weight)


def calibrate(outcomes,logits,group):
    # Optimize inverse temperature. Smooth convex loss with complete games
    # weighted equally and fixed bounds.
    weight=np.bincount(group)
    low,high=.25,4.
    for _ in range(40):
        mid=(low+high)/2
        derivative=((1/(1+np.exp(-logits*mid))-outcomes)*logits/weight[group]).sum()
        if derivative>0:high=mid
        else:low=mid
    return 2/(low+high)


def interval(x,draws=3000,seed=66982):
    rng=np.random.default_rng(seed)
    means=[]
    for start in range(0,draws,128):
        sampled=rng.integers(0,len(x),(min(draws-start,128),len(x)))
        means.extend(np.asarray(x)[sampled].mean(-1))
    return dict(mean=float(np.mean(x)),ci=list(map(float,np.quantile(means,[.025,.975]))),n=len(x))


@torch.inference_mode()
def validate(net,data,batchsize,device,temperature=1.,fit=False,ci=False):
    net.eval()
    phases=defaultdict(list)
    group=[]
    values=[]
    def ratio(a,b):return float(a/b) if b else None
    for batch in data.batches(batchsize):
        inputs,labels=device_data(batch,device)
        target,y,nxt,compatible,_,chosen=labels
        logits,critics,reply,sets=out=net(*inputs)
        kl,v,entropy,action,observed,setloss,usable=reductions(out,labels,inputs[3])
        pred=logits.softmax(-1)
        best=pred.argmax(-1,keepdim=True)
        swap=inputs[1][:,:,[3,11]].eq(2).any(-1)
        available=swap.any(-1)
        score=value_logit(critics)
        correct=(reply.argmax(-1).eq(nxt)&observed).sum(-1)
        logp=logits.log_softmax(-1)
        stats=torch.stack([y,score,kl,entropy,target.gather(-1,best)[:,0],target.argmax(-1).eq(best[:,0]),
          -(logp.gather(-1,chosen[:,None])[:,0]),available,(swap*target).sum(-1),(swap*pred).sum(-1),
          action.sum(-1),observed.sum(-1),correct,setloss.sum(-1),usable.sum(-1)],-1).cpu().numpy()
        values.append(stats)
        for row,vv in zip(batch,stats):
            phases[row['phase']].append(vv)
            group.append(row['pair'])
    allrows=np.concatenate(values,axis=0).astype(np.float64)
    if not np.isfinite(allrows).all():raise ValueError('Nonfinite validation')
    def summarize(x):
        arr=np.array(x,dtype=np.float64)
        totals=arr.sum(0)
        return dict(n=len(x),kl=float(arr[:,2].mean()),entropy=float(arr[:,3].mean()),teacherMassAtBest=float(arr[:,4].mean()),
            argmaxAgreement=float(arr[:,5].mean()),chosenNLL=float(arr[:,6].mean()),
            switchOptions=int(totals[7]),teacherSwitchMass=ratio(totals[8],totals[7]),switchMass=ratio(totals[9],totals[7]),
            replyNLL=ratio(totals[10],totals[11]),replies=int(totals[11]),replyTop1=ratio(totals[12],totals[11]),
            compatibleNLL=ratio(totals[13],totals[14]),setLabels=int(totals[14]))
    ids,group=np.unique(group,return_inverse=True)
    y,l=allrows[:,0],allrows[:,1]
    if fit:temperature=calibrate(y,l,group)
    def value_summary(t):
        brier,logloss=match_scores(y,l,group,t)
        return dict(brier=interval(brier) if ci else float(brier.mean()),logLoss=interval(logloss) if ci else float(logloss.mean()))
    return dict(games=len(ids),raw=value_summary(1),valueTemperature=temperature,calibrated=value_summary(temperature),
        **summarize(allrows),phases={k:summarize(v) for k,v in phases.items()})
