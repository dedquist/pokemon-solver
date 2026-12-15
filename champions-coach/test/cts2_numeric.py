"""Synthetic calibration, policy-support and paired inference checks. No battle data."""
from pathlib import Path
import sys
import unittest
import json
import runpy
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'/'cts2'))

from network import ContextNet,Config,np,torch,blank,conditional_logits,Vote,QualityPolicy,QualityHead
from factorial import effects
from grid import matrix
from student_data import reductions,masks,paired_subset,windows,check_decisions
import random
from student_metrics import match_scores,calibrate
from train_pairs import clipped,loss_for
from arena_report import bootstrap,estimate_n
from locked_summary import roster_jackknife
from preview_policy import BringPolicy,TO_CATS,OPTIONS,canonical
from residual import combine,measure,lambda_targets
from on_policy import episodes,check_behavior,objectives,actor_from,changed
from distribution_audit import estimate as decompose


class CTSChecks(unittest.TestCase):
    def test_grid_axis_order_and_incomplete_pairs(self):
        games=np.array([[[0,0],[1,1],[0,.5],[1,.5]],[[1,1],[0,0],[np.nan,1],[1,1]]],dtype=float)
        grid=matrix(games,987)
        self.assertEqual(grid['complete'],1)
        values=grid['effects']
        self.assertEqual(values['firstAtLow']['score'],1)
        self.assertEqual(values['firstAtHigh']['score'],.5)
        self.assertEqual(values['interaction']['score'],-.5)
        self.assertEqual(values['meanFirst']['score'],.75)
        self.assertEqual(values['meanSecond']['score'],0.)

    def test_move_evidence_is_public_grouped_and_mass_sensitive(self):
        torch.manual_seed(9645)
        net=ContextNet(Config(width=32,heads=1,layers=1,groups=True,repertoire=True)).eval()
        tok=torch.zeros(1,8,40,dtype=torch.long)
        tok[0,:,0]=torch.tensor([1,2,4,3,5,6,3,4])
        tok[0,:,1]=torch.tensor([0,5,5,6,6,6,7,7])
        tok[0,2,2]=33
        tok[0,4,5:9]=torch.tensor([33,38,28,440])
        tok[0,4,12]=2048
        tok[0,5,12]=2048
        tok[0,7,2]=102
        tag=tok[:,:,0]
        same=tok[:,:,1,None].eq(tok[:,None,:,1])
        base=net.move_facts(tok,tag,same)
        tok[0,4,5:9]=torch.tensor([440,28,38,33])
        self.assertTrue(torch.allclose(net.move_facts(tok,tag,same),base,atol=1.e-6))
        tok[0,4,12]=1024
        tok[0,5,12]=3072
        less=net.move_facts(tok,tag,same)
        self.assertTrue(torch.allclose(less[:,3],base[:,3]/2,atol=1.e-6))
        self.assertEqual(float(less[:,5].detach().abs().sum()),0.)
        self.assertTrue(torch.equal(less[:,[1,6]],base[:,[1,6]]))
        tok[0,2,2]=555
        after=net.move_facts(tok,tag,same)
        self.assertFalse(torch.equal(after[:,1],less[:,1]))
        self.assertTrue(torch.equal(after[:,3:],less[:,3:]))

    def test_action_information_chain(self):
        x=torch.zeros((1,6,40),dtype=torch.int)
        links=torch.zeros((1,6,16),dtype=torch.int)
        for i,(kind,action,target,mega) in enumerate([(1,2,3,0),(1,2,3,1),(1,2,4,0),(1,3,4,0),(2,5,0,0)]):
            links[0,i,1]=action
            links[0,i,3:6]=torch.tensor([kind,target,mega])
            links[0,i,11]=3
        p=torch.tensor([[.1,.2,.1,.2,.4,0.]])
        z=torch.tensor([[-2.,-1.,2.,-2.,1.,-torch.inf]])
        s=decompose(x,links,p,z)
        info=[s[k] for k in ['whichKind','whichAction','whichTarget','whichMechanic']]
        self.assertAlmostEqual(float(sum(info)),float(s['kl']),places=7)
        self.assertTrue(all(v>=0 for v in info))
        self.assertTrue(s['missedSwitch'])
        self.assertTrue(s['selectedEmpty'])
        self.assertEqual(float(s['right']),0.)
        links[0,0]=links[0,1]
        with self.assertRaises(ValueError):decompose(x,links,p,z)

    def test_dashboard_counts_only_requested_games(self):
        dashboard=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools'/'cts-dashboard.py'))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['S6-smoke-A9','S6-A','S6-E','S6-G']:
                cfg=dict(id=name,both=name!='S6-G',actorOnly=name=='S6-G',count=10,teach=True,plan='S6-01',split='train01')
                (root/(name+'-config.json')).write_text(json.dumps(cfg))
            (root/'S6-data-A').mkdir()
            (root/'S6-data-A'/'checkpoint.json').write_text('{"kept":92}')
            totals=dashboard['workstreams'](root,[dict(runId='S6-A',attempted=10,complete=9,mapped=92),
                                               dict(runId='S6-data-A',kept=23,finished=True)])
            stats={t['id']:t for t in totals}
            self.assertEqual(len(stats),3)
            self.assertEqual(sum(r['target'] for r in totals),30)
            self.assertEqual(stats['S6-01']['encoded'],92)
            self.assertEqual(stats['S6-01']['finished'],1)
            self.assertEqual(stats['S6-01']['matches'],9)
            self.assertEqual(stats['Svarspolicy']['label'],'Egna beslut')

    def test_on_policy_sequence_and_control(self):
        labels=[dict(pair=11,seat=seat,y=y,step=s,actor=dict(name='base',probability=.5,value=v))
                for seat,y in [('p1',1.),('p2',0.)] for s,v in [(8,.6),(2,.4)]]
        labels.append(dict(pair=12,seat='p1',y=0.,step=4,actor=dict(name='other')))
        own=episodes(labels,'base',.8)
        self.assertEqual(len(own),4)
        self.assertTrue(np.allclose([r['advantage'] for r in own],[.52,.4,-.28,-.6]))
        with self.assertRaises(ValueError):episodes(labels+[labels[0]],'base',.8)
        prev=torch.tensor([[0.,0.,-torch.inf]]*2)
        choice=torch.tensor([0,1])
        meta=torch.tensor([[.5,.4,.52],[.5,.6,-.6]])
        self.assertEqual(check_behavior(prev,meta[:,1],choice,meta).abs().sum(),0)
        with self.assertRaises(ValueError):check_behavior(prev,meta[:,1]+.01,choice,meta)
        next_z=torch.tensor([[2.,0.,-torch.inf]]*2,requires_grad=True)
        measure=objectives(next_z,prev,prev.softmax(-1),choice,meta[:,0],meta[:,2],.15)
        self.assertTrue(measure.isfinite().all())
        self.assertTrue(torch.allclose(measure[:,0],torch.tensor([-.52*1.15,.6*.85])))
        self.assertTrue(torch.allclose(measure[:,1],measure[:,2]))
        measure[:,0].sum().backward()
        self.assertEqual(float(next_z.grad.abs().sum()),0)
        with self.assertRaises(ValueError):objectives(next_z,prev,prev.softmax(-1),torch.tensor([0,2]),meta[:,0],meta[:,2],.15)
        ref=ContextNet(Config(width=32,heads=1,layers=1,duels=True,direct=True,dropout=.12))
        actor=actor_from(ref)
        self.assertFalse(actor.training)
        self.assertTrue(actor.exchange[1].weight.requires_grad)
        self.assertFalse(actor.value[0][0].weight.requires_grad)
        self.assertFalse(actor.final.weight.requires_grad)
        self.assertEqual(changed(ref,actor),[])
        with torch.no_grad():actor.local[1].weight.add_(.1)
        self.assertEqual(changed(ref,actor),['local.1.weight'])

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(19)
        torch.set_num_threads(1)

    def test_stream_and_two_views(self):
        labels=[dict(pair=43,seat=seat,y=y,step=s,actor=dict(probability=.35,value=.58))
                for s in range(7) for seat,y in [('p1',1.),('p2',0.)]]
        self.assertEqual(list(check_decisions(labels,True)),[43])
        for bad in (labels+[labels[0]],labels[:-1]+[dict(labels[-1],y=1.)],
                    labels[:-1]+[dict(labels[-1],actor=None)]):
            with self.assertRaises(ValueError):check_decisions(bad,True)
        parts=[[dict(id=j,n=4+j%9,m=12+j%63) for j in range(i,i+11)] for i in range(0,181,11)]
        def epoch(seed):
            return [[r['id'] for r in b] for b in windows(parts,lambda p:p,16,random.Random(seed),True,37)]
        batches=epoch(713)
        self.assertEqual(sorted(j for b in batches for j in b),list(range(187)))
        self.assertEqual(len(batches),12)
        self.assertEqual(sum(len(b)!=16 for b in batches),1)
        self.assertEqual(batches,epoch(713))
        self.assertNotEqual(batches,epoch(714))

    def test_team_sensitivity_does_not_count_duplicate_games_as_independent(self):
        pairs=[(i,j) for i in range(5) for j in range(i)]
        scores=[int(0 in g) for g in pairs]
        a=roster_jackknife(scores,pairs)
        b=roster_jackknife(scores*4,pairs*4)
        self.assertAlmostEqual(a['se'],b['se'])
        self.assertEqual(a['lo'],0)
        self.assertEqual(a['hi'],.5)
        self.assertEqual(a['rosters'],5)
        with self.assertRaises(ValueError):roster_jackknife([0.,1.],[(0,1),(1,2)])

    def test_decision_returns_are_seat_local(self):
        labels=[dict(pair=41,seat=seat,y=y,teacher=v,step=s) for seat,y in [('p1',1.),('p2',0.)]
                for s,v in [(8,.9),(0,.2),(3,.6)]]
        lambda_targets(labels,1.)
        self.assertEqual([r['return_target'] for r in labels],[1.]*3+[0.]*3)
        lambda_targets(labels,.8)
        for observed,expected in zip(labels,[1.,.904,.98,0.,.264,.18]):
            self.assertAlmostEqual(observed['return_target'],expected)
        lambda_targets(labels,0.)
        self.assertEqual([r['return_target'] for r in labels],[1.,.6,.9,0.,.6,.9])
        with self.assertRaises(ValueError):lambda_targets(labels+[labels[1]],.3)
        with self.assertRaises(ValueError):lambda_targets(labels,-.3)
        with self.assertRaises(ValueError):check_decisions([dict(pair=1,y=1,step=0)],True)
        self.assertEqual(list(check_decisions([dict(pair=1,y=1,step=0)],False)),[1])

    def test_action_and_padding(self):
        for critics in (1,4):
            net=ContextNet(Config(width=64,heads=2,layers=1,critics=critics))
            t,l,f,s=(torch.from_numpy(a) for a in blank(2,8,7))
            t[:,:7,0]=1
            t[:,1:7,1]=torch.arange(1,7)
            t[:,4:7,12]=torch.tensor([1024,1024,2048])
            f[:,0]=1
            s[:,0,:3]=torch.tensor([4,5,6])
            l[:,:2,3]=1
            l[:,:2,11]=1
            l[:,0,2]=2
            l[:,1,2]=3
            logits,v,reply,sets=out=net(t,l,f,s)
            self.assertTrue(torch.isneginf(logits[:,2:]).all())
            self.assertEqual(list(v.shape),[2,critics])
            self.assertTrue(torch.equal(logits[0],logits[1]))
            self.assertFalse(torch.equal(logits[:,0],logits[:,1]))
            self.assertTrue(torch.allclose(sets[:,0].softmax(-1)[:,2],torch.tensor([.5,.5])))
            torch.nn.init.normal_(net.set_adjust[-1].weight)
            self.assertTrue(torch.allclose(net(t,l,f,s)[-1][:,0].softmax(-1)[:,2],torch.tensor([.5,.5]),atol=1.e-5))
            target=torch.zeros_like(logits)
            target[:,0]=.8
            target[:,1]=.2
            nxt=torch.tensor([[17,0],[0,0]])
            survive=torch.zeros_like(s,dtype=torch.bool)
            survive[0,0,1]=True
            labels=(target,torch.tensor([1.,0.]),nxt,survive,torch.tensor([masks(1,i) for i in [3,4]]),torch.tensor([0,1]))
            kl,value,entropy,action,observed,setloss,usable=reductions(net(t,l,f,s),labels,s)
            self.assertTrue(usable.sum()==1 and observed.sum()==1)
            self.assertEqual(float(action[1].sum().detach()),0)
            self.assertEqual(float(setloss[1].sum().detach()),0)
            (kl.mean()+value.mean()+action.mean()+setloss.mean()).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))

    def test_raw_evidence_updates_and_padding_invariance(self):
        torch.manual_seed(197)
        a=ContextNet(Config(width=48,heads=2,layers=1)).eval()
        torch.manual_seed(197)
        b=ContextNet(Config(width=48,heads=2,layers=1,direct=True,groups=True,dropout=.2)).eval()
        self.assertTrue(all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items()))
        t,l,f,s=(torch.from_numpy(a) for a in blank(2,10,5))
        t[:,:6,0]=torch.tensor([1,2,4,3,3,5])
        t[:,:6,1]=torch.tensor([0,44,44,54,55,55])
        t[:,1,3]=t[:,2,3]=7
        t[:,2,36:]=torch.tensor([211,307,3144,3553])
        t[:,3:5,12:14]=torch.tensor([[99,142],[3000,3041]])
        f[:]=torch.tensor([3,4])
        l[:,0,:8]=torch.tensor([1,2,3,1,3,0,-1,1])
        l[:,1,:8]=torch.tensor([1,2,4,1,4,0,-1,1])
        l[:,2,:8]=torch.tensor([1,4,0,2,2,0,0,0])
        z=b(t,l,f,s)[0]
        self.assertEqual(list(z.shape),[2,5])
        self.assertTrue(torch.isneginf(z[:,3:]).all())
        self.assertFalse(torch.allclose(z[:,0],z[:,1]))
        small=b(t[:1,:6],l[:1,:3],f[:1],s[:1])[0]
        self.assertTrue(torch.allclose(z[:1,:3],small,atol=2.e-6))
        b.train()
        loss=-b(t,l,f,s)[0].log_softmax(-1)[:,1].mean()
        loss.backward()
        for layer in (b.reference[0],b.raw,b.group[0]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(),0.)

    def test_opponent_edges_masking_targets_and_switches(self):
        torch.manual_seed(29)
        net=ContextNet(Config(width=48,heads=2,layers=1,direct=True,groups=True,duels=True)).eval()
        t,l,f,s=(torch.from_numpy(a) for a in blank(2,9,6))
        t[:,:7,0]=torch.tensor([1,2,2,4,3,3,2])
        t[:,:7,1]=torch.tensor([0,31,32,31,33,34,35])
        t[:,3,36:]=torch.tensor([80,90,130,148])
        t[:,4:6,12:14]=torch.tensor([[3001,3100],[1002,1025]])
        f[:]=torch.tensor([4,5])
        l[:,0,:8]=torch.tensor([1,3,4,1,3,0,1,-1])
        l[:,1,:8]=torch.tensor([1,3,5,1,4,0,1,-1])
        l[:,2,:8]=torch.tensor([1,6,0,2,2,0,0,0])
        l[:,:3,8:]=torch.tensor([2,0,0,3,2,0,0,0])
        z=net(t,l,f,s)[0]
        self.assertTrue(z[:,:3].isfinite().all() and z[:,3:].isneginf().all())
        self.assertTrue(torch.allclose(z[0],z[1]))
        self.assertFalse(torch.allclose(z[:,0],z[:,1]))
        # A joint swap of the foe axes leaves the edge aggregation unchanged.
        q=l.long().reshape(2,6,2,8)
        h=net.encode(t)
        x=torch.randn(2,6,2,48)
        e=net.interactions(x,x,h,t,f,q)
        q2=q.clone()
        q2[...,6:]=q[...,6:].flip(-1)
        t2=t.clone()
        t2[:,3,36:]=t[:,3,36:].reshape(2,2,2).flip(1).reshape(2,4)
        self.assertTrue(torch.allclose(e,net.interactions(x,x,h,t2,f.flip(1),q2),atol=2.e-6))
        self.assertTrue(torch.equal(torch.zeros_like(e),net.interactions(x,x,h,t,torch.zeros_like(f),q)))
        # A switch also looks at visible opponents. It is not type-filtered.
        (-z.log_softmax(-1)[:,2].mean()).backward()
        for layer in (net.intention,net.obstacle,net.relative,net.exchange[1],net.merge[-1]):
            self.assertTrue(layer.weight.grad.isfinite().all())
            self.assertGreater(layer.weight.grad.abs().sum().item(),0.)

    def test_q_reweights_only_the_legal_policy_and_preserves_critic(self):
        torch.manual_seed(38)
        actor=ContextNet(Config(width=48,heads=2,layers=1,direct=True,groups=True,duels=True)).eval()
        actor.requires_grad_(False)
        t,l,f,s=(torch.from_numpy(a) for a in blank(3,8,7))
        t[:,:6,0]=torch.tensor([1,2,2,4,3,3])
        t[:,:6,1]=torch.tensor([0,31,32,31,33,34])
        f[:]=torch.tensor([4,5])
        l[:,0,:8]=torch.tensor([1,3,4,1,3,0,1,-1])
        l[:,1,:8]=torch.tensor([1,3,5,1,4,0,1,-1])
        l[:,:2,8:]=torch.tensor([2,0,0,3,2,0,0,0])
        head=QualityHead(48)
        net=QualityPolicy(actor,head,1.,4.)
        base=actor(t,l,f,s)
        initial=net(t,l,f,s)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(initial,base)))
        opt=torch.optim.Adam(head.parameters(),lr=.01)
        for i in range(3):
            opt.zero_grad()
            (-net(t,l,f,s)[0].log_softmax(-1)[:,1].mean()).backward()
            self.assertTrue(all(x.grad is None for x in actor.parameters()))
            opt.step()
        after=net(t,l,f,s)
        self.assertGreater(float(after[0].softmax(-1)[0,1].detach()),float(base[0].softmax(-1)[0,1]))
        self.assertTrue(after[0][:,2:].isneginf().all())
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(after[1:],base[1:])))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(actor(t,l,f,s),base)))
        with self.assertRaises(ValueError):QualityPolicy(actor,head,1.,13.)

    def test_vote_preserves_menu_and_versions(self):
        a=ContextNet(Config(width=48,heads=2,layers=1)).eval()
        b=ContextNet(Config(width=48,heads=2,layers=1,direct=True)).eval()
        t,l,f,s=(torch.from_numpy(a) for a in blank(2,7,5))
        t[:,:4,0]=torch.tensor([1,2,4,3])
        t[:,1,36:]=torch.tensor([100,200,300,400])
        t[:,2,36:]=torch.tensor([1001,2500,3110,3400])
        f[:]=torch.tensor([3,0])
        l[:,0,:8]=torch.tensor([1,2,3,1,3,0,2,1])
        l[:,1,:8]=torch.tensor([1,2,0,1,4,0,2,1])
        x=t.clone()
        x[:,2,36:]=0
        ap,av,_,_=a(x,l,f,s)
        bp,bv,br,_=b(t,l,f,s)
        for mode in ('logit','probability'):
            m=Vote([(a,1.,True,False,False),(b,1.,False,True,False)],[.25,.75],mode).eval()
            z,v,r,_=m(t,l,f,s)
            expected=(.25*ap+.75*bp).softmax(-1) if mode=='logit' else .25*ap.softmax(-1)+.75*bp.softmax(-1)
            self.assertTrue(torch.allclose(z.softmax(-1),expected,atol=1.e-6))
            self.assertTrue(torch.allclose(v.sigmoid(),.25*av.sigmoid()+.75*bv.sigmoid(),atol=1.e-6))
            self.assertTrue(torch.allclose(br.softmax(-1),r.softmax(-1),atol=1.e-6))
            self.assertTrue(torch.isneginf(z[:,2:]).all())
        self.assertEqual(int(t[0,2,36]),1001)

    def test_preview_permutation_and_support(self):
        x=torch.zeros((2,36,40),dtype=torch.int16)
        x[:,0:6,0]=1
        x[:,6:12,0]=2
        x[:,12:,0]=3
        x[:,:,2]=torch.arange(1,37)
        perm=[1,0,2,3,4,5]
        x[1,:6]=x[0,perm]
        x[1,6:12]=x[0,6:12].flip(0)
        x[1,12:]=x[0,12:].reshape(6,4,-1)[perm].flip(1).reshape(24,-1)
        self.assertEqual(len(set(TO_CATS)),90)
        self.assertTrue(all(TO_CATS.count(i)==4 for i in range(90)))
        mapped=[OPTIONS.index(canonical([perm[v] for v in o])) for o in OPTIONS]
        for net in [BringPolicy(64,1,2).eval(),BringPolicy(64,1,2,.1,True).eval()]:
            logits=net(x)
            self.assertTrue(torch.allclose(logits[0,mapped],logits[1],atol=2.e-6))
            p=logits[:,net.order].softmax(-1)
            self.assertTrue(torch.allclose(torch.stack([p[:,net.order==i].sum(1) for i in range(90)],1),logits.softmax(-1)))

    def test_base_correction_is_bounded_and_preserves_zero_mass(self):
        p=torch.tensor([[.3,.7,0.]])
        lp,kl,h=combine(torch.zeros_like(p),p)
        self.assertTrue(torch.allclose(lp.exp(),p))
        self.assertAlmostEqual(float(kl),0.,places=6)
        z=torch.tensor([[100.,-100.,24.]],requires_grad=True)
        out=measure(z,p,torch.tensor([0]),torch.tensor([1.]),torch.tensor([0.]),'clipped')
        self.assertAlmostEqual(float(out[0].detach()),-1.2,places=5)
        self.assertEqual(float(combine(z,p)[0].exp()[0,-1].detach()),0)
        (out[0]+out[1]).sum().backward()
        self.assertTrue(z.grad.isfinite().all())

    def test_games_weighted_equally(self):
        y=np.array([1.,0.,0.,0.])
        logits=np.array([0.,-50.,-50.,-50.])
        group=np.array([0,1,1,1])
        b,l=match_scores(y,logits,group,1.)
        self.assertAlmostEqual(b.mean(),.125)
        self.assertAlmostEqual(l.mean(),np.log(2)/2)
        self.assertTrue(.25<=calibrate(y,logits,group)<=4)

    def test_paired_inference(self):
        e=bootstrap([0.,0.,0.])
        self.assertEqual(e['ci'],[0.,0.])
        self.assertAlmostEqual(bootstrap([.25,.25,-.5])['score'],0.)
        x=[0.,0.,1.,1.]
        self.assertEqual(bootstrap(x,clusters=[1,1,2,2])['clusters'],2)
        self.assertEqual(estimate_n(.214),899)

    def test_interaction_on_common_mirrors(self):
        x=np.array([[[0.,0.],[1.,0.],[.5,.5],[1.,1.]],[[np.nan,1.],[0.,0.],[0.,0.],[0.,0.]]])
        res=effects(x,5)
        self.assertEqual(res['complete'],1)
        self.assertEqual(res['effects']['interaction']['score'],0.)
        self.assertEqual(res['effects']['interaction']['allAttemptsBounds'],[.25,.5])

    def test_conditional_menu(self):
        q=torch.zeros((1,6,2,8),dtype=torch.long)
        q[0,:5,0,3]=1
        q[0,:5,0,1]=torch.tensor([7,8,7,9,7])
        q[0,3,0,5]=1
        first=torch.zeros((1,6),requires_grad=True)
        second=torch.tensor([[np.log(2.),-11.,0.,99.,0.,0.]],requires_grad=True)
        p=conditional_logits(first,second,q).softmax(-1)
        self.assertTrue(torch.allclose(p,torch.tensor([[2.,4.,1.,4.,1.,0.]])/12))
        idx=torch.tensor([5,1,0,3,2,4])
        shuffled=conditional_logits(first[:,idx],second[:,idx],q[:,idx]).softmax(-1)
        self.assertTrue(torch.allclose(p[:,idx],shuffled))
        (-p[0,0].log()).backward()
        self.assertTrue(second.grad.isfinite().all() and first.grad.isfinite().all())
        self.assertAlmostEqual(second.grad[0,1].item(),0.)
        self.assertAlmostEqual(second.grad[0,5].item(),0.)

    def test_losses(self):
        ref=torch.tensor([[0.,0.]])
        targets=torch.tensor([[[0.,1.,1.]]])
        self.assertLess(float(loss_for(torch.tensor([[2.,1.]]),ref,targets)),float(loss_for(ref,ref,targets)))
        advantage=torch.tensor([1.])
        favored=clipped(torch.tensor([[30.,0.]]),torch.tensor([0]),torch.tensor([-np.log(2.)]),advantage)
        self.assertAlmostEqual(float(favored),-1.2,places=5)
        self.assertEqual(float(loss_for(ref,ref,torch.zeros_like(targets))),0.)

    def test_paired_trajectory_sampling(self):
        def row(pair,step,phase,width):
            return dict(pair=pair,step=step,phase=phase,m=width,n=100-width,y=step%2)
        a=[row(7,1,'early',50),row(7,2,'early',65),row(7,5,'late',10),row(4,1,'early',15)]
        b=[row(7,2,'early',10),row(7,6,'late',50),row(7,3,'mid',30),row(2,1,'early',44)]
        x,m=paired_subset(a,b,3)
        y,n=paired_subset(b,list(reversed(a)),3)
        self.assertEqual(m,n)
        self.assertEqual(m['games'],1)
        self.assertEqual(m['phases'],{'early':1,'late':1})
        self.assertEqual([v['bucket'] for v in x],[v['bucket'] for v in y])
        self.assertEqual(m['ownExcluded'],2)
        xx,_=paired_subset([{**r,'y':1-r['y']} for r in a],b,3)
        self.assertEqual([v['step'] for v in x],[v['step'] for v in xx])
        with self.assertRaises(ValueError):paired_subset(a+a,b,3)
        with self.assertRaises(ValueError):paired_subset(a,[row(9,1,'early',10)],3)


if __name__=='__main__':unittest.main()
