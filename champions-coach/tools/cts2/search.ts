/** Bounded Showdown lookahead from player information. No access to the actual live battle. */
import { Battle } from 'pokemon-showdown';
import { otherSide,type Player } from '../../src/choices';
import { scramble } from '../paired-match';
import { buildFeatures,indexCatalog } from './features';
import { ctsMenu,view,uncertainRequest,type View, type OwnRequest } from './menu';
import { auditResponse,normalize,payoff,solve,type Matrix } from './matrix';
import { advance,probabilities,randomAt,rng,sample,seats,terminalScore,sensitiveDecision } from './policy';
import { recoverOwn,worlds,type OwnState } from './world';
import type { Ask,Answer } from './service';

type Catalog=ReturnType<typeof indexCatalog>;
export type Search={retrySpread?:boolean;retryEvents?:boolean;uniqueItems?:boolean;distill?:boolean;worlds:number;own:number;replies:number;seeds:number;through:number;risk:number;
  choice:'max'|'sample'|'mixed'|'counter';iterations?:number;prior?:boolean;auditSeeds?:number;guided?:boolean;
  reconstructionMs?:number;from?:number;regularization?:number;spread?:boolean;rolloutTurns?:number};
export type Memory={initial:OwnRequest;command:string;state?:OwnState};
type Diagnostic={mode:'verified-search'|'estimated-search'|'policy-reserve';fallback?:string;changed:boolean;
  terminalCells?:number;
  heldPolicy?:number[];
  heldMatrices?:Matrix[];
  mismatch?:Record<string,number>;
  target?:{indices:number[];prob:number[];prior:number[];menu:string[];input:unknown};
  branches:number;hypotheses:number;attempts:number;firstMs:number;rejections?:Record<string,number>;
  unknown?:number;conditioned?:number;ambiguousOwn?:number;initialWorst?:number;mixedWorst?:number;initialFixed?:number;mixedFixed?:number;
  gap?:number;forecast?:number;support?:number;responseAudit?:Record<string,ReturnType<typeof auditResponse>>};
export type Advice={command:string;meta:Diagnostic};
type Estimation={score:number;terminal:boolean};
export const preset:Search={worlds:3,own:3,replies:3,seeds:2,through:1,risk:1,choice:'mixed',iterations:200};
export function validConfig(s:Search) {
  if(s.rolloutTurns!==undefined&&(!s.distill||!Number.isInteger(s.rolloutTurns)||s.rolloutTurns<1||s.rolloutTurns>12))return false;
  return [s.worlds,s.own,s.replies,s.seeds,s.through,s.iterations??128].every(x=>Number.isSafeInteger(x)&&x>0)&&
    Number.isSafeInteger(s.auditSeeds??0)&&(s.auditSeeds??0)>=0&&
    Number.isInteger(s.from??1)&&(s.from??1)>=1&&(s.from??1)<=s.through&&
    (s.reconstructionMs===undefined||Number.isInteger(s.reconstructionMs)&&s.reconstructionMs>=20&&s.reconstructionMs<=750)&&
    (s.regularization===undefined||s.regularization>=0&&s.regularization<=1)&&(!s.spread||s.guided===true)&&
    s.worlds>=2&&s.own>=2&&s.worlds*s.own*s.replies*(s.seeds+(s.auditSeeds??0))<=192&&
    s.risk>=0&&s.risk<=1&&['max','sample','mixed','counter'].includes(s.choice);
}
export function shortlist(p:number[],count:number,first?:number){
  const indices=p.map((_,i)=>i).sort((a,b)=>p[b]-p[a]||a-b);
  if(first!==undefined)indices.unshift(...indices.splice(indices.indexOf(first),1));
  return indices.slice(0,count);
}
// The caller must pass the same identity when accepting the quick choice and
// its refinement. The model input itself contains no game ID or match seed.
export function binding(room:string,seat:Player,requestId:number,v:View){
  if(v.side!==seat||v.request.side.id!==seat)throw Error('Different seat');
  return Bun.CryptoHasher.hash('sha256',JSON.stringify([room,seat,requestId,v.request,v.log]),'hex');
}
export function acceptRefinement(token:string,now:string,menu:string[],candidate:string){
  return token===now&&menu.includes(candidate)?candidate:null;
}

export async function search(v:View,mem:Memory,menu:string[],catalog:Catalog,ask:Ask,name:string,history:number,
  plan:Search,started:number,limit:number,decisionSeed:number,temperature:number,
  quick?:(command:string)=>void,champions=false,guard=false,benchUpdates=false):Promise<Advice>{
  if(!validConfig(plan)||!menu.length||v.side!==v.request.side.id)throw Error('Invalid search');
  const end=started+limit-250;
  const root=buildFeatures(v,menu,catalog,history,champions,benchUpdates);
  const own=v.side,foe=otherSide(own);
  const inWindow=root.state.turn>=(plan.from??1)&&root.state.turn<=plan.through&&!v.request.forceSwitch&&menu.length>1;
  const query={...root.input,belief:inWindow&&!plan.prior};
  const draw=randomAt(decisionSeed,0,410139);
  let proposal:Answer&{posterior?:number[][]}=menu.length===1?{logits:[0],value:.5}:await ask(name,query);
  if(guard&&sensitiveDecision(proposal.logits,temperature,draw))proposal=await ask(name,{...query,singleton:true});
  if(proposal.logits.length!==menu.length)throw Error('Wrong action count');
  const base=probabilities(proposal.logits,temperature);
  const played=sample(base,draw);
  const first=menu[played];
  if(quick)quick(first);
  const meta:Diagnostic={mode:'policy-reserve',changed:false,branches:0,hypotheses:0,attempts:0,firstMs:performance.now()-started};
  const fallback=(reason:string)=>({command:first,meta:{...meta,fallback:reason}});
  if(!inWindow)return fallback(menu.length===1?'only-choice':v.request.forceSwitch?'replacement':'outside-window');
  if(uncertainRequest(v.request))return fallback('uncertain-legality');
  if(performance.now()>end-200)return fallback('clock-before-simulation');
  try {
    if(!mem.state)mem.state={roster:recoverOwn(mem.initial),command:mem.command};
  }catch{return fallback('own-stats')}
  meta.ambiguousOwn=mem.state.roster.ambiguity;
  const stable=Number.parseInt(Bun.CryptoHasher.hash('sha256',root.input.tokens,'hex').slice(0,8),16);
  const prefix=await worlds(v,mem.state,root,catalog,{seed:stable,requested:plan.worlds,
    diagnostic:plan.distill&&plan.guided?(meta.mismatch={}):undefined,
    retryEvents:plan.distill&&plan.retryEvents,
    retrySpread:plan.distill&&plan.retrySpread,
    attempts:Math.max(32,plan.worlds*16),deadline:Math.min(end-200,performance.now()+(plan.reconstructionMs??(root.state.turn===1?450:750))),
    posterior:'posterior' in proposal?proposal.posterior:undefined,later:plan.through>1,guided:plan.guided,spread:plan.spread,uniqueItems:plan.uniqueItems});
  meta.attempts=prefix.attempts;meta.hypotheses=prefix.result.length;meta.rejections=prefix.excluded;
  meta.unknown=prefix.result.reduce((s,w)=>s+w.unknown,0);
  meta.conditioned=prefix.result.filter(w=>w.conditioned).length;
  if(prefix.result.length<2)return fallback('too-few-compatible-worlds');
  // The domain of the simultaneous game is chosen before the lottery.
  // A local best responder cannot infer even membership of the sampled choice.
  const unrestricted=probabilities(proposal.logits,1);
  const actions=shortlist(unrestricted,plan.own);
  meta.support=actions.reduce((s,i)=>s+unrestricted[i],0);
  const myPrior=normalize(actions.map(i=>unrestricted[i]));
  const games:Matrix[]=[];
  const checks:Matrix[]=[];
  const audit=plan.auditSeeds??0;
  let allTerminal=true;
  // All continuation policies see only their own request and public history
  // inside the hypothetical world. No opponent can read the sampled action.
  async function infer(b:Battle,side:Player,options:string[]){
    const data=buildFeatures(view(b,side),options,catalog,history,champions,benchUpdates);
    return ask(name,data.input);
  }
  async function finish(fork:Battle,seed:number):Promise<Estimation|null>{
    let remaining=plan.rolloutTurns??0;
    for(let depth=0;depth<4+3*(plan.rolloutTurns??0);depth++){
      if(fork.ended)return {score:terminalScore(fork,own),terminal:true};
      if(performance.now()>=end-100)return null;
      const moving=fork[own].requestState==='move';
      if(moving&&remaining===0){
        // Value is a function of state, independent of which action is scored.
        const position=buildFeatures(view(fork,own),['pass, pass'],catalog,history,champions,benchUpdates);
        const estimate=await ask(name,position.input);
        return {score:estimate.value,terminal:false};
      }
      const acts:[Player,string][]=[];
      for(const seat of seats.filter(s=>fork[s].requestState)){
        if(fork[seat].requestState!=='switch'&&!(moving&&fork[seat].requestState==='move'))return null;
        const choices=ctsMenu(fork,seat,moving&&uncertainRequest(fork[seat].activeRequest));
        if(!choices.length)return null;
        const cmd=choices.length===1?choices[0]:choices[sample(probabilities((await infer(fork,seat,choices)).logits),
          randomAt(seed,depth,seat==='p1'?170021:90933))];
        acts.push([seat,cmd]);
      }
      if(moving)remaining--;
      if(!acts.length||advance(fork,acts))return null;
    }
    return null;
  }
  for(const [world,w] of prefix.result.entries()){
    if(performance.now()>=end-120)return fallback('simulation-budget');
    const b=w.battle;
    if(b[foe].requestState!=='move')return fallback('no-simultaneous-reply');
    const uncertain=uncertainRequest(b[foe].activeRequest);
    const replies=ctsMenu(b,foe,uncertain);
    if(!replies.length)return fallback('no-reply-menu');
    const p=probabilities((await infer(b,foe,replies)).logits,1);
    const opponents=shortlist(p,plan.replies);
    const prior=normalize(opponents.map(i=>p[i]));
    const values=actions.map(()=>opponents.map(()=>0));
    const unobserved=actions.map(()=>opponents.map(()=>0));
    const state=b.toJSON();
    for(let seed=0;seed<plan.seeds+audit;seed++){
      if(performance.now()>=end-120)return fallback('simulation-budget');
      const branchSeed=scramble(stable,seed,423751);
      const scores=await Promise.all(actions.flatMap((i,a)=>opponents.map(async(j,k)=>{
        const fork=Battle.fromJSON(structuredClone(state));
        fork.prng=rng(branchSeed);
        const error=advance(fork,seats.map(s=>[s,s===own?menu[i]:replies[j]]));
        meta.branches++;
        if(error)return null;
        const value=await finish(fork,branchSeed);
        if(!value||!Number.isFinite(value.score)||value.score<0||value.score>1)return null;
        if(!value.terminal)allTerminal=false;
        else if(plan.distill)meta.terminalCells=(meta.terminalCells??0)+1;
        if(seed<plan.seeds)values[a][k]+=value.score/plan.seeds;
        else unobserved[a][k]+=value.score/audit;
        return value;
      })));
      if(scores.some(s=>!s))return fallback(performance.now()>end-200?'simulation-budget':'incomplete-cell');
    }
    games.push({weight:1,values,prior});
    if(audit)checks.push({weight:1,values:unobserved,prior});
  }
  if(performance.now()>=end)return fallback('late-matrix');
  // A bounded log-policy prior can regularize noisy small matrices. Raw
  // audit payoffs and every reported score remain on the original scale.
  const alpha=plan.regularization??0;
  const penalized=alpha?games.map(g=>({...g,values:g.values.map((row,i)=>row.map(v=>
    (v+alpha*(1+Math.log(Math.max(myPrior[i],Math.exp(-12)))/12))/(1+alpha)))})):games;
  const solution=solve(penalized,myPrior,plan.iterations,plan.risk);
  const benchmark=payoff(games,myPrior);
  const pure=actions.map((_,i)=>payoff(penalized,actions.map((_,j)=>Number(j===i))));
  const strategies={
    mixed:solution.policy,
    max:probabilities(pure.map(x=>x.fixed),0),
    counter:probabilities(pure.map(x=>x.worst),0),
    sample:probabilities(pure.map(x=>x.fixed),.1),
    neural:myPrior,
    greedy:myPrior.map((_,i)=>Number(i===0)),
  };
  const policy=strategies[plan.choice];
  if(plan.distill&&audit&&plan.choice==='mixed'){
    const held=alpha?checks.map(g=>({...g,values:g.values.map((row,i)=>row.map(v=>
      (v+alpha*(1+Math.log(Math.max(myPrior[i],Math.exp(-12)))/12))/(1+alpha)))})):checks;
    meta.heldPolicy=solve(held,myPrior,plan.iterations,plan.risk).policy;
    meta.heldMatrices=checks;
  }
  if(audit)meta.responseAudit=Object.fromEntries(Object.entries(strategies)
    .map(([k,p])=>[k,auditResponse(games,checks,p)]));
  if(performance.now()>=end)return fallback('late-solve');
  const chosen=actions[sample(policy,draw)];
  // Even an event-consistent reconstruction remains a hypothesis. Distinguish
  // actual terminal Showdown scores from network-estimated leaves.
  meta.mode=allTerminal&&!meta.conditioned?'verified-search':'estimated-search';
  meta.changed=chosen!==played;
  if(plan.distill)meta.target={indices:actions,prob:[...policy],prior:myPrior,menu,input:root.input};
  meta.gap=solution.upper-solution.lower;
  meta.initialWorst=benchmark.worst;
  meta.initialFixed=benchmark.fixed;
  const raw=payoff(games,solution.policy);
  meta.mixedWorst=raw.worst;
  meta.mixedFixed=raw.fixed;
  meta.forecast=payoff(games,policy).fixed;
  return {command:menu[chosen],meta};
}
