import { Battle } from 'pokemon-showdown';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { otherSide, type Player } from '../../src/choices';
import { eliteEncoder } from '../../src/elite-observation';
import type { SmogonSet } from '../../src/smogon-priors';
import { scramble } from '../paired-match';
import { advance, allocation, alternatives, isSwitch, make, menu, probabilities, randomAt, rng, sample,
  seats, stageOf, terminalScore, uncertain } from './policy';
import { connect, pack, type Ask, type Answer } from './service';
import type { Pair } from './schedule';

type Choice={selected:number;commands:string[];p:number[];value:number;input:ReturnType<typeof pack>};
type Turn=[Player,string][];
type Point={state:unknown;own:Choice;step:number;stage:string;turn:number;after:string[];prefix:Turn[]};
export type Task={pair:Pair;pilot:boolean;repeats:number;check:number;adaptive:boolean;split:string};
let encode: ReturnType<typeof eliteEncoder>;
const init=(p:SmogonSet[])=>{encode=eliteEncoder(p)};
const population=['T3','B','G37'];
async function collect(task:Task,ask:Ask) {
  const {pair,pilot}=task;
  const {source,side,phase:planned}=allocation(pair.id);
  const foe=otherSide(side);
  const trace:Turn[]=[];
  const stats={lookups:0,hits:0,turns:0,branches:0,cache:0,aborts:{} as Record<string,number>};
  const base={id:pair.id,seed:pair.seed,source,side,planned,split:task.split,stats};
  const fail=(reason:string)=>({...base,reason});
  const memo=new Map<string,Promise<Answer>>();
  function report(reason:string) {stats.aborts[reason]=(stats.aborts[reason]??0)+1;}
  async function choose(b:Battle,s:Player,policy:string,draw:number):Promise<Choice|null> {
    const commands=menu(b,s);
    if(!commands.length)return null;
    if(commands.length===1)return {selected:0,commands,p:[1],value:.5,input:{stateLength:0,packed:''}};
    const name=b[s].requestState==='teampreview'?'B':policy;
    const input=pack(encode(b,s,commands));
    stats.lookups++;
    const key=name+':'+input.stateLength+':'+Bun.CryptoHasher.hash('sha256',input.packed,'hex');
    let cached=memo.get(key);
    if(!cached) {
      cached=ask(name,input);
      memo.set(key,cached);
    }else stats.hits++;
    const {value,logits}=await cached;
    if(!(value>=0&&value<=1)||logits.length!==commands.length)throw Error('Bad prediction');
    const p=probabilities(logits);
    return {selected:sample(p,draw),commands,p,value,input};
  }
  const b=make(pair);
  const targets=pilot&&planned==='replacement'?'any':planned;
  // Reservoir sampling within each phase, with an independent all-turn fallback.
  let any:Point|undefined, preferred:Point|undefined;
  let eligible=0,matched=0;
  const clock={p1:0,p2:0};
  for(let step=0;!b.ended&&b.turn<=100&&step<400;step++) {
    const actors=seats.filter(s=>b[s].requestState);
    const reason=uncertain(b,actors);
    if(reason)return fail(reason);
    const choices=await Promise.all(actors.map(s=>choose(b,s,s===side?'T3':source,
      randomAt(pair.seed,clock[s]++,s==='p1'?613:919))));
    if(choices.some(x=>!x))return fail('empty-menu');
    const own=choices[actors.indexOf(side)];
    const phase=b[side].requestState;
    const stage=stageOf(b.turn,phase);
    let point:Point|undefined;
    if(own&&own.commands.length>1&&(phase==='move'||(!pilot&&phase==='switch'))&&
        (!pilot||own.commands.some(isSwitch)&&own.commands.some(c=>!isSwitch(c)))) {
      const all=randomAt(pair.seed,step,45017)<1/++eligible;
      const best=stage===targets&&randomAt(pair.seed,step,46013)<1/++matched;
      if(all||best) {
        point={state:structuredClone(b.toJSON()),own,step,stage,turn:b.turn,after:[],prefix:trace.slice()};
        if(all)any=point;
        if(best)preferred=point;
      }
    }
    const commands:Turn=actors.map((s,i)=>[s,choices[i]!.commands[choices[i]!.selected]]);
    const at=b.log.length;
    const error=advance(b,commands);
    if(error)return fail(error);
    if(point)point.after=extractChannelMessages(b.log.slice(at).join('\n'),[0])[0];
    trace.push(commands);
  }
  if(!b.ended)return fail('source-limit');
  const point=preferred??any;
  if(!point)return fail('no-eligible-turn');
  const {own,state,turn,step,stage}=point;
  const {commands,selected}=own;
  const seed=scramble(pair.seed,step,349107);
  const {control,expanded,changed}=alternatives(commands,selected,own.p,seed);
  if(control.length<2)return fail('no-alternative');
  const indices=[...new Set([...control,...expanded])];
  // Opponent decisions use only its own seat and public log, on a fresh copy.
  const template=()=>Battle.fromJSON(structuredClone(state));
  const hasReply=!!template()[foe].requestState;
  const replies=await Promise.all(population.map(async(model,i)=>{
    const choice=hasReply?await choose(template(),foe,model,randomAt(seed,i,13118)):null;
    if(hasReply&&!choice)throw Error('Missing reply menu');
    return {model,protocol:choice?choice.commands[choice.selected]:null,prob:choice?choice.p[choice.selected]:1,
      menu:choice?.commands.length??0};
  }));
  async function branch(index:number,reply:typeof replies[number],branchSeed:number) {
    stats.branches++;
    const fork=template();
    fork.prng=rng(branchSeed);
    const requested:Turn=seats.filter(s=>fork[s].requestState).map(s=>[s,s===side?commands[index]:reply.protocol!]);
    let reason=advance(fork,requested);
    const steps={p1:0,p2:0};
    for(let n=0;!reason&&!fork.ended&&fork.turn<=100&&n<400;n++) {
      stats.turns++;
      const actors=seats.filter(s=>fork[s].requestState);
      reason=uncertain(fork,actors);
      if(reason)break;
      const decisions=await Promise.all(actors.map(s=>choose(fork,s,s===side?'T3':reply.model,
        randomAt(branchSeed,steps[s]++,s==='p1'?7535:8743))));
      if(decisions.some(x=>!x)){reason='empty-menu';break;}
      reason=advance(fork,actors.map((s,i)=>[s,decisions[i]!.commands[decisions[i]!.selected]]));
    }
    if(reason||!fork.ended){report(reason??'branch-limit');return null;}
    return terminalScore(fork,side);
  }
  // Outcome matrix indexed by action, independent seed, then frozen reply policy.
  async function trials(stream:number,n:number) {
    const seeds=Array.from({length:n},(_,i)=>scramble(seed,i,stream));
    const results=indices.map(()=>[] as (number|null)[][]);
    // Keep at most two seeds' worth of live Battle objects per worker.
    for(let j=0;j<n;j+=2) {
      await Promise.all(indices.map(async(index,i)=>{
        const scores=await Promise.all(seeds.slice(j,j+2).map(s=>Promise.all(replies.map(r=>branch(index,r,s)))));
        results[i].push(...scores);
      }));
    }
    return {seeds,results};
  }
  const fit=await trials(88113,task.repeats);
  if(Object.keys(stats.aborts).length)return fail('incomplete-fit');
  const rawMeans=fit.results.map(g=>g.flat().reduce<number>((s,x)=>s+x!,0)/(3*task.repeats));
  if(task.adaptive&&Math.max(...rawMeans)-Math.min(...rawMeans)>=.05&&
     Math.max(...rawMeans)-Math.min(...rawMeans)<=.35) {
    const extra=await trials(99182,task.repeats);
    fit.seeds.push(...extra.seeds);
    fit.results.forEach((v,i)=>v.push(...extra.results[i]));
    if(Object.keys(stats.aborts).length)return fail('incomplete-refine');
  }
  const audit=task.check?await trials(187787,task.check):undefined;
  stats.cache=memo.size;
  return {...base,row:{...own.input,stage,turn,step,planned,eligible,matched,y:terminalScore(b,side),
    selected,baseline:own.value,logProbability:Math.log(own.p[selected]),menu:commands,
    indices,control,expanded,changed,replies,fit,audit,
    // These are offline supervision/reconstruction data. Never forward them to a policy.
    prefix:point.prefix,observedAfter:point.after}};
}
export type Collected=Awaited<ReturnType<typeof collect>>;
connect(init,collect);
