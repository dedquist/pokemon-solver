/** Matched interventions on a recorded public state. Only the simulator owns the battle snapshot. */
import { Battle } from 'pokemon-showdown';
import { otherSide,type Player } from '../../src/choices';
import type { SmogonSet } from '../../src/smogon-priors';
import { scramble } from '../paired-match';
import { make,advance,probabilities,randomAt,rng,sample,seats,terminalScore,uncertain } from './policy';
import { ctsMenu,view,uncertainRequest } from './menu';
import { buildFeatures,indexCatalog,type Input } from './features';
import { resolveChoice } from './client';
import { contrasts,responses,category } from './proposals';
import { connect,type Ask,type Answer } from './service';
import type { Pair } from './schedule';
import type { Played } from './arena-worker';

export type Trial={pair:Pair;row:Played['games'][number][number];own:string;rivals:string[];
  repeats:number;extra:number;check:number;part:string};
let catalog:ReturnType<typeof indexCatalog>;
const init=(p:SmogonSet[])=>{catalog=indexCatalog(p)};

async function run(task:Trial,ask:Ask){
  const {pair,row}=task;
  const stats={queries:0,hits:0,turns:0,branches:0,retries:0,aborts:{} as Record<string,number>,
    millis:{encode:0,clone:0,showdown:0,wait:0}};
  const base={seed:pair.seed,id:pair.id,stats};
  const rejected=(reason:string)=>({...base,reason});
  const t=row.teacher;
  if(!t||row.score===null)return rejected('source-'+(row.reason??'incomplete'));
  if(Bun.CryptoHasher.hash('sha256',JSON.stringify(t.trace),'hex')!==row.hash)throw Error('Source changed');
  const side=t.side,rival=otherSide(side);
  const desired=['opening','middle','late','replacement'][Math.floor(randomAt(pair.seed,1,913174)*4)];
  const preferred=t.rows.filter(r=>r.phase===desired);
  const eligible=preferred.length?preferred:t.rows;
  if(!eligible.length)return rejected('no-decisions');
  const point=eligible[Math.floor(randomAt(pair.seed,1,913175)*eligible.length)];
  // Replay only the prefix. Neither the teacher's actual draw nor its
  // opponent's contemporaneous response is used to choose an intervention.
  const b=make(pair);
  for(const turn of t.trace.slice(0,point.step))if(advance(b,turn))throw Error('Recorded prefix rejected');
  const actors=seats.filter(s=>b[s].requestState);
  const risk=uncertain(b,actors);
  if(risk)return rejected('initial-'+risk);
  if(!actors.includes(side))throw Error('Missing actor');
  const cache=new Map<string,Promise<Answer>>();
  function observe(battle:Battle,seat:Player,commands:string[]){
    const start=performance.now();
    const input=buildFeatures(view(battle,seat),commands,catalog).input;
    stats.millis.encode+=performance.now()-start;
    return input;
  }
  async function policy(name:string,input:Input,count:number){
    const key=name+'/'+Bun.CryptoHasher.hash('sha256',input.tokens+'|'+input.links,'hex');
    let waiting=cache.get(key);
    stats.queries++;
    if(waiting)stats.hits++;
    else {waiting=ask(name,input);cache.set(key,waiting);}
    const start=performance.now();
    const {logits,value}=await waiting;
    stats.millis.wait+=performance.now()-start;
    if(logits.length!==count||!(value>=0&&value<=1))throw Error('Policy mismatch');
    return {p:probabilities(logits),value};
  }
  const commands=ctsMenu(b,side);
  if(commands.length<2)return rejected('no-alternative');
  const teacher=commands.map(c=>point.policy[c]??0);
  const mass=teacher.reduce((a,x)=>a+x,0);
  if(mass<.99999||mass>1.00001)return rejected('teacher-support');
  const x=observe(b,side,commands);
  const {p,value}=await policy(task.own,x,commands.length);
  const played=sample(p,randomAt(pair.seed,point.step,387611));
  const seed=scramble(pair.seed,point.step,410551);
  const menus=contrasts(commands,played,p,teacher,seed);
  if(menus.control.length<2)return rejected('no-contrast');
  const other=actors.includes(rival)?ctsMenu(b,rival):[];
  if(actors.includes(rival)&&!other.length)return rejected('empty-reply-menu');
  const their=other.length?observe(b,rival,other):undefined;
  const opponents=await Promise.all(task.rivals.map(async name=>({name,
    p:their?(await policy(name,their,other.length)).p:[]})));
  const snap=b.toJSON();
  function invalid(reason:string) {stats.aborts[reason]=(stats.aborts[reason]??0)+1;return null;}
  async function rollout(index:number,answer:number,foe:string,gameSeed:number){
    stats.branches++;
    let start=performance.now();
    const fork=Battle.fromJSON(structuredClone(snap));
    fork.prng=rng(gameSeed);
    stats.millis.clone+=performance.now()-start;
    const play=(moves:[Player,string][])=>{
      const at=performance.now();
      const reason=advance(fork,moves);
      stats.millis.showdown+=performance.now()-at;
      return reason;
    };
    let reason=play(actors.map(s=>[s,s===side?commands[index]:other[answer]]));
    const clocks={p1:0,p2:0};
    for(let i=0;!reason&&!fork.ended&&i<400&&fork.turn<=100;i++){
      stats.turns++;
      const turns=seats.filter(s=>fork[s].requestState);
      if(!turns.length)return invalid('no-request');
      const decisions=await Promise.all(turns.map(async s=>{
        const cmds=ctsMenu(fork,s,uncertainRequest(fork[s].activeRequest));
        if(!cmds.length)return {cmd:'',error:'empty-menu'};
        const k=clocks[s]++;
        const choice=await resolveChoice(fork,s,cmds,async(menu,attempt)=>{
          const dist=menu.length===1?[1]:(await policy(s===side?task.own:foe,observe(fork,s,menu),menu.length)).p;
          const draw=randomAt(gameSeed,k,(s==='p1'?53014:77181)+attempt);
          return {mode:'policy',command:menu[sample(dist,draw)]};
        },true);
        stats.retries+=choice.refusals.length;
        return {cmd:choice.result.command,error:choice.error};
      }));
      for(const d of decisions)if(d.error)return invalid(d.error);
      reason=play(turns.map((s,k)=>[s,decisions[k].cmd]));
    }
    if(reason||!fork.ended)return invalid(reason??'battle-cap');
    return terminalScore(fork,side);
  }
  async function trials(stream:number,n:number){
    const runs=[];
    for(let k=0;k<n;k++){
      const gameSeed=scramble(seed,k,stream);
      const weights=opponents.map((o,i)=>responses(o.p,randomAt(gameSeed,i,881714)));
      const cells=await Promise.all(menus.indices.map(index=>Promise.all(opponents.map((o,j)=>
        Promise.all(weights[j].map(r=>rollout(index,r.index,o.name,gameSeed)))))));
      const scores=cells.map(row=>{
        if(row.flat().includes(null))return null;
        return row.reduce((sum,col,j)=>sum+col.reduce<number>((s,v,i)=>s+v!*weights[j][i].weight,0),0)/opponents.length;
      });
      runs.push({seed:gameSeed,weights,cells,scores});
    }
    return runs;
  }
  const fit=await trials(71640,task.repeats);
  if(fit.some(r=>r.scores.includes(null)))return rejected('incomplete-fit');
  const means=menus.indices.map((_,j)=>fit.reduce((s,r)=>s+r.scores[j]!,0)/fit.length);
  const spread=Math.max(...means)-Math.min(...means);
  if(task.extra>0&&spread>0&&spread<=.5)fit.push(...await trials(71641,task.extra));
  if(fit.some(r=>r.scores.includes(null)))return rejected('incomplete-refinement');
  const audit=await trials(71642,task.check);
  return {...base,decision:{x,side,step:point.step,stage:point.phase,desired,turn:b.turn,commands,played,
    playedProbability:p[played],p,value,teacher,menus,categories:menus.indices.map(j=>category(commands[played],commands[j])),
    other,opponents,fit,audit}};
}
export type TrialResult=Awaited<ReturnType<typeof run>>;
connect(init,run);
