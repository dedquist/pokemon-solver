import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { type Player, otherSide } from '../../src/choices';
import { eliteEncoder,externalBcInput } from '../../src/elite-observation';
import type { SmogonSet } from '../../src/smogon-priors';
import { scramble } from '../paired-match';
import { connect, pack, type Ask, type Answer } from './service';
import { make, advance, menu, isSwitch, probabilities, randomAt, sample, seats, stageOf, terminalScore, uncertain, sensitiveDecision,decisionStream } from './policy';
import type { Pair } from './schedule';
import { ctsMenu, view, reviving, uncertainRequest } from './menu';
import { buildFeatures,indexCatalog } from './features';
import { acceptRefinement,binding,search,type Advice,type Memory,type Search } from './search';

import { previewPosition } from './preview_features';
import { resolveChoice } from './client';
import { clientView } from './requests';
import { withRanges } from './physics';
import { LegacyClient } from './legacy-client';

export type Policy={name:string; kind:'legacy'|'open'|'context'|'residual'; temp:number; preview:'B'|'Open'|'P2'|'G37';previewTemp?:number;history?:number;
  bring?:{name:string;file:string;hash:string};
  joint?:boolean;display?:string;search?:Search;damage?:boolean;champions?:boolean;legacyClient?:boolean;benchUpdates?:boolean};
export type Task={pair:Pair;arms:Policy[];opponent:Policy;limit:number;teach?:boolean;both?:boolean;actorOnly?:boolean;single?:boolean;warm?:boolean;debug?:boolean;client?:boolean;retry?:boolean;parallelLegs?:boolean;projection?:boolean;guard?:boolean;legDraws?:boolean};
type Teaching={ step:number; value:number; command:string; policy:Record<string,number>; legal:number; mapped:boolean; mass:number; phase:string;
  actor?:{name:string;probability:number;value:number} };
type Move=[Player,string];
type Measure={mode:string; ms:number; phase:string; options:number; swap:boolean; available:boolean;uncertain?:boolean;guard?:boolean;
  refused?:string[];recovered?:boolean;audit?:{index:number;input:string;gap?:number;stream:number}};
type Result={ score:number|null;reason?:string;turn:number;hash:string; measures:[Measure[],Measure[]]; detail?:unknown;
   teacher?:{trace:Move[][];rows:Teaching[];side:Player;other?:{rows:Teaching[];side:Player}} };
let encode: ReturnType<typeof eliteEncoder>;
let catalog: ReturnType<typeof indexCatalog>;
const init=(priors:SmogonSet[])=>{encode=eliteEncoder(priors);catalog=indexCatalog(priors)};

async function game(task:Task,arm:Policy,side:Player,ask:Ask):Promise<Result>{
  const {pair,opponent,limit}=task;
  const b=make(pair);
  const trace:Move[][]=[];
  const samples:Teaching[]=[];
  const second:Teaching[]=[];
  const measures:[Measure[],Measure[]]=[[],[]];
  const starts={p1:0,p2:0}, clocks=[0,0];
  const previous:Partial<Record<Player,string>>={};
  const memories:Partial<Record<Player,Memory>>={};
  const summary=()=>({turn:b.turn,measures,hash:Bun.CryptoHasher.hash('sha256',JSON.stringify(trace),'hex')});
  let detail:unknown;
  const abort=(reason:string):Result=>({score:null,reason,...summary(),detail});
  const specs=[arm,opponent];
  const legacy=specs.map(s=>s.legacyClient?new LegacyClient():null);
  for(let step=0;!b.ended&&b.turn<=100&&step<400;step++){
    const actors=seats.filter(s=>b[s].requestState);
    const reason=uncertain(b,actors);
    if(reason&&!(reason==='uncertain-private-legality'&&task.client)) {
      detail={roles:actors.filter(seat=>b[seat].activeRequest.active?.some((x:any)=>x?.maybeTrapped||x?.maybeDisabled||x?.maybeLocked))
        .map(seat=>seat===side?0:1),phase:'move'};
      return abort(reason);
    }
    const moves:Move[]=[];
    for(const seat of actors) {
      const began=performance.now();
      const phase=b[seat].requestState;
      const preview=phase==='teampreview';
      const role=seat===side?0:1,policy=specs[role];
      const assess:Ask=policy.damage?((name,raw)=>ask(name,name===policy.name?
        withRanges(raw as Parameters<typeof withRanges>[0]):raw)):ask;
      const stream=decisionStream(pair.seed,clocks[role]++,role,task.legDraws?side:undefined);
      detail={role,phase};
      const blind=!!task.client&&uncertainRequest(b[seat].activeRequest);
      let cmds=task.projection?clientView(view(b,seat)):
        blind||policy.kind!=='legacy'||reviving(b[seat].activeRequest)?ctsMenu(b,seat,blind):menu(b,seat);
      if(!cmds.length&&policy.kind==='legacy'&&!blind)cmds=ctsMenu(b,seat);
      if(task.debug)detail={role,phase,cmds,request:b[seat].activeRequest,trace};
      if(!cmds.length)return abort('unsupported-empty-menu');
      const open=policy.kind==='open';
      const joint=!preview&&(policy.kind==='residual'||policy.joint);
      const teacher=!!task.teach&&(role===0||!!task.both)&&!preview;
      // On-policy for the student. The frozen teacher observes the same
      // player view, labels the state and never chooses for the student.
      const shadow=!task.actorOnly&&!!task.teach&&(role===0||!!task.both)&&policy.kind==='context';
      const defer=joint||(shadow&&!preview)||(!preview&&!!task.retry&&blind);
      let gap:number|undefined;
      let guarded=false;
      const choose=async (cmds:string[],attempt:number)=>{
        const drawSeed=attempt?scramble(stream,attempt,191201):stream;
        let command:string|undefined;
        let actor:Teaching['actor'];
        let diagnostics:Advice['meta']|undefined;
        const mode=preview?'preview':'policy';
        if(!preview&&policy.search&&!attempt){
          const publicView=view(b,seat);
          const token=binding(String(pair.id),seat,step,publicView);
          const result=await search(publicView,memories[seat]!,cmds,catalog,assess,policy.name,policy.history??24,
            policy.search,began,limit,drawSeed,policy.temp,undefined,policy.champions,!!task.guard,policy.benchUpdates);
          diagnostics=result.meta;
          if(diagnostics.target)diagnostics.target.input=withRanges(diagnostics.target.input as Parameters<typeof withRanges>[0]);
          const active=binding(String(pair.id),seat,step,view(b,seat));
          command=acceptRefinement(token,active,cmds,result.command)??undefined;
          if(!command)return {mode,command:'',error:'stale-or-illegal-refinement'};
        }else if(!preview&&policy.name==='Nolelle4'){
          const record=legacy[role]!.encode(view(b,seat),cmds,externalBcInput as unknown as typeof encode);
          const scores=await ask(policy.name,{bc:record});
          if(scores.logits.length!==cmds.length)throw Error('BC menu mismatch');
          command=cmds[scores.logits.indexOf(Math.max(...scores.logits))];
        }else if(preview?policy.preview!=='Open':!open&&!joint) {
          const name=preview?policy.bring?.name??policy.preview:policy.name;
          const input=cmds.length===1?null:preview&&policy.preview==='P2'?
            previewPosition(view(b,seat)):!preview&&policy.kind==='context'?
            buildFeatures(view(b,seat),cmds,catalog,policy.history??24,policy.champions,policy.benchUpdates).input:
            pack(legacy[role]?legacy[role].encode(view(b,seat),cmds,encode):encode(b,seat,cmds));
          let result=input?await assess(name,input):{logits:[0],value:.5};
          const temp=preview?policy.previewTemp??1:policy.temp;
          if(task.guard&&input&&sensitiveDecision(result.logits,temp,randomAt(drawSeed,0,410139),preview&&policy.preview==='P2'?4:1)){
            result=await assess(name,{...input,singleton:true});
            guarded=true;
          }
          if(result.logits.length!==cmds.length)throw Error('Menu size mismatch');
          const dist=probabilities(result.logits,temp);
          const selected=sample(dist,randomAt(drawSeed,0,410139));
          command=cmds[selected];
          if(task.debug){
            const u=randomAt(drawSeed,0,410139);
            let p=0;gap=Infinity;
            for(const x of dist){p+=x;gap=Math.min(gap,Math.abs(p-u))}
          }
          if(shadow&&!preview)actor={name:policy.name,probability:dist[selected],value:result.value};
          if(task.actorOnly&&teacher&&cmds.length>1){
            // This branch has no external scorer. Record only the player's
            // own pre-action distribution, prior to either move executing.
            if(attempt||policy.kind!=='context'||policy.temp!==1||role!==0)throw Error('Unexpected response policy');
            actor={name:policy.name,probability:dist[selected],value:result.value};
            const probabilities=Object.fromEntries(cmds.map((c,i)=>[c,dist[i]]));
            samples.push({step,value:result.value,command,policy:probabilities,legal:cmds.length,actor,
              mapped:true,mass:dist.reduce((a,b)=>a+b,0),phase:stageOf(b.turn,phase)});
          }
        }
        if(open||shadow||policy.kind==='residual'||preview&&policy.preview==='Open'){
          const log=extractChannelMessages(b.log.slice(starts[seat]).join('\n'),[0])[0];
          starts[seat]=b.log.length;
          const uid=pair.seed+':'+side+':'+role;
          const response=await ask(open?policy.name:'Open',{uid,side:seat,log,seed:drawSeed,
            temperature:joint||shadow?1:policy.temp,request:b[seat].activeRequest,forced:preview?command:undefined,teach:teacher||joint,
            previewTemperature:preview?policy.previewTemp:undefined,cacheJoint:!!joint&&task.guard,
            deferred:defer,previous:previous[seat],guard:task.guard}) as Answer&{error?:string;policy?:Record<string,number>;guarded?:boolean};
          guarded||=!!response.guarded;
          delete previous[seat];
          if(response.error)return {mode,command:'',error:response.error};
          const external=String.fromCharCode(...response.logits);
          if(preview&&command&&external!==command)throw Error('Forced bring mismatch');
          if(!/^(?:team [1-6]{4}|(?:move |switch |pass).*)$/.test(external))return {mode,command:'',error:'external-protocol'};
          if(!shadow||preview)command=external;
          if(!command||shadow&&!preview&&!actor)throw Error('Missing student decision');
          if(joint){
            const input=policy.kind==='residual'&&cmds.length>1?
              buildFeatures(view(b,seat),cmds,catalog,policy.history??24,policy.champions).input:null;
            const distribution=async (prob?:Record<string,number>,singleton=false)=>{
              const prior=cmds.map(c=>prob?.[c]??0);
              const mass=prior.reduce((a,b)=>a+b,0);
              if(!(mass>=.999&&mass<=1.0001))return null;
              const residual=input?await assess(policy.name,{...input,singleton}):null;
              if(residual&&residual.logits.length!==cmds.length)throw Error('Residual input mismatch');
              return prior.map((p,i)=>p?Math.log(p)+2*Math.tanh((residual?.logits[i]??0)/2):-1.e20);
            };
            const draw=randomAt(drawSeed,0,410139);
            let logits=await distribution(response.policy);
            if(task.guard&&logits&&sensitiveDecision(logits,policy.temp,draw)){
              const fixed=await ask(open?policy.name:'Open',{uid,side:seat,seed:drawSeed,recheck:true,
                teach:true,deferred:true}) as Answer&{policy?:Record<string,number>};
              logits=await distribution(fixed.policy,true);
              guarded=true;
            }
            if(!logits)return {mode,command:'',error:'joint-support-mismatch'};
            command=cmds[sample(probabilities(logits,policy.temp),draw)];
          }
          if(teacher&&cmds.length>1) {
            const dist=response.policy!;
            const mass=cmds.reduce((sum,c)=>sum+(dist[c]??0),0);
            if(task.both&&!shadow){
              if(![0,1].includes(policy.temp))throw Error('Unknown behavior probability');
              // Keep the actor probability on the very same normalized
              // menu as the stored target. FP32 softmax may sum above 1.
              const p=policy.temp===0?1:dist[command]/mass;
              if(!(p>0&&p<=1))throw Error('Undefined behavior probability');
              actor={name:policy.name,probability:p,value:response.value};
            }
            (role===0?samples:second).push({step,value:response.value,command,policy:dist,legal:cmds.length,actor,
              mapped:cmds.includes(command),mass,phase:stageOf(b.turn,phase)});
          }
        }
        if(!command)throw Error('No action');
        return {mode,command,diagnostics};
      };
      // Only a new request from Showdown permits a retry. Preserve time,
      // history and seat. Never feed an unaccepted action into the tracker.
      const {result,refusals,error:invalid}=await resolveChoice(b,seat,cmds,choose,!!task.retry,began+limit);
      const {command,mode,diagnostics}=result;
      if(preview&&policy.search)memories[seat]={initial:structuredClone(b[seat].activeRequest),command};
      if(defer&&(open||shadow||policy.kind==='residual'))previous[seat]=command;
      const ms=performance.now()-began;
      const normal=phase==='move';
      const audit=task.debug?{index:cmds.indexOf(command),stream,gap,input:Bun.CryptoHasher.hash('sha256',
        JSON.stringify([b[seat].activeRequest,view(b,seat).log.filter(l=>!l.startsWith('|t:|')),cmds]),'hex')}:undefined;
      measures[role].push({mode,ms,phase:preview?'preview':stageOf(b.turn,phase),options:cmds.length,
        swap:normal&&isSwitch(command),available:normal&&cmds.some(isSwitch),uncertain:blind||undefined,audit,guard:guarded||undefined,...diagnostics,
        ...(refusals.length?{refused:refusals.map(r=>r.reason),recovered:!invalid&&ms<limit}:{}),
        ...(policy.search&&refusals.length?{mode:'policy-reserve',fallback:'updated-request'}:{})});
      if(ms>=limit&&!task.warm)return abort(role===0?'candidate-timeout':'opponent-timeout');
      if(result.error)return abort(result.error);
      if(invalid){
        if(task.debug)detail={role,phase,cmds,command,request:b[seat].activeRequest,trace};
        return abort('simulator-rejected:'+invalid);
      }
      moves.push([seat,command]);
    }
    const error=advance(b,moves);
    if(error){detail={phase:'apply'};return abort(error)}
    trace.push(moves);
  }
  if(!b.ended)return abort('battle-cap');
  return {score:terminalScore(b,side),...summary(),...(task.teach?{teacher:{trace,rows:samples,side,
    ...(task.both?{other:{rows:second,side:otherSide(side)}}:{})}}:{})};
}
async function arena(task:Task & {cycle?:number},ask:Ask) {
  const games:Result[][]=[];
  const first:Player=task.pair.id%2?'p2':'p1';
  const fixtures:number[][]=[];
  const count=task.arms.length;
  const round=task.cycle;
  for(let i=0;i<(round===undefined?count:count/2);i++){
    const a=round===undefined?i:i===0?count-1:(round+i)%(count-1);
    const b=round===undefined?-1:(round-i+count-1)%(count-1);
    const policy=task.arms[a];
    if(b>=0){
      task={...task,opponent:task.arms[b]};
      fixtures.push([a,b]);
    }
    const legs=task.parallelLegs&&!task.single?
      await Promise.all([game(task,policy,first,ask),game(task,policy,otherSide(first),ask)]):
      [await game(task,policy,first,ask)];
    if(!task.single&&!task.parallelLegs)legs.push(await game(task,policy,otherSide(first),ask));
    games.push(legs);
  }
  return {seed:task.pair.seed,id:task.pair.id,games,...(fixtures.length?{fixtures}:{})};
}
export type Played=Awaited<ReturnType<typeof arena>>;
// Independent matches can share one inference batch. Arms for the same
// match stay sequential so the external policy's tracker is never shared.
connect(init,async(batch:Task[]|Task,ask:Ask)=>Array.isArray(batch)?Promise.all(batch.map(task=>arena(task,ask))):arena(batch,ask));
