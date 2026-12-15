/** Offline CTS advisory API. Its only sources of battle state are a player's
 * request, public protocol and an optionally confirmed previous own preview.
 * Never writes a command to a battle server. */
import { otsInput } from '../ots_input';
import type { Player } from '../../src/choices';
import { type View, type OwnRequest, uncertainRequest } from './menu';
import { clientView, requestMenu } from './requests';
import { buildFeatures, indexCatalog } from './features';
import { previewPosition } from './preview_features';
import { withRanges } from './physics';
import { probabilities, randomAt, sample, sensitiveDecision } from './policy';
import { acceptRefinement, binding, search, type Search,type Memory } from './search';
import type { Ask } from './service';

export type Profile={name:string;preview:string;history:number;temperature:number;previewTemp:number;
  damage?:boolean;search?:Search;guard?:boolean;champions?:boolean;benchUpdates?:boolean};
export type Decision=View&{sheet?:string;room:string;turn:number;requestId:number;team?:string};
type Key=Pick<Decision,'room'|'side'|'requestId'|'turn'>;
export type Answer=Key&{token:string;command:string;first:string;count:number;ms:number;positionValue?:number;
  uncertain:boolean;stage:'quick'|'final';mode:string;reason?:string};
type Room={requestId:number;turn:number;token:string;log:string[];old:Set<string>;
  preview?:OwnRequest;memory?:Memory;menu:string[];deadline:number};
const allowed=['room','turn','side','requestId','request','log','team','sheet'];
function validate(input:Decision){
  if(Object.keys(input).some(n=>!allowed.includes(n))||!input.room||typeof input.room!=='string'||input.room.length>256||
     !Number.isSafeInteger(input.turn)||input.turn<0||!Number.isSafeInteger(input.requestId)||input.requestId<0||
     !Array.isArray(input.log)||input.log.some(l=>/^\|(?:win|tie|expire|deinit)(?:\||$)/.test(l)))throw Error('Closed or invalid observation');
  const menu=clientView(input);
  const turns=input.log.filter(s=>s.startsWith('|turn|')).map(x=>Number(x.split('|')[2]));
  if(turns.length!==input.turn||turns.some((n,i)=>n!==i+1)||
    !!input.request.teamPreview!==(input.turn===0)||input.team&&input.request.teamPreview)
    throw Error('Log and request are not for the same turn');
  return menu;
}
const key=(room:string,side:Player)=>JSON.stringify([room,side]);
export class AdviceSession {
  private rooms=new Map<string,Room>();
  constructor(readonly profile:Profile,readonly ask:Ask,readonly catalog:ReturnType<typeof indexCatalog>,
              readonly now=()=>performance.now()){}
  cancel(room:string,side:Player,requestId:number){
    const current=this.rooms.get(key(room,side));
    if(current&&current.requestId<=requestId){
      current.old.add(current.token);
      current.token='';
      current.menu=[];
      current.requestId=requestId;
    }
  }
  close(room:string,side:Player){this.rooms.delete(key(room,side))}
  valid(answer:Answer){
    const s=this.rooms.get(key(answer.room,answer.side));
    return !!s&&s.requestId===answer.requestId&&s.turn===answer.turn&&s.deadline>this.now()&&
      !!acceptRefinement(answer.token,s.token,s.menu,answer.command);
  }
  private receive(q:Decision,start:number) {
    const k=key(q.room,q.side);
    const current=this.rooms.get(k);
    if(current&&(q.requestId<current.requestId||q.turn<current.turn))throw Error('Stale request');
    const token=binding(q.room,q.side,q.requestId,q);
    if(current?.old.has(token))throw Error('Superseded request');
    if(current?.token===token)throw Error('Duplicate request');
    // Invalidate any outstanding work even if a newer request closes the turn.
    const retry=current&&current.turn===q.turn&&current.requestId===q.requestId;
    if(current)this.cancel(q.room,q.side,q.requestId);
    const menu=validate(q);
    if(current&&!current.log.every((l,i)=>q.log[i]===l))throw Error('History changed');
    const entry:Room={requestId:q.requestId,turn:q.turn,token,log:q.log,old:current?.old??new Set(),
      preview:q.request.teamPreview?q.request:current?.preview,memory:current?.memory,menu,
      deadline:retry?current.deadline:start+3000};
    if(q.team){
      if(!entry.preview||!requestMenu(entry.preview).includes(q.team)||
        (entry.memory&&entry.memory.command!==q.team))throw Error('Unconfirmed or changed own preview');
      entry.memory??={initial:entry.preview,command:q.team};
    }
    this.rooms.set(k,entry);
    return entry;
  }
  async decide(message:Decision,decisionSeed:number,emit:(answer:Answer)=>void){
    const start=this.now();
    const q=structuredClone(message);
    const state=this.receive(q,start);
    const current=()=>this.rooms.get(key(q.room,q.side))===state&&!!state.token&&this.now()<state.deadline;
    const commands=state.menu, preview=!!q.request.teamPreview;
    const {name,history,temperature,previewTemp,damage}=this.profile;
    let first='',positionValue:number|undefined,done=false;
    const output=(command:string,stage:Answer['stage'],mode:string,reason?:string)=>{
      if(!current()||done)return;
      first||=command;
      const answer:Answer={room:q.room,side:q.side,requestId:q.requestId,turn:q.turn,stage,mode,reason,
        token:state.token,command,first,count:commands.length,ms:this.now()-start,positionValue,
        uncertain:uncertainRequest(q.request)};
      if(!this.valid(answer))throw Error('Stale or unknown advice');
      if(stage==='final')done=true;
      emit(answer);
    };
    if(q.sheet!==undefined&&(typeof q.sheet!=='string'||!q.sheet||this.profile.search))throw Error('Unsupported OTS request');
    let observed=false;
    const ask:Ask=async (model,input)=>{
      if(!current())throw Error('Expired request');
      const answer=await this.ask(model,damage&&model===name?withRanges(input as Parameters<typeof withRanges>[0]):input);
      if(!observed&&!preview){positionValue=answer.value;observed=true}
      return answer;
    };
    const plan=this.profile.search;
    if(!preview&&plan&&state.memory&&commands.length>1){
      let timer:ReturnType<typeof setTimeout>|undefined;
      try{
        const result=await search(q,state.memory,commands,this.catalog,ask,name,history,plan,
          start,state.deadline-start,decisionSeed,temperature,c=>{
            output(c,'quick','policy');
            timer=setTimeout(()=>output(c,'final','policy-reserve','time'),Math.max(0,state.deadline-this.now()-80));
          },this.profile.champions,this.profile.guard,this.profile.benchUpdates);
        output(result.command,'final',result.meta.mode,result.meta.fallback);
      }catch(error){
        if(!current())return false;
        if(!first)throw error;
        output(first,'final','policy-reserve','search-error');
      }finally{if(timer!==undefined)clearTimeout(timer)}
    }else{
      const input=commands.length===1?null:q.sheet?otsInput(q,commands,q.sheet,this.profile):preview?previewPosition(q):buildFeatures(q,commands,this.catalog,history,this.profile.champions,this.profile.benchUpdates).input;
      const key=preview?this.profile.preview:name, temp=preview?previewTemp:temperature;
      const draw=randomAt(decisionSeed,0,410139);
      let answer=input?await ask(key,input):{logits:[0]};
      if(!current())return false;
      if(this.profile.guard&&input&&sensitiveDecision(answer.logits,temp,draw,preview?4:1)){
        answer=await ask(key,{...input,singleton:true});
        if(!preview&&'value' in answer)positionValue=answer.value;
      }
      if(answer.logits.length!==commands.length)throw Error('Menu mismatch');
      const i=sample(probabilities(answer.logits,temp),draw);
      const reserve=plan&&!preview;
      output(commands[i],'final',preview?'preview':reserve?'policy-reserve':'policy',
        reserve?(commands.length===1?'only-choice':'unknown-own-preview'):undefined);
    }
    return done;
  }
}
