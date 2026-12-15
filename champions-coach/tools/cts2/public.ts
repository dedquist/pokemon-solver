import { Dex } from 'pokemon-showdown';
import { otherSide, type Player } from '../../src/choices';
import { formatid } from '../training-pool';

export const dex=Dex.forFormat(formatid);
export const id=(s:string)=>dex.toID(s) as string;
export const stats=['atk','def','spa','spd','spe','accuracy','evasion'];
type Boosts=Record<string,number>;
export type Seen={
  side:Player;name:string;species:string;base:string;details:string;slot:number;entered:number;
  lo?:number;hi?:number;status?:string;fainted?:boolean;item?:string;consumed?:boolean;ability?:string;
  moves:Set<string>;boosts:Boosts;effects:Map<string,number>;types?:string[];
  lastMove?:string;lastTurn?:number;transformed?:boolean;
};
type Event={event:string;actor:string;target:string;detail:string;turn:number;amount:number};
export const keys=(side:string,actor:string)=>side+':'+actor.slice(actor.indexOf(':')+2);
const ref=(s:string)=>/^p[12][ab]: /.test(s)?s.slice(0,3):'';
const strip=(s:string)=>id(s.replace(/^(?:move|ability|item): /,''));
const events=new Set(['switch','drag','replace','detailschange','-formechange','-mega','move','cant','faint','-damage','-heal',
  '-sethp','-status','-curestatus','-boost','-unboost','-setboost','-clearboost','-clearallboost','-swapboost','-copyboost',
  '-clearnegativeboost','-clearpositiveboost','-invertboost','-ability','-endability','-item','-enditem','-weather',
  '-fieldstart','-fieldend','-sidestart','-sideend','-start','-end','-activate','-miss','-fail','-crit','-immune',
  '-singleturn','-singlemove','-supereffective','-resisted','swap','-transform','-swapsideconditions','-cureteam']);
export const visibleEvents=[...events];

/** Champions floors percentages and clamps a nonzero amount to at least 1.
 * The small color suffixes distinguish equality at 20% and 50%. Endpoints
 * bound the true amount. For decisions on integer HP compare Showdown's
 * own shared text as well, since some endpoints are open. */
export function publicHealth(value:string){
  if(/^0(?: |$)/.test(value))return {lo:0,hi:0,status:''};
  const parsed=/^(\d+)\/(100|48)([gyr]?)(?: (\w+))?$/.exec(value);
  if(!parsed)throw Error('Non-public health bar');
  const n=Number(parsed[1]),max=Number(parsed[2]),color=parsed[3];
  if(n<1||n>max)throw Error('Non-public health bar');
  let lo=(n===1?0:n/max),hi=Math.min(1,(n+1)/max);
  if(max===100){
    if(color&&!(n===20&&['r','y'].includes(color)||n===50&&['y','g'].includes(color)))
      throw Error('Invalid Champions bar color');
    if(n===20&&color==='r'||n===50&&color==='y')hi=lo;
  }else if(n===9||n===24){
    const threshold=n===9?.2:.5;
    if(n===9&&color==='r'||n===24&&color==='y')hi=Math.min(hi,threshold);
    if(n===9&&color==='y'||n===24&&color==='g')lo=Math.max(lo,threshold);
  }
  return {lo,hi,status:parsed[4]??''};
}

function bar(mon:Seen, value:string,champions:boolean) {
  if(champions){Object.assign(mon,publicHealth(value));return}
  // Frozen /2 checkpoints must still see exactly their training encoding.
  if(/^0(?: |$)/.test(value)) {mon.lo=0;mon.hi=0;return;}
  const match=/^(\d+)\/(\d+)(?: (\w+))?/.exec(value);
  if(!match)return;
  const max=Number(match[2]),n=Number(match[1]);
  if(![48,100].includes(max)||n>max)throw Error('Non-public health bar');
  mon.lo=Math.max(0,n-1)/max;
  mon.hi=n/max;
  mon.status=match[3]??'';
}
function boosts(m:Seen,event:string,value:string,detail:string,second?:Seen) {
  const x=m.boosts;
  if(['-boost','-unboost','-setboost'].includes(event)&&stats.includes(value)&&Number.isFinite(Number(detail))) {
    const current=event==='-setboost'?0:x[value]??0;
    x[value]=Math.max(-6,Math.min(6,current+(event==='-unboost'?-1:1)*Number(detail)));
  }
  if(event==='-clearboost')m.boosts={};
  if(event==='-clearnegativeboost')for(const s of stats)x[s]=Math.max(x[s]??0,0);
  if(event==='-clearpositiveboost')for(const s of stats)x[s]=Math.min(x[s]??0,0);
  if(event==='-invertboost')for(const s of stats)x[s]=-(x[s]??0);
  if(second&&(event==='-copyboost'||event==='-swapboost')){
    const list=detail&&!detail.startsWith('[')?detail.split(',').map(s=>s.trim()):stats;
    for(const s of list.filter(k=>stats.includes(k))){
      const old=x[s]??0;
      x[s]=second.boosts[s]??0;
      if(event==='-swapboost')second.boosts[s]=old;
    }
  }
}

export function observe(lines:readonly string[],champions=true,benchUpdates=false) {
  const mons=new Map<string,Seen>(),slots=new Map<string,Seen>();
  const previous=new Map<Seen,Seen>();
  const revealed=new Map<Seen,{moves:Set<string>;ability?:boolean;item?:boolean}>();
  const preview:Record<Player,string[]>={p1:[],p2:[]};
  const field=new Map<string,number>();
  const history:Event[]=[];
  let turn=0;
  const find=(text:string)=>ref(text)?mons.get(keys(text.slice(0,2),text)):undefined;
  const enter=(text:string,species:string,detail:string,replace=false)=>{
    const side=text.slice(0,2) as Player, key=keys(side,text),pos=ref(text);
    const old=mons.get(key);
    const outgoing=slots.get(pos);
    if(champions&&replace&&outgoing){
      // Illusion ends in place. The protocol may omit an HP field. Keep
      // the public bar and boosts of the occupant, not the disguised bench
      // member's older moves, item or ability.
      const disguise=keys(side,side+'a: '+outgoing.name);
      const earlier=previous.get(outgoing);
      if(earlier)mons.set(disguise,earlier);else mons.delete(disguise);
      const base=mons.get(key);
      const seen=revealed.get(outgoing);
      const actual:Seen={...outgoing,name:text.slice(5),species,base:dex.species.get(species).baseSpecies,
        details:detail,moves:new Set([...(base?.moves??[]),...(seen?.moves??[])]),
        item:seen?.item?outgoing.item:base?.item,consumed:seen?.item?outgoing.consumed:base?.consumed,
        ability:seen?.ability?outgoing.ability:base?.ability};
      mons.set(key,actual);slots.set(pos,actual);
      if(seen)revealed.set(actual,seen);
      return actual;
    }
    if(outgoing) {
      outgoing.slot=-1;
      outgoing.boosts={};
      outgoing.effects.clear();
      outgoing.types=undefined;
      if(replace)mons.delete(keys(side,side+'a: '+outgoing.name));
    }
    const m:Seen={side,name:text.slice(5),species,base:dex.species.get(species).baseSpecies,details:detail,
      slot:pos[2]==='a'?0:1,entered:turn,boosts:{},effects:new Map(),moves:old?.moves??new Set(),
      ability:old?.ability,item:old?.item,consumed:old?.consumed};
    if(champions){
      if(old){previous.set(m,old);m.moves=new Set(m.moves)}
      revealed.set(m,{moves:new Set()});
    }
    mons.set(key,m);slots.set(pos,m);
    return m;
  };
  for(const line of lines){
    const [,event,who='',value='',detail='',...rest]=line.split('|');
    if(['split','showteam','request'].includes(event))throw Error('Expected only public CTS events');
    if(event==='turn')turn=Number(who);
    if(event==='poke'&&(who==='p1'||who==='p2'))preview[who].push(value.split(',')[0]);
    if(!events.has(event))continue;
    const side=who.slice(0,2) as Player;
    const actor=ref(who);
    const source=[value,detail,...rest].find(s=>s.startsWith('[from]'));
    let data=strip(value.split(',')[0]);
    if(event==='-weather') {
      if(![value,detail,...rest].includes('[upkeep]')){
        field.delete('weather');
        for(const k of field.keys())if(k.startsWith('weather/'))field.delete(k);
        if(id(who)!=='none')field.set('weather/'+id(who),turn);
      }
      data=id(who);
    }
    if(event==='-fieldstart'||event==='-fieldend'){
      data=strip(who);
      if(event==='-fieldstart')field.set('field/'+data,turn);else field.delete('field/'+data);
    }
    if(event==='-sidestart')field.set(side+'/'+data,turn);
    if(event==='-sideend')field.delete(side+'/'+data);
    if(event==='-swapsideconditions'){
      const entries=[...field].filter(([k])=>/^p[12]\//.test(k));
      for(const [k] of entries)field.delete(k);
      for(const [k,t] of entries)field.set(otherSide(k.slice(0,2) as Player)+k.slice(2),t);
    }
    if(event==='-clearallboost')for(const mon of mons.values())mon.boosts={};
    if(event==='-cureteam')for(const mon of mons.values())if(mon.side===side)mon.status='';
    // Revival Blessing can name a non-active Pokémon ("p2: Name",
    // without an a/b slot). Do not assign it to the active partner, or
    // infer a private identity from the team. A later switch owns its slot.
    const bench=benchUpdates&&/^p[12]: /.test(who)&&
      ['-heal','-curestatus','-status'].includes(event);
    let mon=bench?mons.get(keys(side,who)):find(who);
    if(actor&&['switch','drag','replace'].includes(event))mon=enter(who,value.split(',')[0],value,event==='replace');
    const before=mon?.hi;
    if(mon) {
      if(event==='swap') {
        const to=ref(value)||side+(value==='1'?'b':'a');
        const other=slots.get(to);
        if(other){slots.set(actor,other);other.slot=mon.slot;}else slots.delete(actor);
        slots.set(to,mon);mon.slot=to[2]==='a'?0:1;
      }
      if(['switch','drag'].includes(event)||event==='replace'&&detail)bar(mon,detail,champions);
      if(['-damage','-heal','-sethp'].includes(event)){
        bar(mon,value,champions);
        if(bench&&event==='-heal'&&mon.fainted&&(mon.hi??0)>0){
          mon.fainted=false;
          if(mon.slot>=0){
            const key=side+(mon.slot===0?'a':'b');
            if(slots.get(key)===mon)slots.delete(key);
            mon.slot=-1;
          }
          mon.effects.clear();
          mon.boosts={};
        }
        const second=find(detail);
        if(event==='-sethp'&&second&&rest[0])bar(second,rest[0],champions);
        data='';
      }
      if(event==='faint'){mon.fainted=true;mon.lo=mon.hi=0;}
      if(event==='-status')mon.status=value;
      if(event==='-curestatus')mon.status='';
      if(event==='detailschange'||event==='-formechange'){
        mon.species=value.split(',')[0];mon.types=undefined;mon.ability=undefined;
      }
      if(event==='-transform'){mon.transformed=true;mon.effects.set('transform',turn);}
      if(event==='move'&&!source){
        mon.lastMove=id(value);mon.lastTurn=turn;
        if(!mon.transformed){mon.moves.add(id(value));revealed.get(mon)?.moves.add(id(value))}
      }
      if(event==='-ability'||(event==='-activate'&&value.startsWith('ability:')))mon.ability=data;
      if(event==='-endability')mon.ability=undefined;
      if(event==='-item'||event==='-enditem'){mon.item=data;mon.consumed=event==='-enditem';}
      const ownerTag=[value,detail,...rest].find(s=>s.startsWith('[of] '));
      const owner=ownerTag?find(ownerTag.slice(5)):mon;
      const recorded=revealed.get(mon);
      if(recorded&&['-item','-enditem'].includes(event))recorded.item=true;
      if(recorded&&(event==='-ability'||event==='-activate'&&value.startsWith('ability:')))recorded.ability=true;
      const origin=owner&&revealed.get(owner);
      if(origin&&source?.startsWith('[from] ability: '))origin.ability=true;
      if(origin&&source?.startsWith('[from] item: '))origin.item=true;
      if(owner&&source?.startsWith('[from] ability: '))owner.ability??=strip(source.slice(7));
      if(owner&&source?.startsWith('[from] item: '))owner.item??=strip(source.slice(7));
      if(event==='-start')mon.effects.set(data,turn);
      if(event==='-end')mon.effects.delete(data);
      if(data==='typechange'){
        if(event==='-start')mon.types=detail.split('/');
        if(event==='-end')mon.types=undefined;
      }
      boosts(mon,event,value,detail,find(value));
    }
    history.push({event,actor,target:ref(detail)||ref(value),turn,detail:data,
      amount:mon?.hi!==undefined&&before!==undefined&&['-damage','-heal','-sethp'].includes(event)?mon.hi-before:
        /^-(?:un|set)?boost$/.test(event)&&Number.isFinite(+detail)?Number(detail)/6:0});
  }
  return {mons,slots,field,history,preview,turn,find};
}

export type PublicState=ReturnType<typeof observe>;
// Called only after model inputs have been finalized. Omit interrupted,
// copied, triggered and ambiguous actions. Don't reconstruct private targets.
export function observedReplies(delta:string[],side:Player,forced=false) {
  const labels:[string|null,string|null]=[null,null];
  const blocked=[false,false];
  let movesStarted=false;
  for(const line of delta){
    const [,event,who='',move='',...tags]=line.split('|');
    if(event==='turn'||event==='upkeep')break;
    const moved=movesStarted;
    if(event==='move')movesStarted=true;
    if(!ref(who)||!who.startsWith(otherSide(side)))continue;
    const slot=who[2]==='a'?0:1;
    if(event==='cant'||event==='drag'){blocked[slot]=true;continue;}
    if(blocked[slot]||labels[slot]!==null)continue;
    if(event==='switch'&&!moved&&!tags.some(x=>x.startsWith('[from]')))labels[slot]='switch';
    if(event==='move'&&!forced&&move&&!tags.some(x=>x.startsWith('[from]')||x==='[still]'))labels[slot]=id(move);
  }
  return labels;
}
