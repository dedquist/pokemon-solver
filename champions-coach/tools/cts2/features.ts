import type { SmogonSet } from '../../src/smogon-priors';
import { otherSide } from '../../src/choices';
import { dex,id,keys,observe,observedReplies,stats,visibleEvents,type Seen,type PublicState } from './public';
import type { View } from './menu';

export const version='regmd-cts-context/2';
const moves=Array.from(new Set<string>(dex.moves.all().map((m:any)=>m.id))).sort();
const replyIds=new Map(['switch',...moves].map((s,i)=>[s,i+1]));
export const replyId=(name:string|null)=>name?replyIds.get(id(name))??0:0;
const names=['root','own','foe','move','set','unknown','field','effect','history','request','call','reserve','active',
  'physical','special','status','brn','frz','slp','par','tox','psn','fnt','ally','enemy','a','b','weather','terrain','normal',
  'side','switch','forced','mega','missing','used','p1','p2','fieldstart','fieldend','spread','none','user','reviving',
  'trickroom','tailwind','reflect','lightscreen','auroraveil','safeguard','substitute','confusion','taunt','encore','disable',
  'leechseed','followme','ragepowder','perish0','perish1','perish2','perish3','yawn','protect','raindance','sunnyday',
  'sandstorm','snow','snowscape','electricterrain','grassyterrain','mistyterrain','psychicterrain','intimidate',...stats];
const dictionary=new Map<string,number>();
function register(key:string){
  if(key&&!dictionary.has(key))dictionary.set(key,1+dictionary.size);
}
names.forEach(register);
for(let i=0;i<18;i++)register('slot/'+i);
for(const event of visibleEvents)register('event/'+event);
for(const group of ['moves','species','abilities','items','types','natures']) {
  for(const name of (dex[group].all() as any[]).map(x=>id(x.name)).sort())register(group+'/'+name);
}
for(const m of moves)register('moves/'+m);
for(const name of [...new Set<string>(dex.moves.all().map((m:any)=>m.target))].sort())register('target/'+name);
if(dictionary.size>=8192||replyIds.size>=1024)throw Error('Increase model table size and bump schema');
export function vocab(){
  return {version,cat:12,num:28,link:16,dictionary:Object.fromEntries(dictionary),replies:Object.fromEntries(replyIds)};
}
export const vocabHash=Bun.CryptoHasher.hash('sha256',JSON.stringify(vocab()),'hex');
export const healthVersion='champions-public-bars/1';
export const healthHash=Bun.CryptoHasher.hash('sha256',vocabHash+'|'+healthVersion,'hex');
const cat=(key?:string)=>key?dictionary.get(key)??0:0;
export const tag=(kind:string,value?:string)=>value?cat(kind+'/'+id(value)):0;
const slot=(i:number)=>cat('slot/'+i);
const baseStats=(s:Record<string,number>|undefined,scale:number)=>['hp',...stats.slice(0,5)].map(k=>(s?.[k]??0)/scale);

export function indexCatalog(catalog:readonly SmogonSet[]){
  const map=new Map<string,SmogonSet[]>();
  for(const set of catalog) {
    const key=id(set.species);
    const group=map.get(key)??[];
    group.push(set);map.set(key,group);
  }
  for(const group of map.values())group.sort((a,b)=>b.weight-a.weight);
  return map;
}
export function fits(set:SmogonSet,m?:Seen) {
  return !m||((!m.item||id(set.item)===id(m.item))&&
    (!m.ability||id(m.base)!==id(m.species)||id(set.ability)===id(m.ability))&&
    [...m.moves].every(move=>set.moves.some(v=>id(v)===move)));
}
export function knownSets(catalog:ReturnType<typeof indexCatalog>,species:string,m?:Seen) {
  return (catalog.get(id(m?.base??species))??catalog.get(id(species))??[]).filter(s=>fits(s,m));
}
export type Hypothesis={name:string;token:number;set?:SmogonSet;weight:number;member:number;seen?:Seen};
export type Input={version:string;vocabHash:string;tokens:string;links:string;foe:number[];sets:number[][]};
type Meta={name:string;token:number;types:string[];moves:Map<string,number>;active:number};
const WIDTH=40;
class Tokens {
  rows:number[]=[];
  add(kind:string,c:number[]=[],x:number[]=[]) {
    if(c.length>11||x.length>28)throw Error('Oversized token '+kind);
    const at=this.rows.length/WIDTH;
    this.rows.push(cat(kind));
    for(let i=0;i<11;i++)this.rows.push(c[i]??0);
    for(let i=0;i<28;i++){
      const n=x[i]??0;
      if(!Number.isFinite(n))throw Error('Invalid public scalar');
      this.rows.push(Math.max(-32767,Math.min(32767,Math.round(n*4096))));
    }
    return at;
  }
}
function bytes(values:number[]){
  const v=Int16Array.from(values);
  return Buffer.from(v.buffer).toString('base64');
}
export function buildFeatures(v:View,commands:string[],catalog:ReturnType<typeof indexCatalog>,history=24,champions=false,benchUpdates=false){
  if(!commands.length||v.side!==v.request.side.id)throw Error('Missing own menu');
  const t=new Tokens();
  const foe=otherSide(v.side);
  const state=observe(v.log,champions,benchUpdates);
  const {request:req}=v;
  const own:Meta[]=[],rival:Meta[]=[];
  const hypotheses:Hypothesis[][]=[];
  const eventSlot=(s:string)=>s?slot((s.startsWith(v.side)?12:14)+(s[2]==='b'?1:0)):0;
  t.add('root',[cat(req.forceSwitch?'forced':req.teamPreview?'request':'move')],[state.turn/20,
    Number(!!req.forceSwitch?.[0]),Number(!!req.forceSwitch?.[1]),Number(!!req.active?.[0]?.canMegaEvo),Number(!!req.active?.[1]?.canMegaEvo)]);
  function member(name:string,species:string,idx:number,mon?:Seen,owner?:View['request']['side']['pokemon'][number]){
    const data=dex.species.get(species);
    const types:string[]=mon?.types??data.types??[];
    const active=owner?(owner.active&&!req.teamPreview?idx:-1):mon?.slot??-1;
    const match=owner?.condition.match(/^(\d+)\/(\d+)(?: (\w+))?/);
    const maxhp=match?Number(match[2]):0;
    const hp=match?Number(match[1])/maxhp:0;
    const hpLow=owner?hp:mon?.lo??-1, hpHigh=owner?hp:mon?.hi??-1;
    const fainted=owner?owner.condition.startsWith('0'):!!mon?.fainted;
    const currentItem=owner?owner.item:mon?.consumed?undefined:mon?.item;
    const token=t.add(owner?'own':'foe',[slot(idx),tag('species',species),tag('types',types[0]),tag('types',types[1]),
      tag('abilities',owner?owner.ability:mon?.ability),tag('items',currentItem),cat(owner?match?.[3]:mon?.status),
      tag('moves',mon?.lastMove),active>=0?slot((owner?12:14)+active):0,tag('abilities',owner?.baseAbility),cat(owner?.reviving?'reviving':'')],
      [hpLow,hpHigh,Number(fainted),Number(!!mon),Number(active===0),Number(active===1),Number(!!mon?.consumed),
       mon?(state.turn-mon.entered)/10:-1,mon?.lastTurn!==undefined?(state.turn-mon.lastTurn)/10:-1,
       ...baseStats(data.baseStats,200),...baseStats(owner?{hp:maxhp,...owner.stats}:undefined,250),
       ...stats.map(k=>(mon?.boosts[k]??0)/6)]);
    const meta={name,token,types,moves:new Map<string,number>(),active};
    for(const [eff,start] of mon?.effects??[]){
      t.add('effect',[slot(idx),cat(eff)||tag('moves',eff)||tag('abilities',eff)],[(state.turn-start)/8]);
    }
    const ids=new Set((owner?.moves??[...mon?.moves??[]]).map(id));
    const activeMoves=owner&&active>=0?req.active?.[active]?.moves??[]:[];
    for(const m of activeMoves)ids.add(id(m.id));
    for(const move of ids){
      const m=dex.moves.get(move),asked=activeMoves.find(q=>id(q.id)===move);
      const power=Number(m.basePower)||0;
      const ref=t.add('move',[slot(idx),tag('moves',move),tag('types',m.type),cat(id(m.category)),tag('target',asked?.target??m.target),
        cat(m.status),cat(m.volatileStatus),cat(id(m.weather??'')),cat(id(m.terrain??'')),cat(id(m.sideCondition??''))],
        [power/200,m.accuracy===true?1:(Number(m.accuracy)||0)/100,(m.priority||0)/7,
         asked?.pp===undefined?-1:asked.pp/Math.max(1,asked.maxpp??asked.pp),Number(!!asked?.disabled),
         Number(!!m.flags?.contact),Number(!!m.flags?.sound),Number(!!m.flags?.protect),Number(!!m.stallingMove),
         Number(!!m.selfSwitch),Number(!!m.forceSwitch),Number(!!m.heal),Number(!!m.recoil),Number(!!m.drain),
         Number(!!m.multihit),Number(!!m.secondary),Number(!!m.breaksProtect),
         ...stats.map(k=>(Number(m.boosts?.[k])||0)/6)]);
      meta.moves.set(move,ref);
    }
    return meta;
  }
  for(const [idx,p] of req.side.pokemon.entries()){
    const m=state.mons.get(keys(v.side,p.ident));
    own.push(member(p.ident,p.details.split(',')[0],idx,m,p));
  }
  const unseen=[...state.preview[foe]];
  const roster:{species:string;mon?:Seen}[]=[];
  for(const mon of state.mons.values()){
    if(mon.side!==foe)continue;
    const idx=unseen.findIndex(s=>id(dex.species.get(s).baseSpecies)===id(mon.base));
    if(idx>=0)unseen.splice(idx,1);
    roster.push({species:mon.species,mon});
  }
  for(const species of unseen)roster.push({species});
  for(const [i,{species,mon}] of roster.slice(0,6).entries()){
    const idx=i+6;
    const meta=member(mon?.name??species,species,idx,mon);
    rival.push(meta);
    const sets=knownSets(catalog,species,mon);
    const total=sets.reduce((sum,s)=>sum+s.weight,0);
    const group:Hypothesis[]=[];
    let residual=1;
    for(const set of sets.slice(0,6)){
      if(!(total>0&&set.weight>0))continue;
      const weight=.9*set.weight/total;
      residual-=weight;
      const token=t.add('set',[slot(idx),tag('items',set.item),tag('abilities',set.ability),tag('natures',set.nature),
        ...set.moves.map(m=>tag('moves',m))],[weight,...baseStats(set.evs,32)]);
      group.push({name:meta.name,token,weight,set,member:meta.token,seen:mon});
    }
    const token=t.add('unknown',[slot(idx)],[residual]);
    group.push({name:meta.name,token,member:meta.token,weight:residual,seen:mon});
    hypotheses.push(group);
  }
  for(const [key,start] of state.field){
    const [where,effect]=key.split('/');
    const which=where===v.side?'ally':where===foe?'enemy':where;
    t.add('field',[cat(which),cat(effect)||tag('moves',effect)],[(state.turn-start)/8]);
  }
  for(const [i,e] of state.history.slice(-history).reverse().entries()){
    const detail=e.event==='move'?tag('moves',e.detail):cat(e.detail)||tag('species',e.detail)||tag('abilities',e.detail)||tag('items',e.detail)||tag('moves',e.detail);
    t.add('history',[cat('event/'+e.event),eventSlot(e.actor),eventSlot(e.target),detail],[i/Math.max(1,history),(state.turn-e.turn)/8,e.amount]);
  }
  const targets=[0,1].map(i=>rival.find(m=>m.active===i));
  const links:number[]=[];
  for(const cmd of commands){
    if(cmd.startsWith('team ')){
      const members=[...cmd.slice(5)].map(d=>own[Number(d)-1].token);
      links.push(members[0],members[2],0,4,0,0,0,0,members[1],members[3],0,4,0,0,0,0);
      continue;
    }
    const parts=cmd.split(', ');
    if(parts.length!==2)throw Error('Expected doubles action');
    for(const [s,p] of parts.entries()){
      const [kind,which,...flags]=p.split(' ');
      const index=Number(which)-1;
      const actor=own[s];
      const mega=Number(flags.includes('mega'));
      const loc=Number(flags.find(x=>/^-?\d+$/.test(x))??0);
      const dest=loc>0?targets[loc-1]:loc<0?own[-loc-1]:undefined;
      const move=kind==='move'?req.active?.[s]?.moves[index]:undefined;
      const ref=move?actor.moves.get(id(move.id)):kind==='switch'?own[index]?.token:0;
      if(ref===undefined||kind==='move'&&!move)throw Error('Unlinked action');
      // These are Showdown type-chart features, never scores, filters or legality tests.
      const type=move?dex.moves.get(move.id).type:undefined;
      const chart=(m?:Meta)=>!type||!m?.types.length?0:!dex.getImmunity(type,m.types)?-4:dex.getEffectiveness(type,m.types);
      links.push(actor?.token??0,ref,dest?.token??0,kind==='move'?1:kind==='switch'?2:3,loc+2,mega,chart(targets[0]),chart(targets[1]));
    }
  }
  const input:Input={version,vocabHash:champions?healthHash:vocabHash,tokens:bytes(t.rows),links:bytes(links),
    foe:targets.map(r=>r?.token??0),sets:hypotheses.map(g=>g.map(h=>h.token))};
  return {input,state,hypotheses,commands};
}

export function labels(position:ReturnType<typeof buildFeatures>,side:View['side'],delta:string[],end:PublicState,forced=false){
  const next=observedReplies(delta,side,forced).map(replyId);
  const sets=position.hypotheses.map(group=>{
    const old=group[0]?.seen;
    if(!old||old.fainted||group.length<2)return [];
    const later=end.mons.get(old.side+':'+old.name);
    if(!later||later.transformed||(!later.item&&!later.ability&&!later.moves.size))return [];
    const newFact=(!old.item&&later.item)||(!old.ability&&later.ability)||[...later.moves].some(m=>!old.moves.has(m));
    if(!newFact)return [];
    const options=group.slice(0,-1).map(h=>Number(fits(h.set!,later)));
    if(options.every(Boolean))return [];
    // Unknown remains possible. Only eliminate incompatible hypotheses.
    return [...options,1];
  });
  return {next,sets};
}
