/** Build possible battles from a client's requests and public observations only.
 * Never accept a simulator battle, opposing roster, RNG, or opposing request as input.
 */
import { Battle, PRNG, TeamValidator } from 'pokemon-showdown';
import { join } from 'node:path';
import type { SmogonSet } from '../../src/smogon-priors';
import { otherSide,type Player } from '../../src/choices';
import { formatid,type Entry } from '../training-pool';
import { scramble } from '../paired-match';
import { buildFeatures,knownSets,type indexCatalog, fits } from './features';
import { dex,id,type Seen } from './public';
import { view, type OwnRequest, type View } from './menu';
import { advance,make,rng,sample } from './policy';
import { guided } from './guided';

type Catalog=ReturnType<typeof indexCatalog>;
type State=ReturnType<typeof buildFeatures>;
type Stat='atk'|'def'|'spa'|'spd'|'spe'|'hp';
type Roster=Entry & SmogonSet & {gender?:string;name?:string;shiny?:boolean};
const statNames:Stat[]=['hp','atk','def','spa','spd','spe'];
const validator=new TeamValidator(formatid);
let sim:Battle|undefined;
const normal=(obj:unknown):string=>JSON.stringify(obj,(_k,x)=>!x||typeof x!=='object'||Array.isArray(x)?x:
  Object.fromEntries(Object.keys(x).sort().map(key=>[key,x[key]])));
function identity(details:string,name?:string){
  const [species,...fields]=details.split(', ');
  return {species:species.replace(/-\*$/,''),level:Number(fields.find(x=>/^L\d+$/.test(x))?.slice(1)??50),
    name:name??species,gender:fields.find(x=>['F','M','N'].includes(x))??'',shiny:fields.includes('shiny')};
}
function neutral(species:string):Roster {
  return {id:'public',species,ability:'',item:'',moves:['','','',''],nature:'Hardy',evs:{},level:50,usage:1,setWeight:1,
    weight:1,completeness:'complete'};
}
export function recoverOwn(req:OwnRequest) {
  if(!req.teamPreview||req.side.pokemon.length!==6)throw Error('Missing own preview');
  const calculator=sim??=new Battle({formatid,seed:[181,419,41,98]});
  const team:Roster[]=[];
  let ambiguity=0;
  for(const mon of req.side.pokemon){
    const who=identity(mon.details,mon.ident.split(': ').slice(1).join(': '));
    if(!mon.moves.length||mon.moves.length>4)throw Error('Expected one to four visible own moves at preview');
    const entry:Roster={...neutral(who.species),...who,ability:mon.baseAbility??mon.ability??'',item:mon.item??'',
      moves:mon.moves as Entry['moves']};
    const values:Record<string,number>={hp:Number(mon.condition.split('/')[1]),...mon.stats};
    const stats=dex.species.get(who.species).baseStats;
    const valid:Roster[]=[];
    for(const n of dex.natures.all()){
      const candidate={...entry,nature:n.name,evs:{} as Record<string,number>};
      let total=0;
      for(const stat of statNames){
        let e=0;
        for(;e<=32;e++){
          candidate.evs[stat]=e;
          if(calculator.statModify(stats,candidate,stat)===values[stat])break;
        }
        if(e>32){total=Infinity;break}
        total+=e;
        if(total>66)break;
      }
      if(total<=66&&Object.values(candidate.evs).length===6&&Object.values(candidate.evs).every(x=>x<=32))
        valid.push(candidate);
    }
    if(!valid.length)throw Error('No matching own stats');
    if(valid.length>1)ambiguity++;
    // Nature and spread are hypotheses when several sets give the visible stats.
    team.push(valid[0]);
  }
  if(validator.validateTeam(structuredClone(team)))throw Error('Illegal own hypothesis');
  return {team,ambiguity};
}

type Options={seed:number;requested:number;attempts:number;deadline:number;posterior?:number[][];later?:boolean;guided?:boolean;
  diagnostic?:Record<string,number>;spread?:boolean;uniqueItems?:boolean;retryEvents?:boolean;retrySpread?:boolean};
type History={publicProtocol:(events:string[])=>string[];
  continueFromObservation:(battle:Battle,events:string[],deadline:number,diagnostics:object,keep:boolean)=>Battle[]};
let api:History|undefined;
export async function historyAPI(){
  if(!api){
    const base=join(import.meta.dir,'../../../champions-showdown-local');
    const a=await import(join(base,'observed-turns.ts'));
    const b=await import(join(base,'extension/protocol.mjs'));
    api={continueFromObservation:a.continueFromObservation,publicProtocol:b.publicProtocol};
  }
  return api;
}
function draw<T>(arr:T[],rand:PRNG){
  if(arr.length===0)throw Error('No legal candidate');
  return arr[Math.floor(rand.random()*arr.length)];
}
function variation(base:SmogonSet,rand:PRNG):Roster{
  const available=[...statNames],evs:Record<string,number>={};
  for(const amount of [32,32,2]){
    const stat=draw(available,rand);
    available.splice(available.indexOf(stat),1);
    evs[stat]=amount;
  }
  return {...neutral(base.species),...base,nature:draw<{name:string}>(dex.natures.all(),rand).name,evs};
}
function unknownLegal(name:string,known:Seen|undefined,rand:PRNG):Roster|undefined {
  const species=dex.species.get(name);
  if(!species.exists)return;
  const moves=[...(known?.moves??[])];
  const available=[...dex.species.getMovePool(species.id)].filter((m:string)=>!moves.includes(m)&&
    dex.moves.get(m).exists&&!dex.moves.get(m).isNonstandard);
  while(moves.length<4&&available.length){
    const i=Math.floor(rand.random()*available.length);
    moves.push(available.splice(i,1)[0]);
  }
  if(moves.length<1||moves.length>4)return;
  const ability=known?.ability??draw([...new Set(Object.values(species.abilities))] as string[],rand);
  const item=known?.item??(species.requiredItems?.length?draw(species.requiredItems,rand) as string:'');
  const fields={...neutral(name),moves:moves as Roster['moves'],ability,item,weight:1,completeness:'complete' as const};
  return variation(fields,rand);
}
function entries(catalog:Catalog,species:string,seen:Seen|undefined){
  const matched=knownSets(catalog,species,seen);
  if(matched.length)return matched;
  const raw=catalog.get(id(species))??[];
  if(!seen)return raw;
  // No hidden truth is filled in. Use only visible item/ability/move evidence
  // to extend a catalog template, then ask Showdown if the result is legal.
  return raw.slice(0,12).flatMap(set=>{
    const moves=[...new Set([...seen.moves,...set.moves.map(id)])].slice(0,4);
    if(moves.length<1||moves.length>4)return [];
    const amended={...set,item:seen.item??set.item,ability:seen.ability&&id(seen.base)===id(seen.species)?seen.ability:set.ability,
      moves:moves as Entry['moves']};
    return fits(amended,seen)?[amended]:[];
  });
}
function hypothesize(pos:State,catalog:Catalog,seat:Player,log:string[],rand:PRNG,posterior?:number[][],uniqueItems=false) {
  const opp=otherSide(seat);
  const fields=log.filter(l=>l.startsWith('|poke|'+opp+'|')).map(l=>l.split('|')[3]);
  if(fields.length!==6)return;
  const team:Roster[]=[],items=new Set<string>();
  const indices=new Map<string,number>();
  const used:number[]=[];
  let unknown=0;
  for(const [i,detail] of fields.entries()){
    const who=identity(detail);
    const base=id(dex.species.get(who.species).baseSpecies);
    indices.set(base,i);
    const roster=pos.state.preview[opp];
    const seen=[...pos.state.mons.values()].filter(m=>m.side===opp);
    const known=seen.find(m=>id(m.base)===base);
    const remaining=roster.filter(x=>!seen.some(m=>id(m.base)===id(dex.species.get(x).baseSpecies)));
    const k=known?seen.indexOf(known):seen.length+remaining.indexOf(detail.split(',')[0]);
    const group=pos.hypotheses[k];
    if(!group||group[0].seen!==known||known?.transformed)return;
    if(known)used.push(i);
    const weights=posterior?.[k]??group.map(h=>h.weight);
    if(weights.length!==group.length||weights.some(x=>x<0||!Number.isFinite(x)))throw Error('Bad belief');
    const available=uniqueItems?group.map((_,j)=>j).filter(j=>{
      const item=group[j].set?.item;
      return !item||(!items.has(id(item))&&!seen.some(m=>m!==known&&m.item&&id(m.item)===id(item)));
    }):undefined;
    if(available&&!available.length)return;
    const chosen=group[sample(weights,rand.random(),available)];
    let set:Roster;
    if(chosen.set)set={...neutral(who.species),...chosen.set};
    else{
      const eligible=entries(catalog,who.species,known);
      const tail=eligible.slice(group.length-1);
      const pool=tail.length?tail:eligible;
      if(!pool.length||rand.random()<.12){
        const fresh=unknownLegal(who.species,known,rand);
        if(!fresh)return;
        set=fresh;
      }else{
        const baseSet=pool[sample(pool.map(m=>m.weight),rand.random())];
        set=tail.length?{...neutral(who.species),...baseSet}:variation(baseSet,rand);
      }
      unknown++;
    }
    if(id(dex.species.get(set.species).baseSpecies)!==base||!fits(set,known))return;
    if(set.item&&items.has(id(set.item))){
      if(!chosen.set&&!known?.item)set.item='';
      else return;
    }
    if(set.item)items.add(id(set.item));
    team.push({...set,...who,name:known?.name??who.name});
  }
  if(validator.validateTeam(structuredClone(team)))return;
  const leads=[...log].filter(l=>l.startsWith('|switch|'+opp)).slice(0,2).map(l=>{
    const actual=dex.species.get(l.split('|')[3].split(',')[0]);
    return indices.get(id(actual.baseSpecies))??-1;
  });
  if(leads.length!==2||leads.some(i=>i<0)||leads[0]===leads[1])return;
  const bring=[...new Set([...leads,...used])];
  if(bring.length>4)return;
  while(bring.length<4)bring.push(draw([0,1,2,3,4,5].filter(x=>!bring.includes(x)),rand));
  if(rand.random()<.5)[bring[2],bring[3]]=[bring[3],bring[2]];
  return {team,bring:'team '+bring.map(i=>i+1).join(''),unknown};
}
export type OwnState={roster:ReturnType<typeof recoverOwn>;command:string};
export type World={battle:Battle;unknown:number;id:string;conditioned?:boolean};
export async function worlds(current:View,own:OwnState,pos:State,catalog:Catalog,options:Options){
  const {publicProtocol,continueFromObservation}=await historyAPI();
  const events=publicProtocol(current.log);
  const result:World[]=[];
  const excluded:Record<string,number>={};
  const reject=(key:string)=>{excluded[key]=(excluded[key]??0)+1};
  const seen=new Set<string>();
  if(current.request.side.id!==current.side||!/^team [1-6]{4}$/.test(own.command))throw Error('Wrong private input');
  const req=normal(current.request);
  const first=events.indexOf('|turn|1');
  const opening=first>=0&&first===events.length-1;
  if(first<0||(!opening&&!options.later))return {result,excluded:{'outside-window':1},attempts:0};
  let attempts=0;
  let exactAttempts=0;
  for(;result.length<options.requested&&attempts<options.attempts;){
    if(performance.now()>=options.deadline){reject('budget');break}
    const worldSeed=scramble(options.seed,attempts++,105721);
    const hypothesis=hypothesize(pos,catalog,current.side,current.log,rng(worldSeed),options.posterior,options.uniqueItems);
    if(!hypothesis){reject('incompatible-roster');continue}
    const id=Bun.CryptoHasher.hash('sha256',JSON.stringify(hypothesis),'hex');
    if(seen.has(id)){reject('duplicate');continue}
    const [left,right]=current.side==='p1'?[own.roster.team,hypothesis.team]:[hypothesis.team,own.roster.team];
    let b=make({id:0,seed:scramble(worldSeed,1,22913),teams:[left,right]});
    const order=(seat:Player):[Player,string]=>[seat,seat===current.side?own.command:hypothesis.bring];
    if(advance(b,[order('p1'),order('p2')])){reject('bring');continue}
    const start=publicProtocol(view(b,current.side).log);
    if(start.length!==first+1||!start.every((s,i)=>s===events[i])){reject('opening-events');continue}
    const diag={prefix:0,unsupported:0,choices:0,outcomes:0,limited:false};
    if(options.guided&&!opening&&exactAttempts>=1){
      const unhit=()=>options.diagnostic?.['spread/unhit-target']??0;
      const before=unhit();
      let failure=guided(b,events,first+1,current,options.deadline,rng(scramble(worldSeed,2,22914)),publicProtocol,options.diagnostic,options.spread);
      if((options.retryEvents||(options.retrySpread&&unhit()>before))&&failure==='guided-events'&&performance.now()<options.deadline-10){
        if(options.diagnostic)options.diagnostic.retried=(options.diagnostic.retried??0)+1;
        // Same hypothetical sets, independent simulation draw. Recheck the entire prefix.
        b=make({id:0,seed:scramble(worldSeed,3,22913),teams:[left,right]});
        if(advance(b,[order('p1'),order('p2')])){reject('bring');continue}
        const retryStart=publicProtocol(view(b,current.side).log);
        if(retryStart.length!==first+1||!retryStart.every((s,i)=>s===events[i])){reject('opening-events');continue}
        failure=guided(b,events,first+1,current,options.deadline,rng(scramble(worldSeed,4,22914)),publicProtocol,options.diagnostic,options.spread);
        if(!failure&&options.diagnostic)options.diagnostic.replayed=(options.diagnostic.replayed??0)+1;
      }
      if(failure){reject(failure);continue}
      if(!b[current.side].requestState||normal(b[current.side].activeRequest)!==req){reject('guided-own');continue}
      result.push({battle:b,unknown:hypothesis.unknown,id,conditioned:true});
      seen.add(id);
      continue;
    }
    exactAttempts++;
    const battles=opening?[b]:continueFromObservation(b,events,Math.min(options.deadline,performance.now()+65),diag,true);
    const matching=battles.find(x=>x[current.side].requestState&&normal(x[current.side].activeRequest)===req&&
      normal(publicProtocol(view(x,current.side).log))===normal(events));
    if(!matching){reject(diag.limited?'verification-budget':diag.unsupported?'unsupported-event':battles.length?'own-request':'history');continue}
    result.push({battle:matching,unknown:hypothesis.unknown,id});
    seen.add(id);
  }
  return {result,excluded,attempts};
}
