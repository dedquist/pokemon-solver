/** Neutral reference damage ranges, using the installed Champions Showdown mod.
 *
 * The function accepts exactly the same public/own tokens as the policy.
 * No live Battle is accessible. This is a one-hit reference scenario, not
 * a simulation of the current turn. No item or ability effects, weather,
 * screens, redirection or changes of form are assumed. Use only fixed-power
 * attacks and attach endpoint features, never adjust or remove a logit here.
 */
import { Battle } from 'pokemon-showdown';
import { formatid } from '../training-pool';
import { dex,stats } from './public';
import { type Input,vocab,vocabHash,healthHash } from './features';

export const physicsVersion='cts-neutral-showdown/1';
export const physicsHash=Bun.CryptoHasher.hash('sha256',vocabHash+'|'+physicsVersion,'hex');
export const championsPhysics=Bun.CryptoHasher.hash('sha256',healthHash+'|'+physicsVersion,'hex');
const dict=vocab().dictionary;
const byId=Object.fromEntries(Object.entries(dict).map(([v,i])=>[i,v]));
const key=(n:number)=>byId[n]?.split('/').at(-1)??'';
const coreStats=['hp',...stats.slice(0,5)];
const empty=()=>Object.fromEntries(coreStats.map(k=>[k,0]));
const set=(species:string)=>({level:50,nature:'Hardy',species,item:'',ability:'',moves:['Protect'],evs:empty()});
const chambers=new Map<string,Battle>();
let low=false;
function chamber(a:string,b:string) {
  const identity=a+'/'+b;
  let sim=chambers.get(identity);
  if(!sim){
    sim=new Battle({formatid,seed:[75,123,33,1],
      p1:{name:'me',team:[set(a)]},p2:{name:'them',team:[set(b)]}});
    const calc=sim.randomizer;
    sim.randomizer=function(base:number){
      const random=this.prng.random;
      // Let the mod itself perform rounding and every damage modifier.
      this.prng.random=(n?:number,to?:number)=>{
        if(n!==16||to!==undefined)throw Error('Different damage randomizer');
        return low?15:0;
      };
      try{return calc.call(this,base)}finally{this.prng.random=random}
    };
    (sim.prng as any).random=()=>{throw Error('Unsupported extra RNG in reference damage')};
    if(chambers.size>=96)chambers.delete(chambers.keys().next().value!);
    chambers.set(identity,sim);
  }
  return sim;
}
type Mon={species:string;types:string[];boosts:Record<string,number>;status:string;actual?:Record<string,number>;
  spreads:{nature:string;evs:Record<string,number>}[];slot:number;signature:string};

function attach(mon:any,data:Mon,points:Record<string,number>){
  mon.hp=mon.maxhp=points.hp;
  for(const name of stats.slice(0,5))mon.storedStats[name]=points[name];
  mon.boosts={...data.boosts};
  mon.types=data.types.slice();
  mon.status=data.status;
}

export type Probe={requests:number;hits:number;computed:number;unknown:number};
export const probeStats=():Probe=>({requests:0,hits:0,computed:0,unknown:0});
type Range=[number,number];
const ranges=new Map<string,Range>();
function range(actor:Mon,target:Mon,move:string,spread:boolean,info:Probe):Range {
  info.requests++;
  const signature=actor.signature+'::'+target.signature+'::'+move+'/'+Number(spread);
  const known=ranges.get(signature);
  if(known){info.hits++;return known;}
  if(!actor.actual||!actor.species||!target.species){info.unknown++;return [0,0];}
  const sim=chamber(actor.species,target.species);
  const source=sim.p1.pokemon[0],victim=sim.p2.pokemon[0];
  const base=dex.species.get(target.species).baseStats;
  attach(source,actor,actor.actual);
  const rolls:number[]=[];
  for(const sample of target.spreads){
    const params={...set(target.species),...sample};
    const values=Object.fromEntries(coreStats.map(name=>[name,sim.statModify(base,params,name)]));
    if(!Object.values(values).every(v=>Number.isFinite(v)&&v>0))throw Error('Invalid public spread');
    attach(victim,target,values);
    for(const bot of [true,false]){
      const chosen=sim.dex.getActiveMove(move);
      chosen.willCrit=!!chosen.willCrit;
      chosen.spreadHit=spread;
      chosen.hit=1;
      low=bot;
      let damage;
      try{damage=sim.actions.getDamage(source,victim,chosen,true)}
      catch(e){
        if(e instanceof Error&&e.message==='Unsupported extra RNG in reference damage'){info.unknown++;return [0,0];}
        throw e;
      }
      if(damage===false)damage=0;
      if(typeof damage!=='number'||damage<0||!Number.isFinite(damage)){info.unknown++;return [0,0];}
      // Reserve zero for unsupported calculations, including status moves.
      rolls.push(1+Math.min(32766,Math.round(4096*damage/values.hp)));
      info.computed++;
    }
  }
  const value:Range=[Math.min(...rolls),Math.max(...rolls)];
  if(ranges.size>=16000)ranges.delete(ranges.keys().next().value!);
  ranges.set(signature,value);
  return value;
}

export function addRanges(tokens:Int16Array,info:Probe) {
  if(tokens.length%40)throw Error('Misaligned token table');
  const actors=new Map<number,Mon>();
  const targets:Mon[]=[];
  let current:Mon|undefined;
  const moves:{i:number;actor:Mon;move:string}[]=[];
  for(let i=0;i<tokens.length;i+=40){
    const type=tokens[i],r=tokens.subarray(i,i+40);
    if(type===dict.own||type===dict.foe){
      current=undefined;
      const slot=r[16]?0:r[17]?1:-1;
      if(slot<0||r[14])continue;
      const species=key(r[2]);
      const types=[r[3],r[4]].filter(Boolean).map(n=>dex.types.get(key(n)).name);
      const boosts=Object.fromEntries(stats.map((k,j)=>[k,Math.round(r[33+j]*6/4096)]));
      current={species,types,boosts,slot,signature:'',status:key(r[7]),spreads:[]};
      if(type===dict.own){
        current.actual=Object.fromEntries(coreStats.map((n,j)=>[n,Math.round(r[27+j]*250/4096)]));
        if(!Object.values(current.actual).every(v=>v>0)){current=undefined;continue;}
        actors.set(r[1],current);
      }else targets.push(current);
    }else if(type===dict.set&&current&&!current.actual&&current.spreads.length<2){
      const nature=key(r[4])||'Hardy';
      const evs=Object.fromEntries(coreStats.map((n,j)=>[n,Math.round(r[13+j]*32/4096)]));
      if(Object.values(evs).every(n=>n>=0&&n<=32)&&Object.values(evs).reduce((a,b)=>a+b,0)<=66)
        current.spreads.push({nature,evs});
    }else if(type===dict.move&&actors.has(r[1])){
      if(r.subarray(36,40).some(Boolean))throw Error('Occupied move feature column');
      moves.push({i,actor:actors.get(r[1])!,move:key(r[2])});
    }
  }
  for(const mon of [...actors.values(),...targets]){
    if(!mon.actual&&!mon.spreads.length)mon.spreads.push({nature:'Hardy',evs:empty()});
    mon.signature=JSON.stringify(mon);
  }
  for(const {i,actor,move} of moves) {
    const m=dex.moves.get(move);
    if(!m.exists||m.category==='Status'||!m.basePower||m.basePowerCallback||m.damageCallback||m.onBasePower||m.ohko)continue;
    const spread=(m.target==='allAdjacentFoes'&&targets.length>1)||
      (m.target==='allAdjacent'&&targets.length+actors.size>2);
    for(const target of targets) {
      const pair=range(actor,target,move,spread,info);
      tokens.set(pair,i+36+target.slot*2);
    }
  }
}
export function withRanges(row:Input,info:Probe=probeStats()):Input{
  if(row.vocabHash!==vocabHash&&row.vocabHash!==healthHash)throw Error('Wrong feature version');
  const raw=Buffer.from(row.tokens,'base64');
  addRanges(new Int16Array(raw.buffer,raw.byteOffset,raw.byteLength/2),info);
  return {...row,tokens:raw.toString('base64'),vocabHash:row.vocabHash===healthHash?championsPhysics:physicsHash};
}
