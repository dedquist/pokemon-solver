/** Estimated CTS particles only. Starting with an independently generated
 * Showdown battle, play legal historical actions under sampled randomness.
 * Accept a particle only when all non-HP events match. At a request boundary
 * condition hypothetical HP on the *public* bar and (at the final boundary)
 * the player's own request. This is not exact reconstruction. No real
 * opponent request, team, internal HP or original battle seed is accepted.
 */
import type {Battle,PRNG} from 'pokemon-showdown';
import type {Player} from '../../src/choices';
import {advance,seats} from './policy';
import {dex,id,keys,publicHealth} from './public';
import {ctsMenu,uncertainRequest,type View} from './menu';
import {extractChannelMessages} from 'pokemon-showdown/dist/sim/battle.js';

type Slot={move?:string;target?:string;incoming?:string;mega?:boolean;blocked?:boolean};
const slot=(actor:string)=>/^(p[12][ab]): /.exec(actor)?.[1];
const which=(s:Player,k:number)=>s+(k===0?'a':'b');
function choices(b:Battle,side:Player,history:string[]){
  const switching=b[side].requestState==='switch';
  const actions=new Map<string,Slot>();
  let moved=false;
  for(const line of history){
    const [,kind,actor='',arg='',target='',...tags]=line.split('|');
    if(kind==='turn'||kind==='upkeep')break;
    const who=slot(actor);
    if(kind==='move')moved=true;
    if(!who||!who.startsWith(side))continue;
    const rec=actions.get(who)??{};
    if(kind==='-mega')rec.mega=true;
    if(kind==='switch'&&(switching||!moved)&&!rec.incoming)rec.incoming=actor.slice(5);
    if(kind==='move'&&!rec.move&&!tags.some(x=>x.startsWith('[from]'))){
      rec.move=dex.moves.get(arg).id;
      rec.target=slot(target);
    }
    if(['faint','cant','drag'].includes(kind))rec.blocked=true;
    actions.set(who,rec);
  }
  const req=b[side].activeRequest;
  return ctsMenu(b,side,uncertainRequest(req)).filter(cmd=>cmd.split(', ').every((part,k)=>{
    const rec=actions.get(which(side,k));
    if(part==='pass')return true;
    const [kind,n,...flags]=part.split(' ');
    if(kind==='switch')return rec?.incoming===b[side].pokemon[Number(n)-1]?.name;
    if(kind!=='move'||!rec||rec.incoming||!!rec.mega!==flags.includes('mega'))return false;
    if(!rec.move)return !!rec.blocked;
    const move=req.active?.[k]?.moves[Number(n)-1];
    if(!move||id(move.id)!==rec.move)return false;
    const loc=Number(flags.find(f=>/^-?\d+$/.test(f)));
    return !loc||!rec.target||rec.target===which(loc<0?side:side==='p1'?'p2':'p1',Math.abs(loc)-1);
  }));
}

export function signature(line:string){
  const [_,e]=line.split('|');
  if(!['switch','drag','replace','-damage','-heal','-sethp'].includes(e))return line;
  // Retain every status, source, target, effect and faint. HP is the only
  // coordinate permitted to disagree, and only before conditioning.
  return line.replace(/\|[1-9]\d*\/(?:100|48)[gyr]?(?=[ |]|$)/g,'|~');
}
/** Return aggregate event categories only. No raw lines leave a local prefix audit. */
export function mismatchKind(expected:string,generated:string) {
  const [,ev,a,b,c]=expected.split('|'),[,made,who,what,to]=generated.split('|');
  if(made!==ev)return 'kind/'+ev+'/'+made;
  if(a!==who)return ev+'/actor';
  if(b!==what)return ev+'/value';
  if(ev==='move'){
    const spread=(line:string)=>line.split('|').slice(5).filter(x=>x.startsWith('[spread] '));
    const x=spread(expected),y=spread(generated);
    if(x.length||y.length){
      if(x.length!==1||y.length!==1)return 'spread/presence';
      const hits=(s:string)=>s.slice(9).split(',').sort().join(',');
      if(hits(x[0])!==hits(y[0]))return 'spread/different-hits';
      if(x[0]!==y[0])return 'spread/order';
      if(expected.split('|').slice(5).join('|')!==generated.split('|').slice(5).join('|'))return 'spread/effects';
      const left=slot(c??''),right=slot(to??'');
      if(!left||!right)return 'spread/empty-target';
      if(left===right)return 'spread/identity';
      const list=x[0].slice(9).split(',').filter(Boolean);
      if(!list.length)return 'spread/no-hit';
      if(!list.includes(left)||!list.includes(right))return 'spread/unhit-target';
      return 'spread/nominal-only';
    }
  }
  if(c!==to&&ev==='move'){
    const target=dex.moves.get(b).target;
    const tag=expected.split('|').slice(5).find(x=>x.startsWith('['))?.split(' ')[0]??'-';
    const other=generated.split('|').slice(5).find(x=>x.startsWith('['))?.split(' ')[0]??'-';
    return 'target/'+target+'/'+(tag===other?tag:'annotations');
  }
  if(c!==to)return ev+'/target';
  return ev+'/detail';
}
/** On native area attacks Showdown can print a different nominal target
 * even when the complete [spread] hit list is identical. Permit this only
 * in an explicitly estimated particle, never in the exact verifier. */
export function sameSpread(expected:string,generated:string) {
  const a=expected.split('|'),b=generated.split('|');
  if(a[1]!=='move'||a[4]===b[4]||a.length!==b.length||
     a.some((x,i)=>i!==4&&x!==b[i]))return false;
  const move=dex.moves.get(a[3]);
  if(!move.exists||!['allAdjacentFoes','allAdjacent'].includes(move.target))return false;
  const actor=slot(a[2]??''),x=slot(a[4]??''),y=slot(b[4]??'');
  if(!actor||!x||!y||x===y)return false;
  const fields=a.slice(5).filter(x=>x.startsWith('[spread] '));
  if(fields.length!==1)return false;
  const hits=fields[0].slice(9).split(',');
  if(hits.length!==new Set(hits).size||hits.some(p=>!/^p[12][ab]$/.test(p)||p===actor||
      move.target==='allAdjacentFoes'&&p.slice(0,2)===actor.slice(0,2)))return false;
  return hits.includes(x)&&hits.includes(y);
}

function condition(b:Battle,lines:string[],v:View,final:boolean,rand:PRNG){
  const bars=new Map<string,string>();
  for(const line of lines){
    const [,event,actor,value,detail,second]=line.split('|');
    const which=slot(actor??'');
    if(!which)continue;
    const key=keys(which.slice(0,2),actor);
    if(event==='switch'||event==='drag')bars.set(key,detail);
    if(['-damage','-heal','-sethp'].includes(event))bars.set(key,value);
    if(event==='-sethp'&&second&&slot(detail))bars.set(keys(detail.slice(0,2),detail),second);
    if(event==='replace'||event==='-transform')return false;
  }
  for(const side of seats)for(const [i,p] of b[side].pokemon.entries()){
    const bar=bars.get(side+':'+p.name);
    if(final&&side===v.side){
      const own=v.request.side.pokemon[i];
      if(!own||own.ident!==side+': '+p.name)return false;
      const n=Number.parseInt(own.condition,10);
      if(!Number.isSafeInteger(n)||n<0||n>p.maxhp||(!n)!==p.fainted)return false;
      p.hp=n;
      if(p.getHealth().secret!==own.condition)return false;
    }
    if(!bar)continue;
    if(!(final&&side===v.side)&&!p.fainted){
      const {lo,hi}=publicHealth(bar);
      const possible:number[]=[];
      for(let n=Math.max(1,Math.floor(lo*p.maxhp));n<=Math.min(p.maxhp,Math.ceil(hi*p.maxhp));n++){
        p.hp=n;
        if(p.getHealth().shared.split(' ')[0]===bar.split(' ')[0])possible.push(n);
      }
      if(!possible.length)return false;
      p.hp=possible[Math.floor(rand.random()*possible.length)];
    }
    if(p.getHealth().shared.split(' ')[0]!==bar.split(' ')[0])return false;
  }
  // Ask the simulator to reissue its requests after a change of hypothesis.
  b.makeRequest();
  return true;
}

export function guided(b:Battle,events:string[],offset:number,v:View,deadline:number,rand:PRNG,
    protocol:(log:string[])=>string[],diagnostic?:Record<string,number>,spread=false){
  let steps=0;
  while(offset<events.length){
    if(b.ended||performance.now()>=deadline||++steps>48)return 'guided-budget';
    const start=b.log.length;
    const acts:[Player,string][]=[];
    for(const seat of seats.filter(s=>b[s].requestState)){
      const matches=choices(b,seat,events.slice(offset));
      if(!matches.length)return 'guided-choices';
      acts.push([seat,matches[Math.floor(rand.random()*matches.length)]]);
    }
    if(!acts.length||advance(b,acts)||b.ended)return 'guided-commands';
    const extra=protocol(extractChannelMessages(b.log.slice(start).join('\n'),[0])[0]);
    if(!extra.length||extra.length+offset>events.length)return 'guided-length';
    for(let i=0;i<extra.length;i++){
      const observed=signature(events[offset+i]),made=signature(extra[i]);
      if(made===observed)continue;
      if(spread&&sameSpread(observed,made)){
        if(diagnostic)diagnostic['spread-alias']=(diagnostic['spread-alias']??0)+1;
        continue;
      }
      if(diagnostic){
        const key=mismatchKind(observed,made);
        diagnostic[key]=(diagnostic[key]??0)+1;
      }
      return 'guided-events';
    }
    offset+=extra.length;
    if(!condition(b,events.slice(0,offset),v,offset===events.length,rand))return 'guided-bar';
  }
  // Keep the accepted public prefix for all future observations. A generated
  // split or private log line is never carried into the real observation.
  b.log=v.log.slice();
  b.sentLogPos=b.log.length;
  return null;
}
