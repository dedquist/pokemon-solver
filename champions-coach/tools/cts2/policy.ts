import { Battle, PRNG } from 'pokemon-showdown';
import { enumerateChoices, enumerateReplacements, type Player } from '../../src/choices';
import { previewOrders, previewProtocol } from '../../src/preview';
import { battleSeed, scramble } from '../paired-match';
import { formatid } from '../training-pool';
import type { Pair } from './schedule';

export const seats:Player[]=['p1','p2'];
// Keep the Showdown battle seed fixed across legs. With independent
// policy streams the two legs and both roles get their own random tape.
// Tested arms still see identical draws at equal decision numbers.
export function decisionStream(seed:number,ordinal:number,role:0|1,leg?:Player){
  const key=role===0?15317:211013;
  return scramble(seed,ordinal,leg===undefined?key:key^(leg==='p1'?0x21736a55:0x50c18bd2));
}
export const rng=(seed:number)=>new PRNG(battleSeed(seed));
export const randomAt=(seed:number,index:number,stream:number)=>rng(scramble(seed,index,stream)).random();
export function make(pair:Pair) {
  return new Battle({formatid,seed:battleSeed(pair.seed),
    p1:{name:'p1',team:structuredClone(pair.teams[0])},p2:{name:'p2',team:structuredClone(pair.teams[1])}});
}
const previews=previewOrders(6).map(previewProtocol);
export function menu(b:Battle,side:Player) {
  switch(b[side].requestState) {
    case 'teampreview': if(b[side].pokemon.length!==6)throw Error('Not Reg M-D team size');return previews;
    case 'move': return enumerateChoices(b,side,true,true).map(x=>x.protocol);
    case 'switch': return enumerateReplacements(b,side).map(x=>x.protocol);
    default: return [];
  }
}
export function uncertain(b:Battle, players:Player[]) {
  if(b.log.some(l=>l.startsWith('|showteam|')))throw Error('Open team sheet');
  if(!players.length)return 'no-request';
  if(players.some(s=>b[s].requestState==='move'&&b[s].activeRequest?.active?.some((mon:any)=>
    mon?.maybeTrapped||mon?.maybeDisabled||mon?.maybeLocked)))return 'uncertain-private-legality';
}
export function advance(b:Battle, commands:[Player,string][]) {
  const offset=b.log.length;
  b.sentLogPos=offset;
  for(const [side,cmd] of commands) {
    if(!b.choose(side,cmd))return 'simulator-rejected:'+String(b[side].choice.error).slice(0,100);
  }
  if(b.log.slice(offset).some(line=>/^\|(?:error|bigerror)\||STACK LIMIT EXCEEDED|LINE LIMIT EXCEEDED/.test(line)))throw Error('Simulator limit');
}
export function probabilities(logits:number[],temp=1) {
  if(!logits.length||!logits.every(Number.isFinite)||!Number.isFinite(temp)||temp<0)throw Error('Invalid policy');
  const top=Math.max(...logits);
  if(!temp)return logits.map((_,i)=>Number(i===logits.indexOf(top)));
  const w=logits.map(v=>Math.exp((v-top)/temp));
  const sum=w.reduce((a,b)=>a+b,0);
  return w.map(v=>v/sum);
}
export function sample(probs:number[],draw:number,indices=probs.map((_,i)=>i)) {
  if(!indices.length||!(draw>=0&&draw<1))throw Error('Invalid lottery');
  const mass=indices.reduce((s,i)=>s+probs[i],0);
  if(!mass)return indices[Math.floor(draw*indices.length)];
  let x=draw*mass;
  return indices.find(i=>(x-=probs[i])<0)??indices.at(-1)!;
}
/** A different GPU batch shape can perturb a categorical boundary by a few
 * parts per million. Use exactly the same draw with singleton inference when
 * this could change a decision. This never changes the policy temperature. */
export function sensitiveDecision(logits:number[],temp:number,draw:number,duplicates=1){
  if(logits.length<2)return false;
  if(!temp){
    const top=Math.max(...logits);
    return logits.filter(v=>top-v<5e-4).length>duplicates;
  }
  const p=probabilities(logits,temp);
  let x=0;
  for(let i=0;i<p.length-1;i++){
    x+=p[i];
    if(Math.abs(x-draw)<3e-5)return true;
  }
  return false;
}
export function changeMask(p:string,q:string) {
  const a=p.split(', '), b=q.split(', ');
  return Number(a[0]!==b[0])+2*Number(a[1]!==b[1]);
}
export const isSwitch=(protocol:string)=>/(^|, )switch /.test(protocol);
export function alternatives(commands:string[],selected:number,probs:number[],seed:number) {
  const original=commands[selected];
  const control=[selected];
  for(const shift of [1,2,3]) {
    const eligible=commands.flatMap((cmd,i)=>changeMask(original,cmd)===shift?[i]:[]);
    if(eligible.length)control.push(sample(probs,randomAt(seed,shift,41102),eligible));
  }
  const expanded=control.slice();
  const switching=isSwitch(original);
  const inverse=commands.flatMap((cmd,i)=>isSwitch(cmd)!==switching?[i]:[]);
  let changed=-1;
  if(inverse.length&&!control.some(i=>inverse.includes(i))) {
    // Change one actor and preserve the partner whenever possible.
    const single=inverse.filter(i=>changeMask(original,commands[i])!==3);
    const pool=single.length?single:inverse;
    const add=pool[Math.floor(randomAt(seed,0,41004)*pool.length)];
    changed=expanded.findIndex(i=>changeMask(original,commands[i])===changeMask(original,commands[add]));
    if(changed<=0)throw Error('Missing matched alternative');
    expanded[changed]=add;
  }
  return {control,expanded,changed};
}
export function allocation(id:number) {
  // A full block covers every combination of phase, player and source opponent.
  const index=(id%100000)%24;
  return { source:['T3','B','G37'][index%3], phase:['opening','middle','late','replacement'][Math.floor(index/3)%4], side:seats[Math.floor(index/12)] };
}
export function stageOf(turn:number,phase:string) {
  return phase==='switch'?'replacement':turn<=2?'opening':turn<=5?'middle':'late';
}
export const terminalScore=(b:Battle,side:Player)=>b.winner?Number(b.winner===side):0.5;
