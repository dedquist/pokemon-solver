/** U111. Only actor-visible categories enter sampling. The payload is opaque,
 * copied lazily before choices. Keep simulator snapshots private to the worker. */
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';

export const groups=['behind','level','ahead'] as const;
type Group=typeof groups[number];
type Pick<T>={source:number,group:Group,step:number,weight:number,payload:T};
function draw(seed:number,id:number,stream:string){
  return (createHash('sha256').update(JSON.stringify(['U111',seed,id,stream])).digest().readUInt32LE(0)+.5)/4294967296;
}
// Freeze the stratum before a match. If it is never reached, return no sample.
export function target(seed:number,id:number):Group{
  return groups[Math.floor(3*draw(seed,id,'group'))];
}
export function rarity(tags:ReadonlySet<string>){
  // Non-additive. Never multiply weights for coincident effects.
  if(tags.has('screens')||tags.has('own/status')||tags.has('foe/status'))return 3;
  if(tags.has('move/weather+terrain')||tags.has('own/boost')||tags.has('foe/boost'))return 2;
  return 1;
}
export class StartSampler<T>{
  private last=-1;
  private total=0;
  private pick:Pick<T>|null=null;
  private closed=false;
  readonly group:Group;
  constructor(private seed:number,private source:number,private weighted=true){
    assert(Number.isSafeInteger(seed)&&Number.isSafeInteger(source));
    this.group=target(seed,source);
  }
  offer(step:number,tags:ReadonlySet<string>,capture:()=>T){
    assert(!this.closed&&Number.isSafeInteger(step)&&step>this.last);
    this.last=step;
    if(!tags.has('move')||!tags.has('move/'+this.group))return;
    if(![...tags].some(t=>/^move[/]active[/][12]v[12]$/.test(t)))return;
    const weight=this.weighted?rarity(tags):1;
    this.total+=weight;
    if(draw(this.seed,this.source,'row/'+step)*this.total<weight)
      this.pick={source:this.source,step,group:this.group,weight,payload:capture()};
  }
  finish(){
    assert(!this.closed);
    this.closed=true;
    const chosen=this.pick;
    this.pick=null;
    return chosen;
  }
}
// Sort independently of worker completion order. Unfilled slots use normal play.
export function allocate<T>(seed:number,picks:Pick<T>[],quota:number){
  assert(Number.isSafeInteger(quota)&&quota>0);
  const seen=new Set<number>();
  const ranked=picks.map(p=>{
    assert(!seen.has(p.source)&&p.group===target(seed,p.source));
    seen.add(p.source);
    return {p,rank:draw(seed,p.source,'quota')};
  }).sort((a,b)=>a.rank-b.rank||a.p.source-b.p.source);
  return groups.map(group=>{
    const candidates=ranked.filter(x=>x.p.group===group);
    const chosen=candidates.slice(0,quota).map(x=>x.p);
    return {group,available:candidates.length,chosen,missing:quota-chosen.length};
  });
}
