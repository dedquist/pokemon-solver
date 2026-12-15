/** Independent overlap audit and a separate realistic, fixed-roster development sensitivity test. */
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { Dex, TeamValidator, Teams } from 'pokemon-showdown';
import { formatid, type Entry } from '../training-pool';
import { scramble } from '../paired-match';
import { family, readSplit, type Pair } from './schedule';
import { commonFiles, hash, priorExperiments, read, runPath, save, seal, snapshot, verify } from './io';

export function clusters(pairs:Pair[]){
  const connected=new Map<string,number>();
  const root=Array.from({length:pairs.length},(_,i)=>i);
  function representative(i:number):number{
    while(i!==root[i]){root[i]=root[root[i]];i=root[i]}
    return i;
  }
  for(const [j,pair] of pairs.entries())for(const team of pair.teams)for(const key of family(team)) {
    const prior=connected.get(key);
    if(prior!==undefined)root[representative(j)]=representative(prior);
    connected.set(key,j);
  }
  const sizes=new Map<number,number>();
  const ids=Object.fromEntries(pairs.map((p,j)=>{
    const g=representative(j);
    sizes.set(g,1+(sizes.get(g)??0));
    return [String(p.seed),g];
  }));
  return {ids,count:sizes.size,max:Math.max(...sizes.values())};
}

function sameOrSave(path:string,content:unknown) {
  if(!existsSync(path))save(path,content);
  else if(JSON.stringify(read(path))!==JSON.stringify(content))throw Error('Different cohort already saved');
}
export function audit(plan:string){
  const dir=runPath(plan);
  const registry=read(join(dir,'schedule-index.json'));
  const allSeeds=new Set<number>(),owners=new Map<string,string>(),audit:Record<string,object>={};
  const dex=Dex.forFormat(formatid);
  const train=new Set<string>();
  for(const [split,info] of Object.entries(registry.splits) as [string,any][]){
    const pairs=readSplit(plan,split);
    const species=new Map<string,number>();
    if(pairs.length!==info.count)throw Error('Missing assignments');
    for(const p of pairs){
      if(allSeeds.has(p.seed))throw Error('Seed overlap');
      allSeeds.add(p.seed);
      for(const team of p.teams){
        for(const m of team){
          const key=dex.toID(dex.species.get(m.species).baseSpecies);
          species.set(key,1+(species.get(key)??0));
          if(info.tag==='train')train.add(key);
        }
        for(const key of family(team)){
          const previous=owners.get(key);
          if(previous&&previous!==info.tag)throw Error('Family overlap '+previous+' / '+info.tag);
          owners.set(key,info.tag);
        }
      }
    }
    const group=info.tag!=='train'?clusters(pairs):undefined;
    if(group)sameOrSave(join(dir,split+'.clusters.json'),{schedule:info.hash,...group});
    const top6=[...species.values()].sort((a,b)=>b-a).slice(0,6).reduce((a,b)=>a+b,0)/(pairs.length*12);
    audit[split]={n:pairs.length,baseSpecies:species.size,top6,largestCluster:group?.max,clusters:group?.count};
  }
  for(const [split,info] of Object.entries(registry.splits) as [string,any][]){
    if(info.tag==='train')continue;
    const teams=readSplit(plan,split).flatMap(p=>p.teams);
    const seen=teams.flat().filter(m=>train.has(dex.toID(dex.species.get(m.species).baseSpecies))).length;
    if(info.stress&&seen)throw Error('Stress species seen in train');
    Object.assign(audit[split],{trainSpeciesShare:seen/(teams.length*6)});
  }
  const result={schedule:hash(join(dir,'schedule-index.json')),families:owners.size,seeds:allSeeds.size,audit};
  sameOrSave(join(dir,'family-audit.json'),result);
  console.log(result);
}

export function realistic(name:string,plan:string,seed:number){
  const file='runs/openvgc-v030/openVGCengine/data/format_buckets/'+formatid+'.json';
  verify();
  const data=read(file);
  if(data.format!==formatid||data.teams.length!==20)throw Error('Unexpected public roster catalog');
  const validator=new TeamValidator(formatid);
  const teams:Entry[][]=data.teams.map((x:{src:string},i:number)=>{
    const a=Teams.import(x.src)!;
    for(const p of a)p.name=p.species;
    if(a.length!==6||a.some((p:any)=>p.moves.length!==4||!p.nature||!p.ability)||
      validator.validateTeam(structuredClone(a)))throw Error('Invalid original roster '+i);
    return a;
  });
  const dir=runPath(name);
  if(existsSync(join(dir,'schedule-index.json')))throw Error('Already sealed');
  mkdirSync(dir,{recursive:true});
  const allSeeds=new Set<number>();
  const overlap:Record<string,number>={};
  for(const old of priorExperiments()){
    if(!existsSync(join(old,'schedule-index.json')))continue;
    const index=read(join(old,'schedule-index.json'));
    for(const key of Object.keys(index.splits)){
      const members=new Set<string>();
      for(const p of readSplit(index.name,key)){
        allSeeds.add(p.seed);
        if(index.name===plan)for(const t of p.teams)for(const f of family(t))members.add(f);
      }
      if(index.name===plan)overlap[key]=teams.filter(t=>family(t).some(k=>members.has(k))).length;
    }
  }
  const ids:Record<string,number>={};
  const pairs:Pair[]=[];
  let index=0,draw=0;
  for(let r=0;r<4;r++){
    let group=0;
    for(let i=0;i<teams.length;i++)for(let j=i+1;j<teams.length;j++){
      let s;
      do{s=scramble(seed,++draw,129158)}while(allSeeds.has(s));
      allSeeds.add(s);
      ids[s]=group++;
      pairs.push({id:9000000+index++,seed:s,teams:r%2?[teams[j],teams[i]]:[teams[i],teams[j]]});
    }
  }
  const cfg={name,seed,formatid,source:hash(file),developmentOnly:true,overlap,
    note:'Fixed 20-roster panel. Four seeds per unordered matchup. Possible prior exposure on either side.',
    code:snapshot(dir,[...commonFiles,'tools/cts2/schedule.ts','tools/cts2/cohort.ts'])};
  seal(dir,cfg);
  const path=join(dir,'rosters.json');
  sameOrSave(path,pairs);
  const schedule=hash(path);
  sameOrSave(join(dir,'rosters.clusters.json'),{schedule,ids,count:190,max:4});
  sameOrSave(join(dir,'schedule-index.json'),{name,seed,splits:{rosters:{count:pairs.length,tag:'rosters',hash:schedule}},
    sourceHash:hash(join(dir,'manifest.json'))});
  console.log({verified:teams.length,pairs:pairs.length,overlap});
}
if(import.meta.main){
  const [plan,name,seed]=Bun.argv.slice(2);
  verify();
  audit(plan);
  if(name&&Number.isSafeInteger(Number(seed)))realistic(name,plan,Number(seed));
}
