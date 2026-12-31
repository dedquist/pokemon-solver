import { existsSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { Dex, PRNG } from 'pokemon-showdown';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { holdout } from '../elite-league';
import { smogonTeamPool } from '../league-team-pool';
import { battleSeed, scramble } from '../paired-match';
import { formatid, type Entry } from '../training-pool';
import { verify, priorExperiments, legacy, root, runPath, read, save, hash, snapshot, commonFiles, seal, status } from './io';

export type Pair = {id:number; seed:number; teams:[Entry[],Entry[]]};
const dex = Dex.forFormat(formatid);
const bases = new Map<string,string>();
function base(name: string) {
  if (!bases.has(name)) bases.set(name, dex.toID(dex.species.get(name).baseSpecies));
  const result=bases.get(name);
  if (!result) throw Error('Missing base species');
  return result;
}
export function family(team: {species:string}[]) {
  const members = team.map(m=>base(m.species)).sort();
  if (new Set(members).size !== 6) throw Error('Not six distinct base species');
  return members.map((_,i)=>members.filter((_,j)=>i!==j).join('/'));
}
// No two different partitions share any five base species. Inside a partition
// allow related teams; record distinct rosters separately for uncertainty checks.
export class Registry {
  readonly seeds = new Set<number>();
  readonly owners = new Map<string,string>();
  private exact = new Set<string>();
  eligible(team:Entry[],tag:string){
    return !this.exact.has(team.map(a=>base(a.species)).sort().join('/')) &&
      family(team).every(k=>!this.owners.has(k)||this.owners.get(k)===tag);
  }
  remember(pair: Pick<Pair,'seed'|'teams'>, tag: string) {
    this.seeds.add(pair.seed);
    for(const team of pair.teams) {
      for (const key of family(team)) this.owners.set(key, tag);
      this.exact.add(team.map(a=>base(a.species)).sort().join('/'));
    }
  }
  accept(pair: Pair, tag: string, distinct: boolean) {
    if(this.seeds.has(pair.seed)) return false;
    const keys = pair.teams.map(team=>team.map(a=>base(a.species)).sort().join('/'));
    if(keys[0]===keys[1] || (distinct && keys.some(k=>this.exact.has(k)))) return false;
    if(pair.teams.some(team=>family(team).some(k=>this.owners.has(k) && this.owners.get(k)!==tag))) return false;
    this.remember(pair, tag);
    return true;
  }
}
function importHistory(reg:Registry) {
  const files: string[]=[];
  for(const name of readdirSync(legacy)) {
    if(name.startsWith('cts-')) files.push(join(legacy,name,'schedule.json'));
    files.push(join(legacy,name,'held-mirrored-plan.json'));
  }
  files.push(...['confirm-final','phase-diagnostic-01'].map(d=>'runs/openvgc-v030/'+d+'/manifest.json'));
  for(const f of files.filter(existsSync)) {
    const data=read(f);
    for(const rows of Object.values(data)) if(Array.isArray(rows)) for(const p of rows) {
      if(!Number.isInteger(p?.seed))continue;
      reg.seeds.add(p.seed);
      if(p.teams?.length===2 && p.teams.every((t:any)=>Array.isArray(t)&&t.length===6)) reg.remember(p,'train');
    }
  }
  for(const dir of priorExperiments()) {
    if(!existsSync(join(dir,'schedule-index.json'))) continue;
    const index=read(join(dir,'schedule-index.json'));
    for(const [split,info] of Object.entries(index.splits) as [string,{hash:string;tag:string}][]) {
      const file=join(dir,split+'.json');
      if(hash(file)!==info.hash) throw Error('Earlier schedule changed');
      for(const row of read(file))reg.remember(row,info.tag==='train'?'train':'archive');
    }
  }
}
export function readSplit(plan:string, split:string):Pair[] {
  const dir=runPath(plan);
  const info=read(join(dir,'schedule-index.json')).splits[split];
  if(!info) throw Error('Unknown split');
  const file=join(dir,split+'.json');
  if(hash(file)!==info.hash)throw Error('Schedule hash mismatch');
  return read(file);
}
async function main(){
  verify();
  const [name,seedText,mode] = Bun.argv.slice(2);
  const seed = Number(seedText);
  if(!Number.isSafeInteger(seed)||!name||!['campaign','smoke','extension','screen','long','eval'].includes(mode)) throw Error('Expected plan name, seed and mode');
  const tiny=mode==='smoke';
  const dir=runPath(name);
  mkdirSync(root,{recursive:true});
  if(existsSync(join(dir,'schedule-index.json')))throw Error('Already sealed');
  mkdirSync(dir,{recursive:true});
  const priors=await loadSmogonPriors();
  if(!priors)throw Error('Missing priors');
  const {pool,id}=smogonTeamPool(priors);
  const reg=new Registry();
  const splits: Record<string,object>={};
  const config:[string,number,string,boolean?][] = tiny ?
    [['train',36,'train'],['validation',16,'validation'],['pilot',36,'pilot'],['dev',24,'dev'],['stress',8,'stress',true]] :
    mode==='eval' ? [['dev',2048,'roll60-dev'],['replication',2048,'roll60-open']] :
    mode==='long' ? [['dev',4096,'long-dev'],['confirm',4096,'long-confirm'],['train',21000,'train'],['trainB',21000,'train'],['trainC',21000,'train'],['trainD',21000,'train'],['trainE',21000,'train']] :
    mode==='screen' ? [['dev',3072,'new-dev'],['replication',1536,'new-screen-check']] :
    mode==='extension' ? [['train',20000,'train'],['validation',1200,'validation'],['dev',1200,'dev'],['confirm',4000,'confirm']] :
    [['pilot',2304,'pilot'],['train',15000,'train'],['replica',15000,'train'],
     ['teacher',32000,'train'],['validation',3200,'validation'],['calibration',1200,'calibration'],
     ['dev',2400,'dev'],['replication',1600,'replication'],['stress',768,'stress',true],
     ['confirm',4096,'confirm'],['reserve',4096,'reserve']];
  const settings={name,seed,id,mode,config,formatid,history:!tiny};
  // The original joint rejection sampler could exhaust its attempt limit
  // on the long-tailed stress partition. Never change a completed draw.
  const recovery=existsSync(join(dir,'manifest.json'))&&existsSync(join(dir,'replication.json'))&&!existsSync(join(dir,'stress.json'));
  if(recovery){
    const {source,...before}=read(join(dir,'manifest.json'));
    if(JSON.stringify(settings)!==JSON.stringify(before))throw Error('Different plan');
    for(const [path,digest] of Object.entries(source.hashes)){
      if(path==='tools/cts2/schedule.ts' ? hash(join(dir,'source',path))!==digest : hash(path)!==digest)throw Error('Changed input '+path);
    }
    const resumed=join(dir,'scheduler-v2');
    mkdirSync(resumed,{recursive:true});
    seal(resumed,{parent:hash(join(dir,'manifest.json')),strategy:'stress-only: first eligible roster from each independent stream',
      source:snapshot(resumed,[...commonFiles,'tools/cts2/schedule.ts'])});
  } else seal(dir,{...settings,source:snapshot(dir,[...commonFiles,'tools/cts2/schedule.ts'])});
  if(!tiny) {
    status(dir,name,'Kontrollerar tidigare laggrupper',0,1);
    importHistory(reg);
    // Reconstruct block 3092 training teams from the archived sampling schedule,
    // retaining every scheduled team, including matches that were aborted.
    const blocks=read('runs/cts-ppo-night-fresh-01/progress.json').block;
    for(let b=1;b<=blocks;b++) {
      for(let j=0;j<32;j++) {
        const s=scramble(100000+b,j,7342);
        const rng=new PRNG(battleSeed(s));
        reg.remember({seed:s,teams:[pool.drawTeam(rng,b=>!holdout(b)),pool.drawTeam(rng,b=>!holdout(b))]},'train');
      }
      if(b%100===0) {
        console.log('PPO history',b,blocks,reg.owners.size);
        status(dir,name,'Återskapar tidigare träningslag',b,blocks);
      }
    }
  }
  const history={seeds:reg.seeds.size, families:reg.owners.size};
  for(const [i,[split,count,tag,stress]] of config.entries()) {
    const file=join(dir,split+'.json');
    const pairs: Pair[]=[];
    const species = new Map<string,number>();
    let tries=0,stressDraws=0;
    while(pairs.length<count) {
      if(++tries>count*(mode==='eval'?1000:mode==='long'?250:100))throw Error('Too few eligible teams '+split);
      const s=scramble(seed,tries,193481+i*137913);
      if(reg.seeds.has(s))continue;
      const rng=new PRNG(battleSeed(s));
      const team=(j:number)=>{
        if(!stress)return pool.drawTeam(rng,key=>!holdout(key));
        const independent=new PRNG(battleSeed(scramble(s,j,78433)));
        for(let attempt=0;attempt<5000;attempt++){
          const roster=pool.drawTeam(independent,holdout);
          stressDraws++;
          if(reg.eligible(roster,tag))return roster;
        }
        throw Error('Stress roster exhausted');
      };
      const pair:Pair={id:(mode==='screen'?20000000:0)+100000*(1+i)+pairs.length,seed:s,teams:[team(0),team(1)]};
      if(mode==='screen'&&family(pair.teams[0]).some(k=>family(pair.teams[1]).includes(k)))continue;
      if(!reg.accept(pair,tag,tag!=='train'))continue;
      pairs.push(pair);
      for(const mon of pair.teams.flat())species.set(mon.species,(species.get(mon.species)??0)+1);
      if(pairs.length%500===0)status(dir,name,'Förbereder lag · '+split,pairs.length,count);
    }
    const meta={count,tag,tries,stress:!!stress,species:species.size,top6:[...species.values()].sort((a,b)=>b-a).slice(0,6).reduce((a,b)=>a+b,0)/(count*12)};
    if(existsSync(file)) {
      if(JSON.stringify(read(file))!==JSON.stringify(pairs))throw Error('Cannot resume with different schedule');
    } else save(file,pairs);
    splits[split]={...meta,stressDraws,hash:hash(file)};
    console.log(split,meta);
  }
  save(join(dir,'schedule-index.json'),{name,seed,history,splits,sourceHash:hash(join(dir,'manifest.json')),
    recovery:recovery?hash(join(dir,'scheduler-v2','manifest.json')):undefined});
  status(dir,name,'Laggrupper låsta',config.length,config.length,{finished:true});
}
if(import.meta.main) await main();
