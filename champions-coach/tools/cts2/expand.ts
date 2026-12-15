/** Append-only, sharded training schedule. Existing holdouts stay byte-for-byte unchanged. */
import {existsSync,mkdirSync,rmSync,writeFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import {PRNG} from 'pokemon-showdown';
import {loadSmogonPriors} from '../../src/smogon-priors';
import {holdout} from '../elite-league';
import {smogonTeamPool} from '../league-team-pool';
import {battleSeed,scramble} from '../paired-match';
import {formatid} from '../training-pool';
import {commonFiles,hash,read,runPath,save,seal,snapshot,verify,status,legacy,priorExperiments} from './io';
import {family,readSplit,type Pair} from './schedule';

const [id,base,seedText,totalText='12',sizeText='12288']=Bun.argv.slice(2);
const seed=Number(seedText),shards=Number(totalText),size=Number(sizeText);
if(![seed,shards,size].every(x=>Number.isSafeInteger(x)&&x>0)||shards>32||size>20000||base===id)throw Error('Invalid settings');
const root=runPath(id);
verify();
if(existsSync(join(root,'schedule-index.json')))throw Error('Already sealed');
mkdirSync(root,{recursive:true});
const lock=join(root,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
const started=performance.now();
let done=0;
function report(phase:string,opts={}){status(root,id,phase,done,shards*size,{unit:'lagpar',
  seconds:(performance.now()-started)/1000,...opts})}
try{
  report('Kontrollerar frön och undanhållna lag');
  const priors=await loadSmogonPriors();
  if(!priors)throw Error('Missing local priors');
  const {pool,id:poolId}=smogonTeamPool(priors);
  const old=join(runPath(base),'schedule-index.json');
  if(read(join(runPath(base),'family-audit.json')).schedule!==hash(old))throw Error('Unverified base');
  const seen=new Set<number>(),protectedFamilies=new Set<string>();
  const earlier:Record<string,string>={};
  for(const path of priorExperiments().sort()){
    if(!existsSync(join(path,'schedule-index.json')))continue;
    const plan=read(join(path,'schedule-index.json'));
    earlier[plan.name]=hash(join(path,'schedule-index.json'));
    for(const name of Object.keys(plan.splits)){
      const hold=plan.splits[name].tag!=='train';
      for(const row of readSplit(plan.name,name)){
        seen.add(row.seed);
        if(hold)for(const team of row.teams)for(const f of family(team))protectedFamilies.add(f);
      }
    }
  }
  for(const folder of readdirSync(legacy))for(const suffix of ['schedule.json','held-mirrored-plan.json']){
    const file=join(legacy,folder,suffix);
    if(!existsSync(file)||(!folder.startsWith('cts-')&&suffix==='schedule.json'))continue;
    for(const rows of Object.values(read(file)))if(Array.isArray(rows))
      for(const row of rows)if(Number.isInteger(row?.seed))seen.add(row.seed);
  }
  for(const folder of ['confirm-final','phase-diagnostic-01']){
    const file='runs/openvgc-v030/'+folder+'/manifest.json';
    if(existsSync(file))for(const rows of Object.values(read(file)))if(Array.isArray(rows))
      for(const row of rows)if(Number.isInteger(row?.seed))seen.add(row.seed);
  }
  const blocks=read('runs/cts-ppo-night-fresh-01/progress.json').block;
  for(let b=1;b<=blocks;b++)for(let j=0;j<32;j++)seen.add(scramble(100000+b,j,7342));
  const history={seeds:seen.size,held:protectedFamilies.size};
  const source=snapshot(root,[...commonFiles,'tools/cts2/expand.ts','tools/cts2/schedule.ts']);
  const parent={name:base,schedule:hash(old)};
  seal(root,{id,parent,seed,shards,size,earlier,history,formatid,poolId,source});
  const splits:Record<string,object>={};
  let tries=0;
  for(let i=0;i<shards;i++){
    if(existsSync(join(root,'STOP')))break;
    const key='train'+String(i+1).padStart(2,'0');
    const pairs:Pair[]=[];
    const before=tries;
    while(pairs.length<size){
      if(++tries-before>size*100)throw Error('Not enough families');
      const s=scramble(seed,tries,1981221+i*271);
      if(seen.has(s))continue;
      const r=new PRNG(battleSeed(s));
      const teams:Pair['teams']=[pool.drawTeam(r,x=>!holdout(x)),pool.drawTeam(r,x=>!holdout(x))];
      const groups=teams.map(t=>family(t));
      if(groups.some(g=>g.some(f=>protectedFamilies.has(f)))||groups[0].some(f=>groups[1].includes(f)))continue;
      seen.add(s);
      pairs.push({id:12000000+done++,seed:s,teams});
      if(done%1024===0)report('Nya träningslag · '+key);
    }
    const p=join(root,key+'.json');
    if(existsSync(p)){
      if(JSON.stringify(read(p))!==JSON.stringify(pairs))throw Error('Different shard');
    }else save(p,pairs);
    splits[key]={tag:'train',count:size,hash:hash(p),tries:tries-before};
    console.log(key,size,tries-before);
  }
  // Re-read the on-disk files independently before authorizing any trainer.
  if(done===shards*size){
    const checked=new Set<number>();
    for(const [key,info] of Object.entries(splits)){
      const p=join(root,key+'.json');
      if(hash(p)!==(info as {hash:string}).hash)throw Error('Changed shard');
      for(const r of read(p) as Pair[]){
        if(checked.has(r.seed)||!seen.has(r.seed)||r.teams.some(t=>family(t).some(f=>protectedFamilies.has(f))))
          throw Error('Cross-split leakage');
        checked.add(r.seed);
      }
    }
    if(checked.size!==done||seen.size!==done+history.seeds)throw Error('Not enough distinct seeds');
    verify();
    save(join(root,'schedule-index.json'),{name:id,seed,history,parent,splits,sourceHash:hash(join(root,'manifest.json')),verified:checked.size});
    report('Utökad träningspool klar',{finished:true});
  }else report('Pausad',{paused:true});
}catch(e){report('Avbruten',{failed:true});throw e}
finally{rmSync(lock)}
