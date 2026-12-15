import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { commonFiles, hash, models, read, runPath, save, seal, snapshot, status, verify } from './io';
import { legacyScorers, withService } from './service';
import type { Task,Collected } from './rollout';
import { randomAt } from './policy';

const [id,python,plan,split,amount,concurrency='8',mode='main',cap] = Bun.argv.slice(2);
const pilot = split==='pilot';
const count=Number(amount),n=Number(concurrency);
if(!['pilot','train','replica','validation','calibration'].includes(split)||!Number.isInteger(n)||n<1||n>16||
    !Number.isInteger(count)||count<=0||!['main','smoke','quick'].includes(mode))throw Error('Arguments');
verify();
const dir=runPath(id);
// Each split is atomically saved and locked before collection. Later partitions
// may still be under construction, and cannot change these scheduled matches.
const planDir=runPath(plan);
const sourceFile=join(planDir,split+'.json');
const pairs:Task['pair'][] = read(sourceFile);
if(pairs.length!==read(join(planDir,'manifest.json')).config.find((x:string[])=>x[0]===split)[1])
  throw Error('Split size changed');
if(existsSync(join(planDir,'schedule-index.json'))&&hash(sourceFile)!==read(join(planDir,'schedule-index.json')).splits[split].hash)
  throw Error('Changed schedule');
if(cap){
  if(!Number.isInteger(Number(cap))||Number(cap)>pairs.length||Number(cap)<count)throw Error('Invalid collection cap');
  pairs.length=Number(cap);
}
if(count>pairs.length)throw Error('Insufficient schedule');
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing priors');
mkdirSync(join(dir,'parts'),{recursive:true});
if(existsSync(join(dir,'complete.json')))throw Error('Already complete');
const repeats=mode==='smoke'?2:mode==='quick'?3:4;
const check=mode==='smoke'?2:pilot?6:4;
const adaptive=mode==='main'&&!pilot;
const partSize=mode==='smoke'?4:16;
const config={version:'cts-choices/2',id,plan,split,count,mode,repeats,check,partSize,adaptive,cap:cap?Number(cap):undefined,
  seal:hash(sourceFile),individualSeal:true,models,preview:'B',behavior:'T3',temperature:1,
  pilotRule:'Independent mean gain of expanded over control winner, paired by source. Also measure switch vs stay alone.',
  source:snapshot(dir,[...commonFiles,...['schedule.ts','policy.ts','service.ts','score.py','rollout.ts','collect.ts'].map(f=>'tools/cts2/'+f)])};
seal(dir,config);
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
let attempted=0,done=0,priorSeconds=0,branches=0,hits=0,lookups=0,changed=0,switches=0;
const reasons:Record<string,number>={},stages:Record<string,number>={},parts:{file:string;hash:string}[]=[];
const start=performance.now();
const summary=()=>({attempted,done,seconds:priorSeconds+(performance.now()-start)/1000,branches,hits,lookups,
  changed,switches,reasons,stages});
const phase=pilot?'Pilot · oberoende dragjämförelser':split==='validation'?'Validering · dragjämförelser':'Självspel · dragjämförelser';
function account(rows:Collected[]){
  for(const rec of rows) {
    if(pairs[attempted]?.id!==rec.id||pairs[attempted].seed!==rec.seed||rec.split!==split)throw Error('Wrong source order');
    attempted++;
    branches+=rec.stats.branches;hits+=rec.stats.hits;lookups+=rec.stats.lookups;
    if('row' in rec) {
      done++;
      changed+=Number(rec.row.changed>=0);
      switches+=Number(rec.row.menu.some(cmd=>cmd.includes('switch ')));
      const stage=rec.row.stage;
      stages[stage]=(stages[stage]??0)+1;
    } else reasons[rec.reason]=(reasons[rec.reason]??0)+1;
  }
}
try {
  for(const part of readdirSync(join(dir,'parts')).filter(f=>f.endsWith('.json')).sort()) {
    const file=join(dir,'parts',part);
    const old=read(file);
    if(!old.rows.length||old.offset!==attempted)throw Error('Invalid collection part');
    account(old.rows);
    priorSeconds=old.progress.seconds;
    parts.push({file:part,hash:hash(file)});
  }
  status(dir,id,phase,done,count,summary());
  const scorers=legacyScorers(python,['T3','B','G37']);
  await withService(new URL('./rollout.ts',import.meta.url),priors.opponentSets,n,scorers,async(submit,metrics)=>{
    while(done<count&&attempted<pairs.length&&!existsSync(join(dir,'STOP'))) {
      const offset=attempted;
      const tasks=pairs.slice(offset,offset+Math.min(partSize,count-done)).map(pair=>({
        pair,pilot,split,repeats,adaptive,check:pilot||split==='validation'||randomAt(pair.seed,1,19915)<1/16?check:0,
      }));
      const rows=await submit<Task,Collected>(tasks);
      account(rows);
      const part=String(offset).padStart(7,'0')+'.json';
      const file=join(dir,'parts',part);
      if(existsSync(file))throw Error('Overlapping block');
      save(file,{offset,rows,progress:summary()});
      parts.push({file:part,hash:hash(file)});
      save(join(dir,'checkpoint.json'),{...summary(),last:parts.at(-1),metrics:metrics()});
      status(dir,id,phase,done,count,summary());
      if (done===count||attempted%256===0||count<=256)console.log(JSON.stringify(summary()));
    }
  });
  verify();
  if(done===count) {
    save(join(dir,'complete.json'),{...summary(),manifest:hash(join(dir,'manifest.json')),parts});
    status(dir,id,'Insamling klar',done,count,{...summary(),finished:true});
  }else if(existsSync(join(dir,'STOP')))status(dir,id,'Pausad',done,count,{...summary(),paused:true});
  else throw Error('Schedule exhausted');
} catch(error) {
  status(dir,id,'Avbruten · kontrollera logg',done,count,{...summary(),failed:true});
  throw error;
} finally {
  rmSync(lock);
}
