import { existsSync,mkdirSync,rmSync,writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import { commonFiles,hash,read,runPath,save,seal,snapshot,status,verify,models } from './io';
import { readSplit } from './schedule';
import { withService } from './service';
import { randomAt } from './policy';
import type { Trial,TrialResult } from './trials-worker';

export type Spec={id:string;data:string;own:string;rivals:string[];count:number;offset:number;workers:number;
  repeats:number;extra:number;check:number;auditRate:number;mode:'pilot'|'train'|'validation'};
const [python,file]=Bun.argv.slice(2);
const config:Spec=read(file);
const {id,data,own,rivals,count,offset,workers,repeats,extra,check,auditRate,mode}=config;
if(![count,offset,workers,repeats,extra,check].every(n=>Number.isSafeInteger(n)&&n>=0)||
    !workers||workers>24||!count||!repeats||!(auditRate>=0&&auditRate<=1)||!rivals.length||
    new Set(rivals).size!==rivals.length||!['train','pilot','validation'].includes(mode))throw Error('Invalid experiment');
verify();
const origin=runPath(data);
const dir=runPath(id);
mkdirSync(join(dir,'parts'),{recursive:true});
if(existsSync(join(dir,'complete.json')))throw Error('Already complete');
const series=read(join(origin,'complete.json'));
const source=read(join(origin,'manifest.json'));
const spec=source.config;
const validation=mode==='validation';
if(!spec.teach||spec.arms[0].name!=='Open'||source.frozen.Open.hash!==models.Open[1]||spec.arms[0].temp!==1||
   !(validation?spec.split==='validation':['teacher','train','replica'].includes(spec.split))||
   series.manifest!==hash(join(origin,'manifest.json'))||offset+count>spec.count)throw Error('Teacher or schedule mismatch');
const schedule=readSplit(spec.plan,spec.split).slice(spec.offset+offset,spec.offset+offset+count);
if(source.schedule!==hash(join(runPath(spec.plan),spec.split+'.json'))||schedule.length!==count)throw Error('Missing source games');
const frozen:Record<string,{path:string;kind:string;hash:string}>={};
for(const name of new Set([own,...rivals])){
  const path=join(runPath(name),'model.pt');
  const meta=read(join(runPath(name),'complete.json'));
  if(meta.hash!==hash(path)||meta.correction||read(join(runPath(name),'manifest.json')).config.history!==24)throw Error('Bad parent');
  frozen[name]={path,kind:'context',hash:meta.hash};
}
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing catalog');
const scripts=['trials.ts','trials-worker.ts','menu.ts','client.ts','public.ts','features.ts','network.py','proposals.ts',
  'service.ts','pool_score.py','preview_policy.py','policy.ts','schedule.ts','score.py'];
const batch=Math.min(workers*2,24);
const version='cts-teacher-proposals/1';
seal(dir,{version,config,frozen,batch,source:hash(join(origin,'complete.json')),schedule:source.schedule,plan:spec.plan,
  split:spec.split,prior:models.Open[1],code:snapshot(dir,[...commonFiles,...scripts.map(f=>'tools/cts2/'+f)])});
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
let done=0,kept=0,audited=0,changed=0,branches=0,priorSeconds=0,queries=0,hits=0;
const rejected:Record<string,number>={},stages:Record<string,number>={};
const started=performance.now();
const parts:{file:string;hash:string}[]=[];
const summary=()=>({done,kept,audited,changed,branches,rejected,stages,queries,hits,seconds:priorSeconds+(performance.now()-started)/1000});
const report=(phase:string,opts={})=>status(dir,id,phase,done,count,{...summary(),unit:'källmatcher',preview:'CTS · '+own+' · spel till matchslut',
  metrics:[['Beslut',kept],['Spelade grenar',branches],['Nya förslag',changed],['Oberoende kontroll',audited]],...opts});
function apply(rows:TrialResult[]){
  for(const rec of rows){
    if(rec.seed!==schedule[done].seed||rec.id!==schedule[done].id)throw Error('Mismatched attempt');
    branches+=rec.stats.branches;queries+=rec.stats.queries;hits+=rec.stats.hits;
    if('decision' in rec){
      const d=rec.decision;
      stages[d.stage]=(stages[d.stage]??0)+1;
      changed+=Number(d.menus.indices.length>d.menus.control.length);
      audited+=Number(d.audit.length>0&&d.audit.every(r=>!r.scores.includes(null)));
      kept++;
    }else rejected[rec.reason]=(rejected[rec.reason]??0)+1;
    done++;
  }
}
let cached=-1,rows:any[]=[];
function task(pair:Trial['pair'],j:number):Trial{
  const k=offset+done+j;
  const group=Math.floor(k/source.block);
  if(group!==cached){
    const part=series.parts[group];
    const path=join(origin,'parts',part.file);
    if(hash(path)!==part.hash)throw Error('Changed teacher part');
    const data=read(path);
    if(data.offset!==group*source.block)throw Error('Missing part');
    rows=data.rows;cached=group;
  }
  const r=rows[k%source.block];
  if(r.seed!==pair.seed||r.id!==pair.id)throw Error('Wrong source ID');
  return {pair,row:r.games[0][0],own,rivals,repeats,extra,part:spec.split,
    check:randomAt(pair.seed,1,983475)<auditRate?check:0};
}
try{
  while(done<count){
    const file=String(done).padStart(7,'0')+'.json';
    const path=join(dir,'parts',file);
    if(!existsSync(path))break;
    const block=read(path);
    if(block.offset!==done||block.rows.length!==Math.min(count-done,batch))throw Error('Corrupt resume data');
    apply(block.rows);
    parts.push({file,hash:hash(path)});
    priorSeconds=block.progress.seconds;
  }
  report('Förbereder jämförelse av dragpar');
  const pool=new Scorer(python,join(dir,'manifest.json'),'cuda','1','./cts2/pool_score.py',128);
  let closed=false;
  const scorers=new Map(Object.keys(frozen).map(network=>[network,{
    evaluate:(position:unknown)=>pool.evaluate({network,position} as any),
    close:async()=>{if(!closed){closed=true;await pool.close();}}
  } as Scorer]));
  await withService(new URL('./trials-worker.ts',import.meta.url),priors.opponentSets,workers,scorers,async(submit,metrics)=>{
    while(done<count&&!existsSync(join(dir,'STOP'))){
      const start=done;
      const rows=await submit<Trial,TrialResult>(schedule.slice(start,start+Math.min(batch,count-start)).map(task));
      apply(rows);
      const file=String(start).padStart(7,'0')+'.json';
      const path=join(dir,'parts',file);
      if(existsSync(path))throw Error('Duplicate block');
      save(path,{offset:start,rows,progress:summary()});
      parts.push({file,hash:hash(path)});
      save(join(dir,'checkpoint.json'),{...summary(),last:parts.at(-1),metrics:metrics()});
      report('Spelar alternativa drag till matchslut');
      if(done===count||done%384===0)console.log(JSON.stringify(summary()));
      if(done>=48&&kept<done/2)throw Error('High rejection rate');
    }
  });
  verify();
  for(const s of Object.values(frozen))if(hash(s.path)!==s.hash)throw Error('Model changed');
  if(done===count){
    save(join(dir,'complete.json'),{...summary(),parts,manifest:hash(join(dir,'manifest.json'))});
    report('Alternativa drag jämförda',{finished:true});
  }else report('Pausad',{paused:true});
}catch(error){
  report('Avbruten · kontrollera logg',{failed:true});throw error;
}finally{rmSync(lock)}
