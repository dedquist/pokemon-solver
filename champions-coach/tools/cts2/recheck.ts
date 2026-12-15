/** Technical retry of originally rejected legs. Never write into a completed arena. */
import { existsSync,mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import type { Task, Played } from './arena-worker';
import { hash,read,runPath,save,verify,snapshot,commonFiles } from './io';
import { withService } from './service';
import { readSplit } from './schedule';

const [id,python,...sources]=Bun.argv.slice(2);
verify();
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing priors');
const dir=runPath(id);
if(existsSync(dir))throw Error('Diagnostic already exists');
const tests:{task:Task;source:string;failure:string;leg:number;index:number}[]=[];
const frozen:Record<string,{path:string;kind:string;hash:string}>={};
const original:Record<string,string>={};
for(const name of sources){
  const origin=runPath(name);
  const completed=read(join(origin,'complete.json'));
  if(completed.manifest!==hash(join(origin,'manifest.json')))throw Error('Wrong source');
  const spec=read(join(origin,'manifest.json'));
  original[name]=hash(join(origin,'complete.json'));
  const {plan,split,offset,arms,opponent,teach}=spec.config;
  if(!['dev','teacher','validation','train','replica'].includes(split))throw Error('Only development diagnostics');
  const schedule=readSplit(plan,split);
  for(const [key,item] of Object.entries(spec.frozen) as [string,typeof frozen[string]][]){
    if(hash(item.path)!==item.hash||frozen[key]&&frozen[key].hash!==item.hash)throw Error('Wrong weights');
    frozen[key]=item;
  }
  for(const part of completed.parts){
    const path=join(origin,'parts',part.file);
    if(hash(path)!==part.hash)throw Error('Wrong source hash');
    const data=read(path);
    for(const [i,row] of (data.rows as Played[]).entries()){
      const pair=schedule[offset+data.offset+i];
      if(pair.seed!==row.seed)throw Error('Wrong seed');
      for(const [index,games] of row.games.entries())for(const [leg,g] of games.entries()){
        if(!g.reason||!g.reason.startsWith('simulator-rejected:'))continue;
        tests.push({task:{pair,arms:[arms[index]],opponent,limit:3000,single:!!teach,client:true,retry:true},
                    source:name,failure:g.reason,leg,index});
      }
    }
  }
}
if(!tests.length)throw Error('No rejections');
mkdirSync(dir);
const files=['arena-worker.ts','menu.ts','public.ts','features.ts','open_score.py','pool_score.py','score.py','network.py',
  'service.ts','recheck.ts','client.ts','preview_features.ts','preview_policy.py','policy.ts','physics.ts'];
save(join(dir,'manifest.json'),{frozen,original,source:snapshot(dir,[...commonFiles,...files.map(f=>'tools/cts2/'+f)])});
const pool=new Scorer(python,join(dir,'manifest.json'),'cuda','1','./cts2/pool_score.py',96);
const scorers=new Map<string,Scorer>();
let closed=false;
for(const [label,s] of Object.entries(frozen)){
  if(s.kind==='open')scorers.set(label,new Scorer(python,s.path,'cuda','1','./cts2/open_score.py',96));
  else scorers.set(label,{evaluate:(position:unknown)=>pool.evaluate({network:label,position} as any),
    close:async()=>{if(!closed){closed=true;await pool.close()}}} as Scorer);
}
await withService(new URL('./arena-worker.ts',import.meta.url),priors.opponentSets,6,scorers,async(submit)=>{
  // Cases sharing a source pair cannot use the same tracker at the same time.
  const groups=new Map<number,typeof tests>();
  for(const t of tests){
    const group=groups.get(t.task.pair.seed)??[];
    group.push(t);groups.set(t.task.pair.seed,group);
  }
  const warm=readSplit('S2-smoke','dev')[0];
  await submit<Task,Played>([{...tests[0].task,pair:warm,warm:true}]);
  const records=[];
  while(groups.size){
    const batch=[...groups.values()].map(g=>g.shift()!);
    for(const [seed,g] of groups)if(!g.length)groups.delete(seed);
    const rows=await submit<Task,Played>(batch.map(b=>b.task));
    for(const [k,item] of batch.entries()){
      const g=rows[k].games[0][item.leg];
      const ms=g.measures.flat();
      records.push({source:item.source,leg:item.leg,index:item.index,seed:item.task.pair.seed,original:item.failure,
        refused:ms.flatMap(v=>v.refused??[]),recovered:ms.filter(v=>v.recovered).length,
        completed:g.score!==null,failure:g.reason,max:Math.max(...ms.map(v=>v.ms))});
    }
  }
  const outcome={attempted:records.length,completed:records.filter(r=>r.completed).length,
    recovered:records.filter(r=>r.recovered>0).length,max:Math.max(...records.map(v=>v.max))};
  save(join(dir,'complete.json'),{...outcome,records,manifest:hash(join(dir,'manifest.json'))});
  console.log(outcome);
});
verify();
