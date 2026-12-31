import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync,copyFileSync } from 'node:fs';
import { dirname,join,resolve } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import type { Task, Policy, Played } from './arena-worker';
import { commonFiles, hash, models, read, runPath, save, seal, snapshot, status, verify, type Frozen } from './io';
import { withService } from './service';
import { readSplit, type Pair } from './schedule';
import { validConfig } from './search';
import { verifyContract } from './contract';

type Spec=Policy & {file?:string; hash?:string};
export type Test={id:string;plan:string;split:string;offset:number;count:number;arms:Spec[];opponent:Spec;
  purpose:string;roundSize?:number;teach?:boolean;actorOnly?:boolean;primary?:[number,number];workers?:number;prefix?:string;client?:boolean;pooled?:boolean;
  legDraws?:boolean;displayAlso?:[number,number][];multiplicity?:number;contract?:string;
  retry?:boolean;both?:boolean;previewer?:{hash:string;file:string};lanes?:number;parallelLegs?:boolean;projection?:boolean;guard?:boolean};
const [python,configFile]=Bun.argv.slice(2);
const config:Test=read(configFile);
const contract=verifyContract(config,python);
const {id,plan,split,count,offset,arms,opponent,teach}=config;
const workers=config.workers??16;
const round=config.roundSize;
if(round!==undefined&&(teach||!Number.isSafeInteger(round)||round<1||arms.length%2||count!==round*(arms.length-1)
  ||new Set(arms.map(a=>a.name)).size!==arms.length))throw Error('Invalid round robin');
const lanes=config.lanes??1;
const shard=/^train[0-9]{2}$/.test(split);
const distill=arms.some(a=>a.search?.distill);
if(opponent.search?.distill||distill&&(!shard||teach||arms.length!==1||!config.projection||
    arms[0].search?.choice!=='mixed'||arms[0].name!==opponent.name||
    ![arms[0],opponent].every(a=>a.kind==='context'&&a.damage&&a.champions&&a.benchUpdates)))
  throw Error('Expected CTS self-play training shard');
if(shard){
  const idx=read(join(runPath(plan),'schedule-index.json'));
  if((!teach&&!distill)||!idx.verified||idx.splits[split]?.tag!=='train'||idx.parent?.schedule!==hash(join(runPath(idx.parent.name),'schedule-index.json')))
    throw Error('Expected verified extra training shard');
}
if(config.actorOnly&&(!teach||!shard||config.both||!config.projection||!config.guard||arms.length!==1||
  arms[0].temp!==1||[...arms,opponent].some(s=>s.kind!=='context'||s.search||s.joint||s.preview!=='P2'||
  !s.champions||!s.damage||!s.benchUpdates)))throw Error('Invalid independent response experiment');
if(config.both&&(!teach||!config.projection||[...arms,opponent].some(s=>s.search||s.joint||
  !['context','open'].includes(s.kind)||s.kind==='open'&&![0,1].includes(s.temp))))throw Error('Invalid two-seat collection');
if(!Number.isSafeInteger(lanes)||lanes<1||lanes>8||workers*lanes*(config.parallelLegs?2:1)>112)
  throw Error('Too many concurrent games');
if(!Number.isInteger(count)||count<=0||!Number.isInteger(offset)||offset<0||
   !Number.isInteger(workers)||workers<1||workers>32||!arms.length||
   (config.guard&&!config.pooled)||(config.projection&&!config.client)||(config.retry&&(!config.client||teach))||
   (teach&&(arms.length!==1||!['open','context'].includes(arms[0].kind)||arms[0].search||arms[0].joint||
      !shard&&!['teacher','validation','calibration','train','replica'].includes(split))))throw Error('Invalid run parameters');
if(!teach&&['teacher','train','replica','calibration','validation'].includes(split))throw Error('Training split not an arena');
verify();
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing local priors');
const dir=runPath(id);
const file=join(runPath(plan),split+'.json');
const schedule=(existsSync(join(runPath(plan),'schedule-index.json'))?readSplit(plan,split):read(file)) as Pair[];
if(count+offset>schedule.length||new Set(schedule.map(p=>p.seed)).size!==schedule.length)throw Error('Invalid schedule');
const frozen:Record<string,{path:string;hash:string;kind:string}>={};
function register(s:Spec) {
  if(s.name==='Nolelle4'&&(s.kind!=='legacy'||!s.legacyClient||s.preview!=='B'||
     s.hash!=='a90cf6234cbf87e2f2d4ad88b9afc4c5b3256f94bd77d48ef21191fa13478344'))throw Error('Unexpected BC reference');
  if(s.benchUpdates&&(!s.champions||s.kind!=='context'))throw Error('Live bench updates require a compatible standalone policy');
  if(s.legacyClient&&(!config.projection||s.kind!=='legacy'||!['B','G37'].includes(s.preview)))
    throw Error('Legacy client requires an own preview and a public menu');
  if(s.damage&&s.kind!=='context'&&s.kind!=='residual')throw Error('Unsupported damage features');
  if(s.search&&(s.kind!=='context'||!validConfig(s.search)))throw Error('Search requires an independent CTS policy');
  if(!/^[a-zA-Z0-9_-]+$/.test(s.name)||!(s.temp>=0&&s.temp<=4)||!['legacy','context','open','residual'].includes(s.kind)||
      (s.joint&&s.kind!=='open')||!['B','Open','P2','G37'].includes(s.preview)||s.name==='P2'||
      (s.bring&&s.preview!=='P2')||(s.previewTemp!==undefined&&!(s.previewTemp>=0&&s.previewTemp<=4)))throw Error('Invalid policy config');
  const fixed=models[s.name as Frozen];
  const path=fixed?.[0]??resolve(s.file!), expected=fixed?.[1]??s.hash;
  if(!expected||hash(path)!==expected)throw Error('Wrong model '+s.name);
  if(s.name==='Reply'){
    if(teach||s!==opponent||s.kind!=='open'||s.preview!=='P2'||s.joint||!config.projection)
      throw Error('Held-out reply checkpoint is only an opponent with separate P2 bring');
  }else if(s.kind==='open'&&expected!==models.Open[1])throw Error('Wrong Open version');
  if(s.kind==='context'||s.kind==='residual'){
    const meta=read(join(dirname(path),'complete.json'));
    if(meta.hash!==expected||!!meta.correction!==(s.kind==='residual')||
       meta.correction&&meta.base!==models.Open[1])throw Error('Mismatched model type');
    const cfg=read(join(dirname(path),'manifest.json'));
    if(cfg.config?.history&&cfg.config.history!==(s.history??24))throw Error('Mismatched history');
  }
  if(frozen[s.name]&&(frozen[s.name].hash!==expected||frozen[s.name].kind!==s.kind))throw Error('Ambiguous model name');
  frozen[s.name]={path,hash:expected,kind:s.name==='Nolelle4'?'bc':s.kind};
}
for(const s of [...arms,opponent]) {
  register(s);
  if(s.kind==='residual')register({name:'Open',kind:'open',temp:1,preview:'Open'});
  if(s.preview==='P2'){
    const m=s.bring??config.previewer;
    const key=s.bring?.name??'P2';
    if(!/^P[a-zA-Z0-9_-]+$/.test(key)||key===s.name)throw Error('Invalid bring key');
    if(!m||hash(m.file)!==m.hash)throw Error('Missing or changed preview model');
    const completed=read(join(dirname(m.file),'complete.json'));
    if(completed.hash!==m.hash||completed.version!=='regmd-cts-bring/1')throw Error('Wrong preview model');
    if(frozen[key]&&(frozen[key].hash!==m.hash||frozen[key].kind!=='preview'))throw Error('Ambiguous preview name');
    frozen[key]={path:resolve(m.file),hash:m.hash,kind:'preview'};
  }else register({name:s.preview,kind:s.preview==='Open'?'open':'legacy',temp:1,preview:s.preview});
}
if(teach&&!config.actorOnly)register({name:'Open',kind:'open',temp:1,preview:'Open'});
const limit=3000;
const block=lanes===1?(teach?48:32):workers*lanes*2;
mkdirSync(join(dir,'parts'),{recursive:true});
if(existsSync(join(dir,'complete.json')))throw Error('Already complete');
const files=[...commonFiles,...['schedule.ts','service.ts','score.py','policy.ts','menu.ts','public.ts','features.ts','network.py',
  'open_score.py','arena-worker.ts','arena.ts','world.ts','guided.ts','matrix.ts','search.ts','arena_report.py','results.py','pool_score.py',
  'client.ts','requests.ts','preview_features.ts','preview_policy.py','physics.ts','legacy-client.ts','contract.ts'].map(f=>'tools/cts2/'+f)];
const history:Record<string,string>={};
if([...arms,opponent].some(s=>s.search))for(const path of ['observed-turns.ts','extension/protocol.mjs']){
  const src=join('../champions-showdown-local',path),dest=join(dir,'source/observations',path);
  mkdirSync(dirname(dest),{recursive:true});
  if(!existsSync(dest))copyFileSync(src,dest);
  if(hash(src)!==hash(dest))throw Error('Changed observation machinery');
  history[path]=hash(dest);
}
const bundle='runs/openvgc-v030/openVGCengine/trainer/vgc_trainer/';
const external=Object.fromEntries(['model','canonical','formats','preview','bring_value','showdown/agent','showdown/sheets','showdown/tracker','showdown/requests']
  .map(mod=>[mod,hash(bundle+mod+'.py')]));
const manifest={config,contract,limit,block,frozen,format:'gen9championsvgc2026regmd',sheets:'CTS',schedule:hash(file),
  external,history,source:snapshot(dir,files),resampling:'complete common mirrored pairs',analysisSeed:323579,
  guarantee:'No optional stopping. Retain every attempted leg, including rejections.'};
seal(dir,manifest);
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
const parts:{file:string;hash:string}[]=[];
let attempted=0,complete=0,priorSeconds=0,decisions=0,teachers=0,mapped=0;
const rejected:Record<string,number>={};
let start=performance.now();
function apply(data:Played[]){
  for(const item of data){
    const pair=schedule[offset+attempted];
    if(item.id!==pair.id||item.seed!==pair.seed||item.games.length!==(round?arms.length/2:arms.length)||
       item.games.some(g=>g.length!==(teach?1:2)))throw Error('Schedule mismatch');
    attempted++;
    const games=item.games.flat();
    if(games.every(g=>g.score!==null))complete++;
    for(const g of games){
      if(g.reason)rejected[g.reason]=(rejected[g.reason]??0)+1;
      decisions+=g.measures[0].length+g.measures[1].length;
      if(g.teacher){
        const all=[...g.teacher.rows,...(g.teacher.other?.rows??[])];
        teachers+=all.length;
        mapped+=all.filter(r=>r.mapped).length;
      }
    }
  }
}
function summary(){return {attempted,complete,rejected,decisions,teachers,mapped,seconds:priorSeconds+(performance.now()-start)/1000};}
const unit=teach?'källmatcher':'spegelpar';
const phase=round?'CTS · alla mot alla':config.actorOnly?'Eget spel · CTS':teach?'Lärarfördelningar · CTS':'Matchprov · '+opponent.name;
function report(label=phase,extras={}) {
  const values=summary();
  const metrics=teach?[['Kompletta matcher',complete],['Dragfördelningar',teachers],['Mappade val',mapped],['Bortfall',attempted-complete]]:
    [['Kompletta par',complete],['Bortfall',attempted-complete],['Beslut',decisions],['Varianter',arms.length]];
  status(dir,id,label,attempted,count,{unit,...values,metrics,preview:'CTS · '+config.purpose,...extras});
}
try{
  for(const part of readdirSync(join(dir,'parts')).filter(f=>f.endsWith('.json')).sort()) {
    const path=join(dir,'parts',part);
    const old=read(path);
    if(old.offset!==attempted||!old.rows.length)throw Error('Missing or duplicate part');
    apply(old.rows);
    parts.push({file:part,hash:hash(path)});
    priorSeconds=old.progress.seconds;
  }
  report('Förbereder modeller');
  const scorers=new Map<string,Scorer>();
  const poolManifest=join(dir,frozen.Nolelle4?'pool.json':'manifest.json');
  if(frozen.Nolelle4)save(poolManifest,{frozen:Object.fromEntries(Object.entries(frozen).filter(([n])=>n!=='Nolelle4'))});
  const grouped=config.pooled?new Scorer(python,poolManifest,'cuda','1','./cts2/pool_score.py',96):null;
  let closed=false;
  for(const [name,s] of Object.entries(frozen)) {
    if(name==='Nolelle4'){
      scorers.set(name,new Scorer(python,s.path,'cpu','1','./score-nolelle.py',64));
      continue;
    }
    if(grouped&&s.kind!=='open'){
      const proxy={evaluate:(position:unknown)=>grouped.evaluate({network:name,position} as any),
        close:async()=>{if(!closed){closed=true;await grouped.close()}}};
      scorers.set(name,proxy as Scorer);
      continue;
    }
    const script=s.kind==='open'?'open_score.py':s.kind==='legacy'?'score.py':s.kind==='preview'?'preview_policy.py':'network.py';
    scorers.set(name,new Scorer(python,s.path,'cuda','1','./cts2/'+script,64));
  }
  await withService(new URL('./arena-worker.ts',import.meta.url),priors.opponentSets,workers,scorers,async(submit,metrics)=>{
    const task=(pair:Pair):Task=>({pair,arms,opponent,limit,single:!!teach,teach,both:config.both,actorOnly:config.actorOnly,client:config.client,retry:config.retry,
      parallelLegs:config.parallelLegs,projection:config.projection,guard:config.guard,legDraws:config.legDraws});
    async function run(rows:Task[]) {
      const batches:Task[][]=[];
      for(let i=0;i<rows.length;i+=lanes)batches.push(rows.slice(i,i+lanes));
      return (await submit<Task[],Played[]>(batches)).flat();
    }
    const warm=readSplit('S2-smoke','dev').slice(0,2);
    const primed=await run(warm.map(p=>({...task(p),warm:true,single:true})));
    if(!primed.some(item=>item.games.every(g=>g[0].score!==null)))throw Error('No common warmup match');
    while(attempted<count&&!existsSync(join(dir,'STOP'))&&!existsSync(join(dir,'PAUSE'))&&!existsSync(join('runs','training-queue','PAUSE'))){
      const offsetInRun=attempted;
      const batch=schedule.slice(offset+attempted,offset+Math.min(attempted+block,count));
      const rows=await run(batch.map((p,i)=>({...task(p),cycle:round?Math.floor((attempted+i)/round):undefined})));
      apply(rows);
      const part=String(offsetInRun).padStart(7,'0')+'.json';
      const path=join(dir,'parts',part);
      if(existsSync(path))throw Error('Existing part');
      save(path,{offset:offsetInRun,rows,progress:summary()});
      parts.push({file:part,hash:hash(path)});
      save(join(dir,'checkpoint.json'),{...summary(),last:parts.at(-1),metrics:metrics()});
      report();
      if(attempted%384===0||count<=96)console.log(JSON.stringify(summary()));
      if(attempted>=64&&complete<attempted*.5)throw Error('Technical failure rate above 50%');
    }
  });
  verify();
  for(const s of Object.values(frozen))if(hash(s.path)!==s.hash)throw Error('Model changed');
  if(attempted===count) {
    save(join(dir,'complete.json'),{...summary(),manifest:hash(join(dir,'manifest.json')),parts});
    console.log(JSON.stringify(summary()));
    report(config.actorOnly?'Egna spelförlopp klara':teach?'Lärardata klara':'Matchserien klar',{finished:true});
  }else report('Pausad',{paused:true});
}catch(error){
  report('Avbruten · kontrollera logg',{failed:true});
  throw error;
}finally{rmSync(lock);}
