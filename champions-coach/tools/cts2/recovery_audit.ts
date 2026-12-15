/** Measure reconstruction from the actor's public prefixes on sealed source games.
 * No request from the other player, actual hidden roster or future event is
 * passed into features, inference, hypothesis selection or matching.
 */
import {existsSync,mkdirSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {loadSmogonPriors} from '../../src/smogon-priors';
import {make,advance} from './policy';
import {view,uncertainRequest} from './menu';
import {clientView} from './requests';
import {buildFeatures,indexCatalog} from './features';
import {readSplit} from './schedule';
import {recoverOwn,worlds,type OwnState} from './world';
import {runPath,hash,verify,read,save,seal,snapshot,commonFiles,status} from './io';
import type {Played} from './arena-worker';

const [id,job,from='0',num='96',when='1,2,4,7',mode='strict']=Bun.argv.slice(2);
const turns=when.split(',').map(Number);
const start=Number(from),count=Number(num);
const out=runPath(id),source=runPath(job);
verify();
const end=read(join(source,'complete.json')),parent=read(join(source,'manifest.json'));
const c=parent.config;
if(!c.teach||!(['train','replica','teacher'].includes(c.split)||/^train[0-9]{2}$/.test(c.split))||hash(join(source,'manifest.json'))!==end.manifest||
  ![start,count,...turns].every(v=>Number.isSafeInteger(v)&&v>=0)||start+count>c.count||!count||!['strict','guided','spread'].includes(mode))
  throw Error('Expected training traces');
const schedule=readSplit(c.plan,c.split).slice(c.offset+start,c.offset+start+count);
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing local priors');
const catalog=indexCatalog(priors.opponentSets);
mkdirSync(out,{recursive:true});
const files=['policy.ts','menu.ts','public.ts','features.ts','world.ts','guided.ts','recovery_audit.ts','requests.ts','schedule.ts'];
const strategy={requested:3,attempts:48,later:true,guided:mode!=='strict',spread:mode==='spread'};
seal(out,{job,source:hash(join(source,'complete.json')),start,count,turns,mode,strategy,
  files:snapshot(out,[...commonFiles,...files.map(f=>'tools/cts2/'+f)]),
  protocol:hash('../champions-showdown-local/extension/protocol.mjs'),history:hash('../champions-showdown-local/observed-turns.ts')});
const lock=join(out,'running.pid');
if(existsSync(join(out,'complete.json')))throw Error('Audit already finished');
writeFileSync(lock,String(process.pid),{flag:'wx'});
type Result={turn:number;valid:number;attempts:number;excluded:Record<string,number>;elapsed:number;events:number;id:string};
const records:Result[]=[];
const rejected:Record<string,number>={};
const diagnostic:Record<string,number>={};
let done=0,short=0;
function skip(k:string){rejected[k]=(rejected[k]??0)+1}
const begin=performance.now();
function stats(t:number) {
  const rows=records.filter(r=>r.turn===t);
  const excludes:Record<string,number>={};
  for(const r of rows)for(const [k,n] of Object.entries(r.excluded))excludes[k]=(excludes[k]??0)+n;
  const times=rows.map(r=>r.elapsed).sort((a,b)=>a-b);
  return {turn:t,count:rows.length,enough:rows.filter(r=>r.valid>=2).length,found:rows.reduce((s,r)=>s+r.valid,0),
    p95:times[Math.max(0,Math.ceil(times.length*.95)-1)],max:times.at(-1),excludes};
}
try{
  let batch=-1,rows:Played[]=[];
  for(const [j,pair] of schedule.entries()){
    if(existsSync(join(out,'STOP')))break;
    const k=start+j,b=Math.floor(k/parent.block);
    if(b!==batch){
      batch=b;
      const p=end.parts[b],f=join(source,'parts',p.file);
      if(hash(f)!==p.hash)throw Error('Wrong source hash');
      rows=read(f).rows;
    }
    const row=rows[k%parent.block];
    if(row.id!==pair.id||row.seed!==pair.seed)throw Error('Mismatch');
    const g=row.games[0][0],t=g.teacher;
    done++;
    if(!t||g.score===null){skip('source');continue}
    const battle=make(pair);
    const side=t.side;
    const preview=structuredClone(view(battle,side).request);
    const command=t.trace[0].find(([s])=>s===side)?.[1];
    if(!command)throw Error('No preview');
    if(preview.side.pokemon.some(m=>m.moves.length<4))short++;
    let memory:OwnState;
    try{memory={roster:recoverOwn(preview),command}}catch{skip('own');continue}
    for(const action of t.trace){
      if(battle.turn>Math.max(...turns))break;
      if(turns.includes(battle.turn)&&battle[side].requestState==='move'){
        const v=structuredClone(view(battle,side));
        if(uncertainRequest(v.request))skip('uncertain');
        else{
          const pos=buildFeatures(v,clientView(v),catalog,24,true);
          const input=Bun.CryptoHasher.hash('sha256',pos.input.tokens,'hex');
          const startTime=performance.now();
          const res=await worlds(v,memory,pos,catalog,{...strategy,seed:parseInt(input.slice(0,8),16),deadline:startTime+200,diagnostic});
          records.push({turn:battle.turn,valid:res.result.length,attempts:res.attempts,excluded:res.excluded,
            elapsed:performance.now()-startTime,events:v.log.length,id:input});
        }
      }
      if(advance(battle,action))throw Error('Rejected recorded action');
    }
    if(done%8===0){
      save(join(out,'checkpoint.json'),{done,rejected,short,metrics:turns.map(stats),records});
      status(out,id,'Kontrollerar offentliga matchlägen',done,count,{unit:'matcher',seconds:(performance.now()-begin)/1000});
    }
  }
  const metrics=turns.map(stats);
  if(done===count){
    save(join(out,'complete.json'),{done,rejected,short,metrics,records,diagnostic,manifest:hash(join(out,'manifest.json'))});
    console.log(JSON.stringify({done,rejected,short,metrics}));
  }
  status(out,id,done===count?'Matchlägen granskade':'Pausad',done,count,{unit:'matcher',
    seconds:(performance.now()-begin)/1000,finished:done===count,paused:done!==count});
}finally{rmSync(lock)}
