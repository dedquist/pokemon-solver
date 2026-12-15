/** Standalone local CTS policy, no network listener. Read NDJSON on stdin.
 * Launch: bun run tools/cts2/advise.ts <python> <completed arena> <arm number>
 * Arm numbers start at 0. Only independently parameterised models with their
 * own preview network may be run here. Every source model is hash checked.
 */
import { createInterface } from 'node:readline';
import { randomInt } from 'node:crypto';
import { join } from 'node:path';
import type { Player } from '../../src/choices';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import { hash,read,runPath } from './io';
import { AdviceSession,type Decision,type Answer,type Profile } from './advice';
import { indexCatalog } from './features';
import { view,tryChoice } from './menu';
import { make,advance,seats } from './policy';
import { readSplit } from './schedule';
import { validConfig } from './search';
import type { Test } from './arena';

export function loadProfile(id:string,index:number){
  const dir=runPath(id),manifest=join(dir,'manifest.json');
  const end=read(join(dir,'complete.json')),run=read(manifest);
  const c:Test=run.config;
  if(hash(manifest)!==end.manifest||run.sheets!=='CTS'||run.limit!==3000||c.teach||c.id!==id||
     run.format!=='gen9championsvgc2026regmd'||end.attempted!==c.count||end.complete<=0||
     !Number.isInteger(index)||index<0||index>=c.arms.length)throw Error('Missing completed CTS arena');
  const s=c.arms[index];
  const key=s.bring?.name??'P2',backup=s.bring??c.previewer;
  const preview=run.frozen[key],model=run.frozen[s.name];
  if(s.kind!=='context'||s.preview!=='P2'||model?.kind!=='context'||preview?.kind!=='preview'||
     !s.hash||s.hash!==model.hash||hash(model.path)!==s.hash||!backup||
     backup.hash!==preview.hash||hash(preview.path)!==preview.hash||s.search&&!validConfig(s.search))
    throw Error('Expected independent, verified policy and preview checkpoints');
  for(const file of ['public.ts','features.ts','preview_features.ts','network.py','pool_score.py','preview_policy.py',
             ...(s.damage?['physics.ts']:[]),...(s.search?['matrix.ts','search.ts','world.ts','guided.ts']:[])]){
    const path='tools/cts2/'+file;
    if(hash(path)!==run.source.hashes[path])throw Error('Policy source has changed: '+path);
  }
  const profile:Profile={name:s.name,preview:key,history:s.history??24,temperature:s.temp,
    previewTemp:s.previewTemp??1,guard:c.guard,damage:s.damage,search:s.search,champions:s.champions,benchUpdates:s.benchUpdates};
  return {profile,manifest,model:s.hash,preview:preview.hash};
}

async function start(){
  const [python,id,num='0',mode,device='cuda']=Bun.argv.slice(2);
  if(!['cpu','cuda'].includes(device)||!['--check','--serve',undefined].includes(mode))throw Error('Invalid runner mode');
  const portable=id==='player';
  const settings=portable?read('player/player.json'):loadProfile(id,Number(num));
  if(portable){
    if(mode!=='--serve')throw Error('Use --serve for the portable player');
    settings.manifest='player/player.json';
    for(const entry of Object.values(settings.frozen) as {path:string;hash:string}[]){
      if(hash(entry.path)!==entry.hash)throw Error('Damaged player file');
    }
  }
  const catalog=await loadSmogonPriors();
  if(!catalog&&!portable)throw Error('Missing local public catalog');
  const pool=read(settings.manifest);
  if(pool.config?.roundSize){
    const keys=[settings.profile.name,settings.profile.preview];
    const path=join(runPath(id),'serve-'+Number(num)+'.json');
    const frozen=Object.fromEntries(keys.map(k=>[k,pool.frozen[k]]));
    await Bun.write(path,JSON.stringify({frozen}));
    settings.manifest=path;
  }
  const scorer=new Scorer(python,settings.manifest,device,'1','./cts2/pool_score.py',96);
  const session=new AdviceSession(settings.profile,(network,position)=>scorer.evaluate({network,position} as any),
    indexCatalog(catalog?.opponentSets??[]));
  const output=(msg:unknown)=>console.log(JSON.stringify(msg));
  const warm=portable?[]:readSplit('S2-smoke','dev');
  const active=new Set<Promise<void>>();
  const serve=(q:Decision)=>session.decide(q,randomInt(0,4294967296),output).then(delivered=>{
    if(!delivered)output({status:'expired',room:q.room,side:q.side,requestId:q.requestId});
  });
  const control=(q:{op:string;room:string;side:Player;requestId:number})=>{
    if(!['p1','p2'].includes(q.side)||!Number.isSafeInteger(q.requestId)||!q.room)
      throw Error('Invalid control message');
    if(q.op==='cancel')session.cancel(q.room,q.side,q.requestId);
    else if(q.op==='close')session.close(q.room,q.side);
    else throw Error('Invalid control operation');
    output({status:q.op,room:q.room,side:q.side,requestId:q.requestId});
  };
  try{
    // Load both networks before starting the decision clock. Warm-up is
    // synthetic, never uses a reserved match and never enters a score.
    if(!portable){
    const demo=make(warm[0]);
    const v=view(demo,'p1');
    const {previewPosition}=await import('./preview_features');
    const {buildFeatures}=await import('./features');
    const {clientView}=await import('./requests');
    const {withRanges}=await import('./physics');
    await session.ask(settings.profile.preview,previewPosition(v));
    if(advance(demo,[['p1','team 1234'],['p2','team 1234']]))throw Error('Warm-up failed');
    const first=view(demo,'p1');
    const input=buildFeatures(first,clientView(first),session.catalog,settings.profile.history,settings.profile.champions,settings.profile.benchUpdates).input;
    await session.ask(settings.profile.name,settings.profile.damage?withRanges(input):input);
    }
    output({status:'ready',id,profile:settings.profile,model:settings.model,preview:settings.preview});
    if(mode==='--check'){
      const modes:Record<string,number>={};
      const clocks:number[]=[];
      const quick:number[]=[];
      let changed=0,stale=0,complete=0;
      for(const pair of warm.slice(1,5)){
        const room='local-'+pair.id;
        const b=make(pair);
        const teams:Partial<Record<Player,string>>={};
        const old:Partial<Record<Player,Answer>>={};
        for(let i=1;i<=200&&!b.ended;i++){
          const moves:[Player,string][]=[];
          for(const [j,seat] of seats.entries()){
            if(!b[seat].requestState)continue;
            const q:Decision={...view(b,seat),requestId:i,turn:b.turn,room,team:teams[seat]};
            const output:Answer[]=[];
            const valid=await session.decide(q,i*7+j,x=>output.push(x));
            const ans=output.at(-1);
            if(!valid||!ans||ans.stage!=='final'||!session.valid(ans)||tryChoice(b[seat],ans.command))
              throw Error('Did not return an executable command');
            if(old[seat]&&session.valid(old[seat]!))throw Error('Accepted stale advice');
            if(old[seat])stale++;
            if(output.length>1)quick.push(output[0].ms);
            if(b[seat].requestState==='teampreview')teams[seat]=ans.command;
            old[seat]=ans;clocks.push(ans.ms);
            modes[ans.mode]=(modes[ans.mode]??0)+1;
            changed+=Number(ans.command!==ans.first);
            moves.push([seat,ans.command]);
          }
          if(advance(b,moves))throw Error('Simulator refused confirmed choice');
        }
        if(!b.ended)throw Error('Incomplete functional match');
        complete++;
        for(const seat of seats){
          session.close(room,seat);
          if(session.valid(old[seat]!))throw Error('Still open');
        }
      }
      const timing=(samples:number[])=>samples.length?{n:samples.length,
        p95:samples.sort((a,b)=>a-b)[Math.ceil(samples.length*.95)-1],max:Math.max(...samples)}:{n:0};
      output({status:'verified',complete,timing:timing(clocks),quick:timing(quick),changed,modes,stale});
    }else{
      const lines=createInterface({input:process.stdin,crlfDelay:Infinity});
      for await (const line of lines){
        if(!line)continue;
        try{
          if(line.length>4_000_000)throw Error('Input exceeds limit');
          const q=JSON.parse(line);
          if(q.op){control(q);continue;}
          if(active.size>=32)throw Error('Too many concurrent requests');
          const job=serve(q).catch(error=>output({status:'rejected',reason:String(error)}));
          active.add(job);
          void job.finally(()=>active.delete(job));
        }catch(error){output({status:'rejected',reason:String(error)})}
      }
      await Promise.all(active);
    }
  }finally{await scorer.close()}
}
if(import.meta.main)await start();
