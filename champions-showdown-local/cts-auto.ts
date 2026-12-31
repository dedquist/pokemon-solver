import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import type { readObservation } from './extension/protocol.mjs';
import type { PolicyModel } from './model-catalog';

type Pick = { job:string; index:number; name:string; hash:string; preview:string; generation:number; previewName?:string };
type State = ReturnType<typeof readObservation>;
const read=(path:string)=>JSON.parse(readFileSync(path,'utf8'));
const digest=(path:string)=>Bun.CryptoHasher.hash('sha256',readFileSync(path),'hex');
const initial='8751d3d07d9c31c57ff0fef842d728da8687f149b13c7dc1ff4270979bdc2adc';
const p2='ecfdf0daf1bae94904d24b4727c1fd69061b32284a82ea334208395fe6bce48f';
const open='ae68af31a3de027c82a94df0f089fbee86fcb07ffbda131785aae507a7d22566';

// Follow a chain of direct, pre-registered comparisons, never raw scores across schedules.
export function champion(root:string):Pick|undefined {
  const dir=join(root,'runs/cts2');
  if(!existsSync(dir))return;
  let best:Pick|undefined;
  const locks=readdirSync(dir).filter(n=>/^Lock-S\d+$/.test(n)).sort((a,b)=>Number(a.slice(6))-Number(b.slice(6)));
  for(const name of locks){
    const generation=Number(name.slice(6));
    if(generation<27)continue;
    try{
      const path=join(dir,name);
      const lock=read(join(path,'lock.json')), audit=read(join(path,'audit.json')), proof=read(join(path,'evidence.json'));
      if(lock.name!==name||lock.sheets!=='CTS'||lock.limit!==3000||audit.series!==proof.contract||
         audit.series!==digest(join(path,'lock.json'))||audit.series!==read(join(path,'fingerprint.json')).sha256)continue;
      for(const job of Object.keys(lock.jobs)){
        if(!/^[\w-]+$/.test(job))continue;
        const {cfg:c,models}=lock.jobs[job], result=audit.jobs[job];
        if(!result||c.id!==job||c.count<1024||result.allComplete!==c.count||c.opponent.name!=='Open'||
           c.opponent.temp!==0||c.opponent.previewTemp!==0||models.Open!==open||models.P2!==p2||
           !c.projection||!c.client||!c.guard||!c.legDraws||!c.primary)continue;
        const run=join(dir,job), report=read(join(run,'report.json'));
        if(result.hash!==digest(join(run,'report.json'))||proof.results[job]['report.json']!==result.hash||
           proof.results[job]['manifest.json']!==digest(join(run,'manifest.json'))||
           proof.results[job]['complete.json']!==digest(join(run,'complete.json')))continue;
        const [i,j]=c.primary, arm=c.arms[i], other=c.arms[j];
        const diff=report.differences.find((d:any)=>d.primary&&d.indices[0]===i&&d.indices[1]===j);
        if(!diff||diff.estimate.complete!==c.count||!diff.estimate.ci||report.scores[i].candidate.late!==0||
           arm.kind!=='context'||arm.temp!==0||arm.preview!=='P2'||arm.previewTemp!==0||arm.search||arm.bring||
           !arm.champions||!arm.benchUpdates||!arm.damage||models[arm.name]!==arm.hash||!/^S\d+-[\w-]+$/.test(arm.name))continue;
        if(!best){
          if(job!=='S27-test-max'||arm.hash!==initial)continue;
        }else if(other.hash!==best.hash||other.search||other.temp!==0||other.preview!=='P2'||other.previewTemp!==0||
                 (c.multiplicity??1)!==1||!(diff.estimate.ci[0]>0))continue;
        if(digest(join(dir,arm.name,'model.pt'))!==arm.hash||digest(join(dir,'P2/model.pt'))!==p2)continue;
        best={job,index:i,name:arm.name,hash:arm.hash,preview:p2,generation};
      }
    }catch{ /* Ignore incomplete or changed local results. */ }
  }
  return best;
}

type Rank=Pick & {kind:string; score:number; elo:number; ci:number[]; gapCI:number[]};
function table(root:string){
  const file=join(root,'runs/cts2/Lock-Round01/ranking.json');
  if(!existsSync(file)||!existsSync(file+'.sha256')||digest(file)!==readFileSync(file+'.sha256','utf8').trim())return;
  const {series,completeHash}=read(file);
  if(series!==digest(join(root,'runs/cts2/Lock-Round01/lock.json'))||
     completeHash!==digest(join(root,'runs/cts2/Round01/complete.json')))return;
  const data=read(file) as {rows:Rank[];n:number;clear:boolean};
  const rows=data.rows.map(r=>({...r,preview:p2,generation:Number(/^S(\d+)/.exec(r.name)?.[1]??0)}));
  return {...data,rows};
}

// Guest Elo is anchored to the same frozen panel as the dashboard.
export function eloLeader(root:string){
  const panel=table(root);
  const first=panel?.rows.find(r=>r.kind==='context');
  if(!panel||!first)return;
  const dir=join(root,'runs/cts2');
  const anchor=digest(join(dir,'Lock-Round01/ranking.json'));
  let top={...first,n:panel.n,previewName:'P2',guest:false};
  const files=readdirSync(dir).sort();
  for(const job of files.filter(n=>/^Elo-[\w-]+$/.test(n))){
    try{
      const path=join(dir,job),file=join(path,'elo.json');
      if(!existsSync(file))continue;
      const g=read(file);
      if(g.anchor!==anchor||g.opponents!==panel.rows.length||job!=='Elo-'+g.name||
         !Number.isFinite(g.elo)||g.elo<=top.elo||g.n!==g.seeds*g.opponents||g.seeds<32||
         !Array.isArray(g.ci)||g.ci.length!==2||!g.ci.every(Number.isFinite))continue;
      const end=read(join(path,'complete.json')),manifest=join(path,'manifest.json');
      if(end.manifest!==digest(manifest)||end.complete!==g.seeds)continue;
      const m=read(manifest),a=m.config.opponent;
      if(m.sheets!=='CTS'||a.name!==g.name||a.hash!==g.hash||a.kind!=='context'||a.search||
         a.temp!==0||a.previewTemp!==0||a.preview!=='P2'||m.frozen[g.name]?.hash!==g.hash)continue;
      const preview=a.bring?.hash??p2,previewName=a.bring?.name??'P2';
      if(!/^[\w-]+$/.test(previewName)||digest(join(dir,g.name,'model.pt'))!==g.hash||
         digest(join(dir,previewName,'model.pt'))!==preview)continue;
      // The adviser loads a completed arena arm, whereas Elo measures the guest as opponent.
      for(const file of files.filter(n=>/^[\w-]+-config\.json$/.test(n)&&!n.startsWith('Elo-'))){
        const id=file.slice(0,-12),run=join(dir,id);
        if(!existsSync(join(run,'complete.json')))continue;
        const cfg=read(join(dir,file));
        const index=cfg.arms?.findIndex((r:any)=>r.name===a.name&&r.hash===a.hash&&
          (r.bring?.hash??p2)===preview&&(r.bring?.name??'P2')===previewName&&
          r.temp===a.temp&&r.previewTemp===a.previewTemp&&!r.search&&r.damage===a.damage&&
          r.champions===a.champions&&r.benchUpdates===a.benchUpdates);
        if(!(index>=0))continue;
        const source=join(run,'manifest.json');
        if(read(join(run,'complete.json')).manifest!==digest(source)||
           JSON.stringify(read(source).config.arms[index])!==JSON.stringify(cfg.arms[index]))continue;
        top={...top,name:g.name,job:id,index,hash:g.hash,preview,previewName,guest:true,
          elo:g.elo,score:g.score,n:g.n,ci:g.ci,generation:0};
        break;
      }
    }catch{continue}
  }
  return top;
}

function launch(root:string,python:string,pick:Pick){
  const child=Bun.spawn([process.execPath,'run','tools/cts2/advise.ts',python,pick.job,String(pick.index),'--serve',pick.job==='player'?'cpu':'cuda'],{
    cwd:root,stdin:'pipe',stdout:'pipe',stderr:'inherit',env:{...Bun.env,PYTHONUTF8:'1',PYTHONDONTWRITEBYTECODE:'1'}
  });
  const reader=child.stdout.getReader(),decoder=new TextDecoder();
  let buffer='';
  async function next(){
    while(!buffer.includes('\n')){
      const {done,value}=await reader.read();
      if(done)throw Error('CTS-rådgivaren avslutades');
      buffer+=decoder.decode(value,{stream:true});
    }
    const i=buffer.indexOf('\n'),line=buffer.slice(0,i);
    buffer=buffer.slice(i+1);
    return JSON.parse(line);
  }
  const send=async (q:object)=>{child.stdin.write(JSON.stringify(q)+'\n');await child.stdin.flush()};
  const ready=next().then(r=>{
    if(r.status!=='ready'||r.model!==pick.hash||r.preview!==pick.preview||r.profile.name!==pick.name)
      throw Error('Fel CTS-vikter');
  });
  return {pick,ready,stop:()=>child.kill(),async decide(s:State){
    await ready;
    const room=crypto.randomUUID(),side=s.side,requestId=s.cutoff.requestId;
    await send({room,side,requestId,turn:s.cutoff.turn,log:s.events,sheet:s.opponentSheet||undefined,
      request:{...s.request,teamPreview:s.request!.mode==='teampreview'}});
    const a=await next();
    if(a.room!==room||a.side!==side||a.turn!==s.cutoff.turn||a.requestId!==requestId||
       a.stage!=='final'||!a.command||!['preview','policy'].includes(a.mode))throw Error('Ogiltigt CTS-svar');
    await send({op:'close',room,side,requestId});
    if((await next()).status!=='close')throw Error('CTS-sessionen kunde inte stängas');
    return a.command as string;
  }};
}

export function autoCoach(run:string,python:string){
  const root=resolve(run,'../../..');
  if(!existsSync(join(root,'tools/cts2/advise.ts')))return;
  const packaged=Bun.env.CHAMPIONS_USE_PLAYER==='1'?read(join(root,'player/player.json')):undefined;
  let last=0,best:ReturnType<typeof eloLeader>,worker:ReturnType<typeof launch>|undefined;
  function models(_policies:PolicyModel[]){
    current();
    if(!best)return;
    const r=best;
    return [{id:'rank-'+r.name,label:r.name,generation:r.generation,rank:1,elo:r.elo,score:r.score,
      ci:r.ci,n:r.n,tied:true,clear:false,guest:r.guest}];
  }
  const rooms=new Map<string,{pick:Pick;time:number;turn:number;id:number;token:string}>();
  function current(){
    if(Date.now()-last>30000){best=packaged?{...packaged.rating,job:'player',index:0,preview:packaged.preview,
      previewName:packaged.profile.preview,generation:0,n:packaged.n,guest:!!packaged.rating.guest}:eloLeader(root);last=Date.now()}
    return best??champion(root);
  }
  let queue=Promise.resolve();
  function stop(){worker?.stop();worker=undefined}
  async function advise(s:State,signal:AbortSignal,selected?:string){
    const key=s.source.room+'/'+s.side+'/'+'auto',now=Date.now();
    for(const [k,v] of rooms)if(now-v.time>10800000)rooms.delete(k);
    const old=rooms.get(key),pick=old?.pick??current();
    if(!pick)return;
    const id=s.cutoff.requestId!,turn=s.cutoff.turn,token=crypto.randomUUID();
    if(old&&(turn<old.turn||id<old.id))throw Error('Föråldrad begäran');
    rooms.set(key,{pick,time:now,turn,id,token});
    const check=()=>{signal.throwIfAborted();if(rooms.get(key)?.token!==token)throw Error('Ersatt begäran')};
    const task=queue.then(async()=>{
      check();
      let timer:ReturnType<typeof setTimeout>|undefined;
      try{
        if(worker?.pick.hash!==pick.hash||worker.pick.preview!==pick.preview){stop();worker=launch(root,python,pick)}
        const protocol=await Promise.race([worker.decide(s),new Promise<never>((_,reject)=>{
          timer=setTimeout(()=>reject(Error('CTS timeout')),pick.job==='player'?45000:12000);
        })]);
        check();
        return {status:'complete',structuredPolicy:true,observedPolicy:true,cutoff:s.cutoff,
          phase:s.request!.mode,policyLabel:(selected?'Vald':'Auto')+' · '+pick.name+' · '+(pick.previewName??'P2')+' · '+(s.opponentSheet?'OTS':'CTS'),neuralGeneration:pick.generation,
          recommendation:{protocol,label:protocol}};
      }catch(e){stop();check();console.warn('CTS auto unavailable',String(e));return}
      finally{clearTimeout(timer)}
    });
    queue=task.then(()=>{},()=>{});
    return task;
  }
  if(packaged){
    worker=launch(root,python,current()!);
    worker.ready.catch(e=>{console.warn('CPU player initialization failed',e);stop()});
  }
  return {current,advise,models,stop};
}
