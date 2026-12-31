import {type Scorer} from './elite-league';
import type {Pair} from './cts2/schedule';
import {fileURLToPath} from 'node:url';
import {hash} from './cts2/io';
export const poolHash=hash(fileURLToPath(import.meta.url));
export type Client=Pick<Scorer,'evaluate'>;
type Answer=Awaited<ReturnType<Client['evaluate']>>;
type RequestRow=Parameters<Client['evaluate']>[0];
export type Block={start:number,games:any[]};
type Player=(i:number,pair:Pair)=>Promise<unknown>;
type Factory=(config:any,scorer:Client,ext:Client)=>Promise<Player>;

async function simulate(play:Player,start:number,pairs:Pair[]){
  return {start,games:await Promise.all(pairs.map((pair,j)=>play(start+j,pair)))};
}

// Each simulator thread has its own Showdown caches. Only the coordinator
// owns CUDA contexts, frozen scorers, progress and the atomic block writes.
export function listen(player:Factory){
  let seq=0,play:Player;
  const waiters=new Map<number,(value:Answer)=>void>();
  function proxy(external:boolean):Client{
    return {evaluate:(row:RequestRow)=>new Promise<Answer>(resolve=>{
      const id=++seq;
      waiters.set(id,resolve);
      self.postMessage({kind:'ask',id,external,row});
    })};
  }
  self.onmessage=async({data}:MessageEvent)=>{
    try{
      if(data.kind==='answer'){
        const callback=waiters.get(data.id);
        if(!callback)throw Error('Unknown inference request');
        waiters.delete(data.id);
        callback(data.answer);
      }else if(data.kind==='init'){
        play=await player(data.config,proxy(false),proxy(true));
        self.postMessage({kind:'ready'});
      }else if(data.kind==='work'){
        const block=await simulate(play,data.start,data.pairs);
        if(waiters.size)throw Error('Outstanding responses');
        self.postMessage({kind:'result',block});
      }
    }catch(error){self.postMessage({kind:'failure',error:String(error)})}
  };
}


type Plan={
  url:string,config:any,data:Pair[],workers:number,scorer:Client,ext?:Client,
  paused:()=>boolean,resumed:number,commit:(b:Block)=>void
};
export async function collectBlocks({url,config,data,workers,scorer,ext,paused,resumed,commit}:Plan){
  const count=data.length, pool:Worker[]=[];
  let next=resumed,done=resumed,peak=0,calls=0,queued=0;
  const ready=new Map<number,Block>();
  if(!Number.isInteger(workers)||workers<1||workers>12)throw Error('Invalid simulator count');
function finish(block:Block){
  if(block.start<done||ready.has(block.start))throw Error('Duplicate block');
  ready.set(block.start,block);
  while(ready.has(done)){
    const b=ready.get(done)!;
    ready.delete(done);
    commit(b);
    done+=b.games.length;
  }
}
  try{
    await new Promise<void>((resolve,reject)=>{
      let active=0,stopped=false;
      const fail=(e:unknown)=>{if(!stopped){stopped=true;reject(e)}};
      const assigned=new Map<Worker,number>();
      function dispatch(w:Worker){
        if(stopped)return;
        if(next>=count||paused()){
          if(active===0){stopped=true;resolve()}
          return;
        }
        const start=next;
        next+=16;
        active++;
        assigned.set(w,start);
        w.postMessage({kind:'work',start,pairs:data.slice(start,start+16)});
      }
      for(let k=0;k<Math.min(workers,Math.ceil((count-resumed)/16));k++){
        const w=new Worker(url);
        pool.push(w);
        w.onerror=e=>fail(Error(e.message||'Simulation worker error'));
        w.addEventListener('close',()=>fail(Error('Simulation worker closed')));

        w.onmessage=({data:r})=>{
          if(stopped)return;
          try{
            if(r.kind==='ready')dispatch(w);
            else if(r.kind==='ask'){
              calls++;peak=Math.max(peak,++queued);
              (r.external?ext!:scorer).evaluate(r.row).then(answer=>{
                queued--;
                if(!stopped)w.postMessage({kind:'answer',id:r.id,answer});
              }).catch(fail);
            }else if(r.kind==='result'){
              if(assigned.get(w)!==r.block.start||r.block.games.length!==Math.min(16,count-r.block.start))throw Error('Invalid response block');
              assigned.delete(w);
              active--;
              finish(r.block);
              dispatch(w);
            }else fail(Error(r.error||'Unexpected worker message'));
          }catch(e){fail(e)}
        };
        w.postMessage({kind:'init',config});
      }
    });
    if(ready.size||queued||done!==count&&!paused())throw Error('Incomplete collection');
    return {calls,peak};
  }finally{for(const w of pool)w.terminate()}
}
