import type { Position } from '../elite-match-worker';
import type { SmogonSet } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import { models, type Frozen } from './io';

export type Answer = {logits:number[]; value:number};
export function pack({state,actions}:Position) {
  const values = new Float32Array((state.length+actions.length)*26);
  let i=0;
  for(const rows of [state,actions])for(const entry of rows){
    values.set(entry.cat,i);
    values.set(entry.num,i+8);
    i+=26;
  }
  return {stateLength:state.length,packed:Buffer.from(values.buffer).toString('base64')};
}
export function legacyScorers(python:string, names:Frozen[], batch = 96) {
  return new Map<string,Scorer>(names.map(name=>[name, new Scorer(python,models[name][0],'cuda','1','./cts2/score.py',batch)]));
}
export type Ask = (name:string, row:unknown)=>Promise<Answer>;
export function connect<Input,Output>(start:(priors:SmogonSet[])=>void,run:(input:Input, ask:Ask)=>Promise<Output>) {
  let seq=0;
  const waiting = new Map<number,(answer:Answer)=>void>();
  const ask: Ask = (name,row)=>new Promise(resolve=>{
    const key=++seq;
    waiting.set(key,resolve);
    self.postMessage({kind:'infer',key,name,row});
  });
  self.onmessage = async ({data}:MessageEvent)=>{
    try{
      if(data.kind==='init') {
        start(data.priors);
        self.postMessage({kind:'ready'});
      } else if(data.kind==='answer') {
        const cb=waiting.get(data.key);
        if(!cb)throw Error('Missing callback');
        waiting.delete(data.key);
        cb(data.answer);
      } else if(data.kind==='work') {
        const out=await run(data.input,ask);
        if(waiting.size)throw Error('Premature completion');
        self.postMessage({kind:'result',out});
      }
    }catch(error) {
      self.postMessage({kind:'error',error:error instanceof Error?error.stack:String(error)});
    }
  };
}
export async function withService<T>(url:URL, priors:SmogonSet[], n:number, scorers:Map<string,Scorer>,
  callback:(submit:<Input,Output>(rows:Input[])=>Promise<Output[]>, metrics:()=>object)=>Promise<T>) {
  const workers:Worker[]=[];
  const waiting:Record<string,{count:number;ms:number;max:number}>={};
  try {
    await Promise.all(Array.from({length:n},()=>new Promise<void>((ready,fail)=>{
      const w=new Worker(url.href);
      workers.push(w);
      w.onerror=ev=>fail(Error(ev.message));
      w.onmessage=({data})=>data.kind==='ready'?ready():fail(Error(data.error??'Missing init'));
      w.postMessage({kind:'init',priors});
    })));
    async function submit<Input,Output>(rows:Input[]) {
      let next=0;
      const results:Output[]=[];
      await Promise.all(workers.slice(0,rows.length).map(worker=>new Promise<void>((done,fail)=>{
        let i=0;
        function send() {
          if(next===rows.length)return done();
          i=next++;
          worker.postMessage({kind:'work',input:rows[i]});
        }
        worker.onerror=ev=>fail(Error(ev.message));
        worker.onmessage=async({data})=>{
          try {
            if(data.kind==='result') {
              results[i]=data.out;
              send();
            } else if(data.kind==='infer') {
              const scorer=scorers.get(data.name);
              if(!scorer)throw Error('Unknown scorer: '+data.name);
              const begin=performance.now();
              const answer=await scorer.evaluate(data.row);
              const elapsed=performance.now()-begin;
              const tally=waiting[data.name]??={count:0,ms:0,max:0};
              tally.count++;tally.ms+=elapsed;tally.max=Math.max(tally.max,elapsed);
              worker.postMessage({kind:'answer',key:data.key,answer});
            } else throw Error(data.error??'Unhandled worker response');
          }catch(error){fail(error)}
        };
        send();
      })));
      return results;
    }
    return await callback(submit,()=>waiting);
  } finally {
    workers.forEach(w=>w.terminate());
    await Promise.all([...scorers.values()].map(s=>s.close()));
  }
}
