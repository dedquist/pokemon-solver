/** Replay a bounded sample of archived failures. No score or replacement is added to the study. */
import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import type { Task, Played } from './arena-worker';
import { hash, read, runPath, save, verify } from './io';
import { withService } from './service';
import type { Pair } from './schedule';

const [name,python,mode]=Bun.argv.slice(2);
const client=mode==='client';
verify();
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing priors');
const dir=runPath(name);
const manifest=read(join(dir,'manifest.json'));
const {plan,split,offset,arms,opponent,teach}=manifest.config;
if(!teach)throw Error('Only teacher trace diagnostics');
const file=join(runPath(plan),split+'.json');
if(hash(file)!==manifest.schedule)throw Error('Schedule mismatch');
const schedule=read(file) as Pair[];
const targets:Task[]=[];
for(const part of readdirSync(join(dir,'parts')).filter(x=>x.endsWith('.json')).sort()){
  const data=read(join(dir,'parts',part));
  for(const [i,row] of (data.rows as Played[]).entries()){
    const g=row.games[0][0];
    if(!g.reason||client!==(g.reason==='uncertain-private-legality'))continue;
    const pair=schedule[offset+data.offset+i];
    if(pair.seed!==row.seed)throw Error('Wrong seed');
    targets.push({pair,arms,opponent,limit:3000,single:true,teach,debug:true,warm:true,client:client||manifest.config.client});
    if(targets.length>=(client?96:32))break;
  }
  if(targets.length>=(client?96:32))break;
}
const scorers=new Map<string,Scorer>();
for(const [label,s] of Object.entries(manifest.frozen) as [string,any][]){
  if(hash(s.path)!==s.hash)throw Error('Changed model');
  const script=s.kind==='open'?'open_score.py':s.kind==='context'?'network.py':'score.py';
  scorers.set(label,new Scorer(python,s.path,'cuda','1','./cts2/'+script,64));
}
await withService(new URL('./arena-worker.ts',import.meta.url),priors.opponentSets,4,scorers,async(submit)=>{
  const rows=await submit<Task,Played>(targets);
  save(join(dir,client?'diagnose-client.json':'diagnose-rejected.json'),rows);
  console.log('Replayed',rows.length,'complete',rows.filter(r=>r.games[0][0].score!==null).length);
  for(const item of rows){
    const g=item.games[0][0], d=g.detail as any;
    if(!g.reason)continue;
    console.log(JSON.stringify({id:item.id,turn:g.turn,reason:g.reason,command:d?.command,menu:d?.cmds?.slice(0,5),
      forced:d?.request?.forceSwitch,slots:d?.request?.active?.map((q:any)=>[q?.trapped,q?.moves?.map((x:any)=>[x.target,!!x.disabled])]),
      side:d?.request?.side.pokemon.map((p:any)=>[p.active,p.condition.startsWith('0 '),!!p.reviving,!!p.commanding])}));
  }
});
