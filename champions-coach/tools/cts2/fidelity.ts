/** Trace transaction invariance across batching. Never use held-out seeds. */
import { existsSync,mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { Scorer } from '../elite-league';
import type { Task, Played } from './arena-worker';
import { hash,read,runPath,save,verify,snapshot,commonFiles } from './io';
import { withService } from './service';
import { readSplit } from './schedule';


const [id,python,mode]=Bun.argv.slice(2);
const guard=mode==='guard';
verify();
const priors=await loadSmogonPriors();
if(!priors)throw Error('Missing local priors');
const dir=runPath(id);
if(existsSync(dir))throw Error('Existing audit');
mkdirSync(dir);
const from=runPath('V2-decode');
const spec=read(join(from,'manifest.json'));
if(hash(join(from,'manifest.json'))!==read(join(from,'complete.json')).manifest||spec.config.split!=='dev')
  throw Error('Expected development arena');
const {opponent}=spec.config;
const frozen:Record<string,{path:string;kind:string;hash:string}>=spec.frozen;
for(const item of Object.values(frozen))if(hash(item.path)!==item.hash)throw Error('Wrong model');
const probes=[[44,0,7],[44,0,5],[64,1,7],[64,1,0],[283,0,5],[15,0,0]];
const seeds=readSplit('S2-01','dev');
const groups=[1,3,7,16,32,8,2,1];
const files=['arena-worker.ts','menu.ts','public.ts','features.ts','open_score.py','pool_score.py','score.py','network.py',
  'service.ts','fidelity.ts','client.ts','preview_features.ts','preview_policy.py','policy.ts','physics.ts','requests.ts'];
save(join(dir,'manifest.json'),{probes,groups,frozen,guard,original:hash(join(from,'manifest.json')),source:snapshot(dir,[...commonFiles,...files.map(f=>'tools/cts2/'+f)])});
const pool=new Scorer(python,join(dir,'manifest.json'),'cuda','1','./cts2/pool_score.py',96);
const scorers=new Map<string,Scorer>();
let closed=false;
for(const [label,s] of Object.entries(frozen)){
  if(s.kind==='open')scorers.set(label,new Scorer(python,s.path,'cuda','1','./cts2/open_score.py',96));
  else scorers.set(label,{evaluate:(position:unknown)=>pool.evaluate({network:label,position} as any),
    close:async()=>{if(!closed){closed=true;await pool.close()}}} as Scorer);
}

await withService(new URL('./arena-worker.ts',import.meta.url),priors.opponentSets,4,scorers,async(submit)=>{
  const warm=readSplit('S2-smoke','dev')[0];
  const base=(pair:Task['pair'],arm:number):Task=>({pair,arms:[spec.config.arms[arm]],opponent,limit:3000,
        client:true,retry:true,parallelLegs:true,debug:true,guard});
  await submit<Task,Played>([{...base(warm,0),warm:true}]);
  const records=[];
  const comparisons:unknown[]=[];
  for(const [k,[index,leg,arm]] of probes.entries()){
    type Game=Played['games'][number][number];
    let baseline:Game|undefined;
    const variants=new Set<string>();
    for(const n of groups){
      const tasks=[base(seeds[index],arm)];
      for(let i=1;i<n;i++)tasks.push(base(seeds[1000+k*40+i],arm));
      const split:Task[][]=[];
      const stride=Math.ceil(n/4);
      for(let i=0;i<tasks.length;i+=stride)split.push(tasks.slice(i,i+stride));
      const results=(await submit<Task[],Played[]>(split)).flat();
      const g=results[0].games[0][leg];
      if(g.reason)throw Error(g.reason);
      baseline??=g;
      variants.add(g.hash);
      records.push({index,arm,n,leg,game:g});
      if(baseline.hash!==g.hash){
        const diff=baseline.measures.map((row,role)=>{
          const j=row.findIndex((a,i)=>a.audit?.index!==g.measures[role][i]?.audit?.index||
            a.audit?.input!==g.measures[role][i]?.audit?.input);
          const x=row[j]?.audit,y=g.measures[role][j]?.audit;
          return {role,j,same:x?.input===y?.input,first:x?.index,next:y?.index,gap:x?.gap,other:y?.gap};
        });
        comparisons.push({index,arm,n,diff});
        if(comparisons.length<=4)console.log(JSON.stringify({index,arm,n,diff}));
      }
    }
    save(join(dir,'checkpoint.json'),{records,comparisons});
    console.log(index,arm,variants.size,[...variants].map(h=>h.slice(0,7)));
  }
  save(join(dir,'complete.json'),{records,comparisons,manifest:hash(join(dir,'manifest.json'))});
});
verify();
