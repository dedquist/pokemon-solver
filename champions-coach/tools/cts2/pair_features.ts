/** Project measured action probes into the current client's representation.
 * A prefix re-creates the source event. The model never sees that prefix,
 * an unplayed response, a result or the simulator's omniscient state. */
import {existsSync,mkdirSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {loadSmogonPriors} from '../../src/smogon-priors';
import {advance,make,stageOf} from './policy';
import {view,tryChoice} from './menu';
import {clientView} from './requests';
import {readSplit} from './schedule';
import {buildFeatures,indexCatalog,vocabHash,healthHash} from './features';
import {withRanges,physicsHash,championsPhysics} from './physics';
import {hash,save,read,runPath,snapshot,commonFiles,verify,status,seal} from './io';
import type {Collected} from './rollout';
const [id,source,revised]=Bun.argv.slice(2);
if(revised&&revised!=='champions')throw Error('Invalid public health version');
const champions=revised==='champions';
const folder=runPath(source),dir=runPath(id);
verify();
const end=read(join(folder,'complete.json')),meta=read(join(folder,'manifest.json'));
if(!['validation','train','pilot'].includes(meta.split)||meta.version!=='cts-choices/2'||
   hash(join(folder,'manifest.json'))!==end.manifest||!meta.individualSeal||
   meta.seal!==hash(join(runPath(meta.plan),meta.split+'.json')))throw Error('Unexpected parent');
const pairs=readSplit(meta.plan,meta.split);
if(existsSync(join(dir,'complete.json')))throw Error('Already done');
mkdirSync(join(dir,'parts'),{recursive:true});
const files=[...commonFiles,...['policy','requests','pair_features','menu','public','features','physics','schedule'].map(n=>'tools/cts2/'+n+'.ts')];
const config={version:'cts-choices-reencoded/1',source,split:meta.split,original:hash(join(folder,'complete.json')),
              code:snapshot(dir,files),vocabHash:champions?healthHash:vocabHash,physicsHash:champions?championsPhysics:physicsHash};
seal(dir,config);
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
try{
  const catalog=await loadSmogonPriors();
  if(!catalog)throw Error('No local priors');
  const sets=indexCatalog(catalog.opponentSets);
  const started=performance.now();
  let attempted=0,kept=0,unmapped=0,extra=0,short=0;
  const parts=[];
  for(const item of end.parts) {
    if(existsSync(join(dir,'STOP')))break;
    const f=join(folder,'parts',item.file),out=join(dir,'parts',item.file);
    if(hash(f)!==item.hash)throw Error('Corrupt source');
    const data=read(f);
    if(data.offset!==attempted)throw Error('Noncontiguous games');
    if(!existsSync(out)){
      const rows=[];
      for(const [j,z] of (data.rows as Collected[]).entries()){
        const pair=pairs[attempted+j];
        if(pair.seed!==z.seed||z.id!==pair.id)throw Error('Wrong source match');
        if(!('row' in z))continue;
        const r=z.row;
        const b=make(pair);
        if(r.prefix.length!==r.step)throw Error('Invalid decision');
        for(const cmds of r.prefix)if(advance(b,cmds))throw Error('Invalid recorded prefix');
        if(b.turn!==r.turn||stageOf(b.turn,b[z.side].requestState)!==r.stage)throw Error('Wrong decision');
        const q=view(b,z.side);
        const live=clientView(q);
        const mapping=r.indices.map(i=>live.indexOf(r.menu[i]));
        if(mapping.some(i=>i<0)){
          rows.push({seed:z.seed,reason:'unmapped'});
          continue;
        }
        if(mapping.some(i=>tryChoice(b[z.side],live[i])))throw Error('Simulator rejected projected action');
        const input=buildFeatures(q,live,sets,24,champions).input;
        rows.push({seed:z.seed,live,mapping,old:r.menu.length,input,enriched:withRanges(input).tokens});
      }
      save(out,{original:item.hash,rows});
    }
    const block=read(out);
    if(block.original!==item.hash)throw Error('Shard mismatch');
    for(const row of block.rows){
      if(row.reason)unmapped++;
      else{
        kept++;
        if(row.live.length>row.old)extra++;
        if(row.live.length<row.old)short++;
      }
    }
    parts.push({file:item.file,hash:hash(out)});
    attempted+=data.rows.length;
    status(dir,id,'Kontrollerar drag och byten',attempted,end.attempted,{unit:'källmatcher',seconds:(performance.now()-started)/1000});
  }
  if(attempted===end.attempted&&kept+unmapped===end.done){
    const summary={attempted,kept,unmapped,extra,short,seconds:(performance.now()-started)/1000};
    save(join(dir,'complete.json'),{...summary,manifest:hash(join(dir,'manifest.json')),parts});
    status(dir,id,'Positionskontroll klar',attempted,attempted,{...summary,unit:'källmatcher',finished:true});
    console.log(id,summary);
  }else if(!existsSync(join(dir,'STOP')))throw Error('Missing rows');
}finally{rmSync(lock)}
