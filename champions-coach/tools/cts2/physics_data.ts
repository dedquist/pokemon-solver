/** Augment completed observation shards without access to traces, results or actual opponents. */
import {existsSync,mkdirSync,readFileSync,renameSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {hash,read,runPath,save,seal,snapshot,status,verify} from './io';
import {version,vocabHash} from './features';
import {addRanges,physicsHash,physicsVersion,probeStats} from './physics';

const [id,parent]=Bun.argv.slice(2);
verify();
const dir=runPath(id),base=runPath(parent);
mkdirSync(join(dir,'parts'),{recursive:true});
if(existsSync(join(dir,'complete.json')))throw Error('Already complete');
const end=read(join(base,'complete.json')),source=read(join(base,'manifest.json'));
if(end.manifest!==hash(join(base,'manifest.json'))||source.version!==version||source.vocabHash!==vocabHash||
   !['validation','calibration','teacher','replica','train'].includes(source.split))throw Error('Unknown source');
const config={...source,vocabHash:physicsHash,physics:physicsVersion,baseData:parent,baseHash:hash(join(base,'complete.json')),
  code:snapshot(dir,['tools/training-pool.ts',...['physics.ts','physics_data.ts','features.ts','public.ts'].map(f=>'tools/cts2/'+f)])};
seal(dir,config);
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
let done=0,previous=0;
const start=performance.now();
const totals=probeStats();
const parts:{name:string;source:string;data:string;meta:string}[]=[];
const seconds=()=>previous+(performance.now()-start)/1000;
const report=(phase:string,opts={})=>status(dir,id,phase,done,end.kept,{unit:'beslut',seconds:seconds(),
  preview:'Referensskador från Showdown · CTS',metrics:[['Beräknade utfall',totals.computed],['Återanvända intervall',totals.hits],
  ['Anrop',totals.requests],['Okända',totals.unknown]],...opts});
try{
  report('Förbereder skadedata');
  for(const p of end.parts){
    if(existsSync(join(dir,'STOP')))break;
    const filename=join(base,'parts',p.name);
    const out=join(dir,'parts',p.name);
    if(hash(filename+'.bin')!==p.data||hash(filename+'.json')!==p.meta)throw Error('Damaged source data');
    if(!existsSync(out+'.json')){
      const data=read(filename+'.json');
      const buf=readFileSync(filename+'.bin');
      const info=probeStats();
      for(const row of data.index){
        const tokens=new Int16Array(buf.buffer,buf.byteOffset+row.at,row.n*40);
        addRanges(tokens,info);
      }
      writeFileSync(out+'.tmp',buf,{flush:true});
      renameSync(out+'.tmp',out+'.bin');
      save(out+'.json',{...data,binary:hash(out+'.bin'),base:p.data,stats:info,seconds:seconds()});
    }else previous=read(out+'.json').seconds;
    const enriched=read(out+'.json');
    if(enriched.base!==p.data||hash(out+'.bin')!==enriched.binary)throw Error('Incompatible resume data');
    for(const k of Object.keys(totals) as (keyof typeof totals)[])totals[k]+=enriched.stats[k];
    done+=enriched.index.length;
    parts.push({...p,data:enriched.binary,meta:hash(out+'.json')});
    report('Beräknar skadeintervall i Showdown');
  }
  verify();
  if(done===end.kept&&parts.length===end.parts.length){
    save(join(dir,'complete.json'),{...end,manifest:hash(join(dir,'manifest.json')),seconds:seconds(),parts,totals});
    report('Skadeintervall klara',{finished:true});
    console.log(id,done,seconds(),totals);
  }else if(existsSync(join(dir,'STOP')))report('Pausad',{paused:true});
  else throw Error('Wrong enriched sample count');
}catch(error){report('Avbruten',{failed:true});throw error}
finally{rmSync(lock)}
