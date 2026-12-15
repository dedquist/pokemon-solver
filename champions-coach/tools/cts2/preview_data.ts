import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { previewPosition,previewVersion } from './preview_features';
import { vocabHash } from './features';
import { view } from './menu';
import { make,seats } from './policy';
import { commonFiles,hash,read,runPath,save,seal,snapshot,status,verify } from './io';
import { readSplit } from './schedule';

const [id,plan,split,countText,offsetText='0']=Bun.argv.slice(2);
const count=Number(countText),offset=Number(offsetText);
const extension=/^train[0-9]{2}$/.test(split);
if(extension){
  const index=read(join(runPath(plan),'schedule-index.json'));
  if(!index.verified||index.name!==plan||index.splits[split]?.tag!=='train'||
     hash(join(runPath(plan),'manifest.json'))!==index.sourceHash||
     hash(join(runPath(index.parent.name),'schedule-index.json'))!==index.parent.schedule)
    throw Error('Unverified preview data extension');
}
if(!extension&&!['teacher','train','replica','validation','calibration'].includes(split)||
  ![count,offset].every(Number.isSafeInteger)||count<=0||offset<0)throw Error('Invalid training request');
verify();
const schedule=readSplit(plan,split).slice(offset,offset+count);
if(schedule.length!==count)throw Error('Too few games');
const dir=runPath(id);
mkdirSync(join(dir,'parts'),{recursive:true});
if(existsSync(join(dir,'complete.json')))throw Error('Already complete');
const files=[...commonFiles,...['preview_data.ts','preview_features.ts','features.ts','public.ts','menu.ts','policy.ts','schedule.ts']
  .map(f=>'tools/cts2/'+f)];
const block=256;
seal(dir,{id,version:previewVersion,vocabHash,plan,split,count,offset,block,schedule:hash(join(runPath(plan),split+'.json')),
  source:snapshot(dir,files)});
const lock=join(dir,'running.pid');
writeFileSync(lock,String(process.pid),{flag:'wx'});
const started=performance.now();
let done=0,secs=0;
const parts:{file:string,hash:string}[]=[];
try{
  for(;done<count;){
    if(existsSync(join(dir,'STOP')))break;
    const batch=schedule.slice(done,done+block);
    const file=String(done).padStart(7,'0')+'.json',path=join(dir,'parts',file);
    if(!existsSync(path)){
      const rows=batch.flatMap(p=>{
        const b=make(p);
        return seats.map(seat=>{
          const v=view(b,seat);
          const enemies=v.log.filter(s=>s.startsWith('|poke|')&&s.split('|')[2]!==seat)
            .map(s=>s.split('|')[3].split(',')[0].replace(/-\*$/,''));
          if(enemies.length!==6)throw Error('Missing public species');
          return {seed:p.seed,seat,own:v.request.side.pokemon,enemies,tokens:previewPosition(v).tokens};
        });
      });
      save(path,{offset:done,rows,seconds:secs+(performance.now()-started)/1000});
    }else{
      const data=read(path);
      if(data.offset!==done||data.rows.length!==2*batch.length||
        data.rows.some((r:any,k:number)=>r.seat!==seats[k%2]||r.seed!==batch[Math.floor(k/2)].seed))throw Error('Incorrect saved previews');
      secs=data.seconds;
    }
    done+=batch.length;
    parts.push({file,hash:hash(path)});
    save(join(dir,'checkpoint.json'),{done,last:parts.at(-1)});
    status(dir,id,'Extraherar slutna lagval',done,count,{unit:'lagpar',seconds:secs+(performance.now()-started)/1000,finished:false});
  }
  verify();
  if(done===count)save(join(dir,'complete.json'),{manifest:hash(join(dir,'manifest.json')),parts,rows:2*count});
  status(dir,id,done===count?'Lagval extraherade':'Pausad',done,count,{unit:'lagpar',seconds:secs+(performance.now()-started)/1000,
    finished:done===count,paused:done!==count});
}finally{rmSync(lock)}
