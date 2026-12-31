/** Fixed mirrored diagnostic for an OTS candidate. Never mixed with CTS Elo. */
import {join,resolve} from 'node:path';
import {mkdirSync,existsSync} from 'node:fs';
import {readSplit} from './cts2/schedule';
import {read,save,hash,seal} from './cts2/io';
import {make,advance,seats,terminalScore} from './cts2/policy';
import {view} from './cts2/menu';
import {clientView} from './cts2/requests';
import {resolveChoice} from './cts2/client';
import {previewPosition} from './cts2/preview_features';
import {buildFeatures} from './cts2/features';
import {otsInput} from './ots_input';
import {withRanges} from './cts2/physics';
import type {Input} from './cts2/features';
import {Scorer} from './elite-league';

const [python,job,reference,series]=Bun.argv.slice(2);
if(!/^\d+$/.test(job))throw Error('Expected queue ID');
const paired=Bun.argv[6]==='paired';
if(paired&&!reference)throw Error('Missing reference');
const root=resolve('runs/cts2'),dir=join(root,(paired?'SheetEffect-':'OtsCheck-')+job);
if(reference && (!/^\d+$/.test(reference)||!/^Rank\d+$/.test(series)))throw Error('Expected reference ID and independent schedule');
const plan=reference?series:'Rank01',split=paired?'replication':'dev',offset=reference?0:2528,count=paired?1536:reference?3072:256;
const base=reference?resolve('runs/training-queue',reference):null;
const ref=base?read(join(base,'complete.json')):null;
const queue=resolve('runs/training-queue',job),candidate=read(join(queue,'complete.json'));
const first=read(join(root,'Round01','manifest.json'));
if(candidate.mode!=='OTS'||(!reference&&first.config.count!==offset))throw Error('Wrong candidate or occupied seeds');
const data=readSplit(plan,split).slice(offset,offset+count);
if(data.length!==count)throw Error('Incomplete schedule');
const frozen:Record<string,{path:string;hash:string;kind:string}>={};
for(const key of ['actor','P2']){
  frozen['new'+key]={path:join(queue,key+'.pt'),hash:candidate[key].hash,kind:key==='P2'?'preview':'context'};
  frozen['base'+key]=base?{path:join(base,key+'.pt'),hash:ref[key].hash,kind:key==='P2'?'preview':'context'}:first.frozen[key==='P2'?'P2':'S27-Search'];
}
for(const f of Object.values(frozen))if(hash(f.path)!==f.hash)throw Error('Unexpected weights');
if(existsSync(dir))throw Error('Diagnostic already registered');
mkdirSync(dir);
seal(dir,{config:{plan,split,offset,count,arms:['new'],opponent:'base',reference,paired},frozen,mode:'OTS',selection:'max',seconds:3,
  schedule:hash(join(root,plan,split+'.json')),source:hash(import.meta.path),input:hash('tools/ots_input.ts')});
const scorer=new Scorer(python,join(dir,'manifest.json'),'cuda','1','./cts2/pool_score.py',96);
async function play(i:number,side:'p1'|'p2',masked=false){
  const b=make(data[i]);
  const start=b.log.length;
  b.showOpenTeamSheets();
  const lines=b.log.splice(start);
  for(let turn=0;!b.ended&&turn<300;turn++){
    const choices:['p1'|'p2',string][]=[];
    for(const seat of seats){
      if(!b[seat].requestState)continue;
      const end=performance.now()+3000;
      const sheet=lines.find(s=>s.startsWith('|showteam|'+(seat==='p1'?'p2':'p1')+'|'))!.slice(13);
      const response=await resolveChoice(b,seat,clientView(view(b,seat)),async menu=>{
        const v=view(b,seat),network=(seat===side?'new':'base')+(v.request.teamPreview?'P2':'actor');
        const row=masked&&seat===side?(v.request.teamPreview?previewPosition(v):buildFeatures(v,menu,new Map(),24,true,true).input):otsInput(v,menu,sheet);
        const position='links' in row?withRanges(row as Input):row;
        const scores=await scorer.score({network,position} as any);
        if(scores.length!==menu.length)throw Error('Wrong dimensions');
        return {command:menu[scores.indexOf(Math.max(...scores))],mode:'policy'};
      },true,end);
      if(response.error||performance.now()>end)return null;
      choices.push([seat,response.result.command]);
    }
    if(!choices.length||advance(b,choices))return null;
  }
  return b.ended?terminalScore(b,side):null;
}
try{
  const outputs=[];
  for(let i=0;i<count;i+=16){
    const block=await Promise.all(Array.from({length:16},(_,j)=>Promise.all((paired?[false,true]:[false]).flatMap(mask=>seats.map(side=>play(i+j,side,mask))))));
    outputs.push(...block);
    save(join(dir,'pairs.json'),outputs);
  }
  const scores=outputs.filter(r=>!r.includes(null)).map(r=>(r[0]!+r[1]!-(paired?r[2]!+r[3]!:0))/2);
  const mean=scores.reduce((a,b)=>a+b)/scores.length;
  const half=1.96*Math.sqrt(scores.reduce((a,b)=>a+(b-mean)**2,0)/(scores.length*(scores.length-1)));
  const result={job,reference,metric:paired?'visible-minus-masked':'score',complete:scores.length,rejected:count-scores.length,mean,ci:[mean-half,mean+half]};
  save(join(dir,'result.json'),result);console.log(result);
}finally{await scorer.close()}
