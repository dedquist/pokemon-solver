// Explicit offline loopback test. Only synthetic simulator requests are submitted.
import { requestTrainingAdvice } from '../extension/transport.mjs';
import { officialCapture,officialFormatId,version,format } from '../extension/protocol.mjs';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { fixturesModel } from './fixtures';
import { start } from '../coach';
const root=resolve(process.argv[2]??'../champions-coach');
const portable=!!Bun.env.CHAMPIONS_USE_PLAYER;
const transport=(url:string,init:RequestInit)=>fetch(url.replace('127.0.0.1:48731','127.0.0.1:'+(Bun.env.TEST_PORT??'48731')),init);
process.chdir(root);
const tool=(name:string)=>import(pathToFileURL(resolve(root,'tools/cts2/'+name+'.ts')).href);
const {readSplit}=await tool('schedule'),{make,advance,seats}=await tool('policy'),{view,tryChoice}=await tool('menu');
const room='battle-'+officialFormatId+'-'+Date.now();
const source={capture:officialCapture,tab:officialCapture,room};
const b=portable?start(fixturesModel.own,fixturesModel.hypotheses[0]!.opponent,'p1',[1,2,3,4]):make(readSplit('S2-smoke','dev')[2]);
const ots=Bun.env.TEST_OTS==='1';
const n=b.log.length;
if(ots)b.showOpenTeamSheets();
const shared=b.log.splice(n);
const counts:Record<string,number>={};
let first:any;
for(let requestId=1;requestId<=100&&!b.ended;requestId++){
  const moves=[];
  for(const side of seats){
    if(!b[side].requestState)continue;
    const {log,request}=view(b,side);
    const lines=log.map((s:string)=>s.startsWith('|tier|')?'|tier|'+format:s);
    if(ots)lines.splice(lines.findLastIndex((line:string)=>line.startsWith('|poke|'))+1,0,...shared);
    const cutoff={requestId,through:lines.length,turn:b.turn};
    const input={source,version,side,lines,cutoff,own:{source,side,...cutoff,request:{...request,rqid:requestId}}};
    const auto=side==='p2';
    const ask=()=>requestTrainingAdvice(input,true,transport,undefined,[],{neural:true,finalOnly:auto,policy:auto?'auto':''});
    const report=await ask();
    if(!report.policyLabel?.endsWith(ots?'OTS':'CTS')||!report.policyLabel?.startsWith('Auto')||report.status!=='complete'||report.cutoff.requestId!==requestId||
       report.cutoff.turn!==b.turn||tryChoice(b[side],report.recommendation.protocol))throw Error(JSON.stringify(report).slice(0,350));
    if(requestId===1&&!auto){
      first=ask;
      if(!portable){
      const manual=await requestTrainingAdvice(input,true,fetch,undefined,[],{neural:true,finalOnly:true,policy:'league'});
      if(manual.neuralGeneration!==37||!manual.recommendation)throw Error('Manual league override failed');
      }
      if((await ask()).recommendation.protocol!==report.recommendation.protocol)throw Error('Repeat mismatch');
    }
    counts[report.phase]=(counts[report.phase]??0)+1;
    moves.push([side,report.recommendation.protocol]);
  }
  if(advance(b,moves))throw Error('Invalid simulator choice');
}
if(!b.ended||!counts.move||counts.teampreview!==2)throw Error('Incomplete');
const rejected=await first().then(()=>false,(e:Error)=>e.message.includes('Föråldrad'));
if(!rejected)throw Error('Stale input');
console.log({counts,turn:b.turn,stale:rejected});
