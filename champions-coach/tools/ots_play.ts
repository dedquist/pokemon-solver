import {make,seats,rng,probabilities,sample,advance,terminalScore} from './cts2/policy';
import {readSplit} from './cts2/schedule';
import {view,tryChoice} from './cts2/menu';
import {clientView} from './cts2/requests';
import {categories} from './u111_coverage';
import {targets} from './long_targets';
import {scramble} from './paired-match';
import {otsInput} from './ots_input';
import {previewPosition} from './cts2/preview_features';
import {extractChannelMessages} from 'pokemon-showdown/dist/sim/battle.js';
import {observedReplies} from './cts2/public';
import {buildFeatures,indexCatalog,replyId} from './cts2/features';
import {withRanges} from './cts2/physics';
import {loadSmogonPriors} from '../src/smogon-priors';
import {Scorer} from './elite-league';
import {read,save} from './cts2/io';
import {existsSync} from 'node:fs';
import {join} from 'node:path';

import {isMainThread} from 'bun';
import {fileURLToPath} from 'node:url';
import {hash} from './cts2/io';

type Pair=ReturnType<typeof readSplit>[number];
import {type Client,type Block,listen,collectBlocks,poolHash} from './simulation_pool';
import {orderedGames,restoreGames,groupedPlayer} from './play_window';

async function player(config:any,scorer:Client,ext:Client|undefined){
const {mode,seed}=config;
const league=config.opposition==='long';
const catalog=indexCatalog((await loadSmogonPriors())!.opponentSets);
return async function play(i:number,pair:Pair){
  const b=make(pair),draw=rng(seed+i);
  const match=league?config.fixtures[i]:null;
  const single=league||config.opposition==='control'||config.opposition==='panel';
  const learner=i%2?'p2':'p1',otherDraw=rng(seed+i+10000000);
  let cursor=0;
  const searchTurn=1+scramble(seed,i,1925)%6;
  const sheets=new Map<string,string>();
  if(mode==='OTS'){
    // Showdown emits the two public sheets before either side has chosen four.
    const n=b.log.length;
    b.showOpenTeamSheets();
    for(const line of b.log.splice(n)){
      for(const side of seats){
        const header='|showteam|'+side+'|';
        if(line.startsWith(header))sheets.set(side,line.slice(header.length));
      }
    }
    if(sheets.size!==2)throw Error('Missing public sheet');
  }
  const rows=[];
  for(let t=0;!b.ended&&t<300;t++){
    const first=rows.length,logStart=b.log.length;
    const choices:[typeof seats[number],string][]=[];
    for(const side of seats){
      if(!b[side].requestState)continue;
      const v=view(b,side),commands=clientView(v),preview=!!v.request.teamPreview;
      if(league&&side!==learner&&match.actor==='Open'){
        const response=await ext!.evaluate({uid:seed+':'+i,side,request:v.request,log:v.log.slice(cursor),
          seed:scramble(seed,i,1000+t),temperature:match.temp,previewTemperature:match.temp,guard:true} as any);
        cursor=v.log.length;
        const cmd=String.fromCharCode(...response.logits);
        if(!cmd||tryChoice(b[side],cmd))return [];
        choices.push([side,cmd]);
        continue;
      }
      const packed=sheets.get(side==='p1'?'p2':'p1');
      const encoded=packed?otsInput(v,commands,packed):preview?previewPosition(v):buildFeatures(v,commands,catalog,24,true,true).input;
      const position='links' in encoded?withRanges(encoded as import('./cts2/features').Input):encoded;
      const rival=side!==learner&&config.opposition==='panel';
      const network=league&&side!==learner?(preview?match.bring:match.actor):rival?(preview?'originalP2':config.rivals[Math.floor(i/2)%config.rivals.length]):preview?'P2':'actor';
      const answer=await scorer.evaluate({network,position} as any);
      if(answer.logits.length!==commands.length)throw Error('Menu mismatch');
      const probs=probabilities(answer.logits,league&&side!==learner?match.temp:rival?0:1),action=sample(probs,(single&&side!==learner?otherDraw:draw).random());
      const cmd=commands[action];
      if(tryChoice(b[side],cmd))return [];
      const target=league&&side===learner&&!preview&&!v.request.forceSwitch&&b.turn===searchTurn?
        await targets(b,side,commands,action,probs,scramble(seed,i,9203),scorer as Scorer,catalog):undefined;
      let phase:string|undefined;
      if(config.phase_balance&&!preview&&!v.request.forceSwitch){
        const tags=categories(position as import('./cts2/features').Input,true);
        phase=['behind','level','ahead'].find(group=>tags.has('move/'+group));
        if(!phase)throw Error('Missing visible battle phase');
      }
      if(!single||side===learner)rows.push({phase,target,position,preview,side,next:[0,0],regular:!preview&&!v.request.forceSwitch,action,cmd,probability:probs[action],value:answer.value});
      choices.push([side,cmd]);
    }
    if(!choices.length||advance(b,choices))return [];
    const delta=extractChannelMessages(b.log.slice(logStart).join('\n'),[0])[0];
    for(const row of rows.slice(first))if(row.regular)row.next=observedReplies(delta,row.side).map(replyId);
  }
  return b.ended?rows.map(r=>({...r,score:terminalScore(b,r.side)})):[];
}
}

async function main(){
const [python,dir,device='cpu']=Bun.argv.slice(2);
const config=read(join(dir,'job.json'));
const {offset,count,seed,mode}=config;
if(!['CTS','OTS'].includes(mode))throw Error('Explicit sheet mode required');
const split=config.trainingSplit??'train';
const league=config.opposition==='long';
if(league&&mode!=='CTS')throw Error('Long training requires CTS');
if(!['train','replica',...(league?['teacher','trainB','trainC','trainD','trainE']:[])].includes(split))throw Error('Only training data allowed');
const start=config.splitOffset??offset;
const plan=config.trainingPlan??'S2-01';
if(!['S2-01','Train13',...(league?['Long15','S2-smoke']:[])].includes(plan))throw Error('Unknown training plan');
const data=readSplit(plan,split).slice(start,start+count);
if(data.length!==count)throw Error('Training split exhausted');

const accelerated=league&&device==='cuda'&&plan==='Long15'&&count>=32;
const options=config.localPerf??{};
const workers=accelerated?(options.workers??10):1;
const batch=accelerated?(options.batch??256):96;
if(!Number.isInteger(workers)||workers<1||workers>12||!Number.isInteger(batch)||batch<1||batch>384)throw Error('Invalid local tuning');
const started=performance.now();
const ext=league?new Scorer(python,config.frozen.Open.path,device,'1','./cts2/open_score.py',64):undefined;
const custom=accelerated&&(options.fast||options.profile);
const scorer=new Scorer(python,join(dir,'job.json'),device,'1',custom?'./play_score.py':'./cts2/pool_score.py',batch);
const file=(i:number)=>join(dir,'block-'+i+'.json');
const paused=()=>existsSync(join(dir,'../PAUSE'));
let labels=0,branches=0,complete=0,done=0,resumed=0;

let peak=0,calls=0,first=0;
function commit(block:Block,existing=false){
  const {start,games}=block;
  if(start!==done||games.length!==Math.min(16,count-start))throw Error('Misaligned simulation block');
  if(!existing){
    if(existsSync(file(start)))throw Error('Concurrent writer');
    save(file(start),{mode,games});
    first||=performance.now();
  }
  for(const g of games){
    if(g.length)complete++;
    for(const row of g)if(row.target){labels++;branches+=row.target.outcomes.length}
  }
  done+=games.length;
  if(!existing||done===count)save(join(dir,'progress.json'),{mode,done,count,labels,branches,complete});
  if(league&&config.live&&!existing)save(join(config.live,'status.json'),{...config.status,
    phase:'CTS · självspel och dragsimulering',updated:Date.now()/1000,done:config.before+done,stageBranches:branches,
    metrics:[['Pass',config.stage],['Matcher i passet',complete],['Jämförda lägen',labels],['Simulerade grenar',branches]]});
}
try{
  while(done<count&&existsSync(file(done))){
    const old=read(file(done));
    if(old.mode!==mode)throw Error('Sheet mode changed');
    commit({start:done,games:old.games},true);
  }
  resumed=done;
  if(workers===1){
    const play=await player(config,scorer,ext);
    while(done<count&&!paused()){
      const games=await Promise.all(data.slice(done,done+16).map((pair,j)=>play(done+j,pair)));
      commit({start:done,games});
    }
  }else if(done<count&&!paused()&&(options.group||options.double)){
    const tasks=orderedGames(data,config.fixtures,resumed,options.group,options.double);
    const restore=restoreGames(tasks,resumed,count,commit);
    ({calls,peak}=await collectBlocks({url:import.meta.url,config,data:tasks,workers,scorer,ext,paused,resumed:0,commit:restore.add}));
    if(!paused()&&!restore.complete())throw Error('Missing training games');
  }else if(done<count&&!paused()){
    ({calls,peak}=await collectBlocks({url:import.meta.url,config,data,workers,scorer,ext,paused,resumed,commit}));
  }
  if(accelerated)save(join(dir,'performance.json'),{version:2,poolHash,source:hash(fileURLToPath(import.meta.url)),workers,batch,done,resumed,calls,peak,
    firstBlockMs:first?first-started:0,elapsedMs:performance.now()-started});
}finally{
  await scorer.close();await ext?.close()
}
}
if(!isMainThread)listen(async(c,s,e)=>groupedPlayer(await player(c,s,e)));
else if(import.meta.main)await main();
