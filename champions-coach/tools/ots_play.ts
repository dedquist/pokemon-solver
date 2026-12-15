import {make,seats,rng,probabilities,sample,advance,terminalScore} from './cts2/policy';
import {readSplit} from './cts2/schedule';
import {view,tryChoice} from './cts2/menu';
import {clientView} from './cts2/requests';
import {otsInput} from './ots_input';
import {previewPosition} from './cts2/preview_features';
import {buildFeatures,indexCatalog} from './cts2/features';
import {withRanges} from './cts2/physics';
import {loadSmogonPriors} from '../src/smogon-priors';
import {Scorer} from './elite-league';
import {read,save} from './cts2/io';
import {existsSync} from 'node:fs';
import {join} from 'node:path';

const [python,dir,device='cpu']=Bun.argv.slice(2);
const config=read(join(dir,'job.json'));
const {offset,count,seed,mode}=config;
if(!['CTS','OTS'].includes(mode))throw Error('Explicit sheet mode required');
const data=readSplit('S2-01','train').slice(offset,offset+count);
if(data.length!==count)throw Error('Training split exhausted');
const catalog=indexCatalog((await loadSmogonPriors())!.opponentSets);
const scorer=new Scorer(python,join(dir,'job.json'),device,'1','./cts2/pool_score.py',96);
async function play(i:number){
  const pair=data[i],b=make(pair),draw=rng(seed+i);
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
    const choices:[typeof seats[number],string][]=[];
    for(const side of seats){
      if(!b[side].requestState)continue;
      const v=view(b,side),commands=clientView(v),preview=!!v.request.teamPreview;
      const packed=sheets.get(side==='p1'?'p2':'p1');
      const encoded=packed?otsInput(v,commands,packed):preview?previewPosition(v):buildFeatures(v,commands,catalog,24,true,true).input;
      const position='links' in encoded?withRanges(encoded as import('./cts2/features').Input):encoded;
      const answer=await scorer.evaluate({network:preview?'P2':'actor',position} as any);
      if(answer.logits.length!==commands.length)throw Error('Menu mismatch');
      const probs=probabilities(answer.logits,1),action=sample(probs,draw.random());
      const cmd=commands[action];
      if(tryChoice(b[side],cmd))return [];
      rows.push({position,preview,side,action,cmd,probability:probs[action],value:answer.value});
      choices.push([side,cmd]);
    }
    if(!choices.length||advance(b,choices))return [];
  }
  return b.ended?rows.map(r=>({...r,score:terminalScore(b,r.side)})):[];
}
try{
  for(let i=0;i<count;i+=16){
    if(existsSync(join(dir,'../PAUSE')))break;
    const file=join(dir,'block-'+i+'.json');
    if(existsSync(file))continue;
    const games=await Promise.all(Array.from({length:Math.min(count-i,16)},(_,j)=>play(i+j)));
    save(file,{mode,games});
    save(join(dir,'progress.json'),{mode,done:i+games.length,count});
  }
}finally{await scorer.close()}