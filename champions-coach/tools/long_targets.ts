import {Battle} from 'pokemon-showdown';
import {advance,alternatives,probabilities,rng,sample,seats,terminalScore} from './cts2/policy';
import {view} from './cts2/menu';
import {clientView} from './cts2/requests';
import {buildFeatures,indexCatalog} from './cts2/features';
import {withRanges} from './cts2/physics';
import type {Scorer} from './elite-league';
import {scramble} from './paired-match';

type Seat=typeof seats[number];
// The simulator owns the snapshot. Only the acting seat's request and public log are encoded.
export async function targets(b:Battle,side:Seat,menu:string[],pick:number,probs:number[],seed:number,
  scorer:Scorer,catalog:ReturnType<typeof indexCatalog>){
  const other=side==='p1'?'p2':'p1';
  const actions=alternatives(menu,pick,probs,seed).control;
  if(actions.length<2||b[other].requestState!=='move')return;
  const assess=(game:Battle,who:Seat,cmds:string[])=>scorer.evaluate({network:'actor',
    position:withRanges(buildFeatures(view(game,who),cmds,catalog,24,true,true).input)} as any);
  const responses=clientView(view(b,other));
  if(responses.length<2)return;
  const weights=probabilities((await assess(b,other,responses)).logits);
  const draw=rng(seed);
  const first=sample(weights,draw.random());
  const second=sample(weights,draw.random(),responses.map((_,i)=>i).filter(i=>i!==first));
  const replies=[responses[first],responses[second]];
  const snap=b.toJSON();
  const seeds=[scramble(seed,0,8821),scramble(seed,1,8821)];
  async function branch(action:number,reply:string,tape:number){
    const game=Battle.fromJSON(structuredClone(snap));
    game.prng=rng(tape);
    const reason=advance(game,seats.map(s=>[s,s===side?menu[action]:reply]));
    if(reason)return null;
    if(game.ended)return {value:terminalScore(game,side),terminal:true};
    // After a KO the other seat can be the only one with a replacement request.
    if(!game[side].requestState&&game[other].requestState==='switch'){
      const cmds=clientView(view(game,other));
      const choice=cmds[sample(probabilities((await assess(game,other,cmds)).logits),rng(tape).random())];
      if(advance(game,[[other,choice]]))return null;
    }
    if(game.ended)return {value:terminalScore(game,side),terminal:true};
    if(!game[side].requestState)return null;
    const value=(await assess(game,side,clientView(view(game,side)))).value;
    if(!Number.isFinite(value)||value<0||value>1)throw Error('Invalid branch value');
    return {value,terminal:false};
  }
  const outcomes=await Promise.all(actions.flatMap(a=>replies.flatMap(r=>seeds.map(t=>branch(a,r,t)))));
  if(outcomes.some(x=>x===null))return;
  const values=actions.map((_,i)=>outcomes.slice(4*i,4*i+4).reduce((s,x)=>s+x!.value,0)/4);
  return {version:1,actions,menu,replies,seeds,outcomes,values};
}
