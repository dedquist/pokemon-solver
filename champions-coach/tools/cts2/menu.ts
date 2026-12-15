import type { Battle } from 'pokemon-showdown';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import type { Player } from '../../src/choices';
import { previewOrders, previewProtocol } from '../../src/preview';

export type MoveRequest={id:string; target?:string; pp?:number; maxpp?:number; disabled?:boolean|string};
export type OwnRequest={teamPreview?:boolean;forceSwitch?:boolean[];
  active?:({moves:MoveRequest[];canMegaEvo?:boolean;trapped?:boolean;maybeDisabled?:boolean;maybeTrapped?:boolean;maybeLocked?:boolean}|null)[];
  side:{id:Player;pokemon:{ident:string;details:string;condition:string;active:boolean;moves:string[];item?:string;ability?:string;baseAbility?:string;
    stats:Record<string,number>;commanding?:boolean;reviving?:boolean}[]}};
export type View={request:OwnRequest;log:string[];side:Player};
export function view(b:Battle,side:Player):View {
  const request:OwnRequest=b[side].activeRequest;
  if(!request||request.side.id!==side)throw Error('Missing own request');
  const log=extractChannelMessages(b.log.join('\n'),[0])[0];
  if(log.some(l=>/^\|(?:showteam|split|request)\|/.test(l)))throw Error('Not a public channel');
  return {request,side,log};
}
export function uncertainRequest(req:OwnRequest){
  return req.active?.some(x=>x?.maybeDisabled||x?.maybeLocked||x?.maybeTrapped)??false;
}
const preview=previewOrders(6).map(previewProtocol);
const fainted=(hp:string)=>/^0(?:\/|\s|$)/.test(hp);
export const reviving=(req:OwnRequest)=>!!req.forceSwitch&&req.side.pokemon.some(m=>m.reviving);

// Showdown consumes the Revival Blessing switch flag in Side.choose, even
// before battle.choose commits the request. A legality probe must be pure.
export function tryChoice(side:Battle['p1'],command:string){
  const restore=reviving(side.activeRequest)?side.active.map((p:any)=>p?.switchFlag):undefined;
  try{
    if(!side.choose(command)||!side.isChoiceDone())return String(side.choice.error||'incomplete action').slice(0,100);
  }finally{
    if(restore)for(const [i,flag] of restore.entries())if(side.active[i])side.active[i].switchFlag=flag;
    side.clearChoice();
  }
}
export function ctsMenu(b:Battle,side:Player,blind=false) {
  const s=b[side],req:OwnRequest=s.activeRequest;
  if(!req||req.side.id!==side)return [];
  if(req.teamPreview)return preview;
  if(uncertainRequest(req)&&!blind)throw Error('Unknown legality');
  const slots=[0,1].map(k=>{
    const mon=req.side.pokemon[k];
    const replacements=req.side.pokemon.flatMap((p,i)=>
      (mon?.reviving?fainted(p.condition):(!p.active&&!fainted(p.condition)))?['switch '+(i+1)]:[]);
    if(req.forceSwitch)return req.forceSwitch[k]?['pass',...replacements]:['pass'];
    const a=req.active?.[k];
    if(!a||!mon||fainted(mon.condition)||mon.commanding)return ['pass'];
    const options=a.moves.flatMap((m,i)=>{
      if(m.disabled)return [];
      const move='move '+(i+1);
      const target=m.target??b.dex.moves.get(m.id).target;
      // Targeting an empty slot is a legal command in doubles. The simulator
      // handles a subsequent retarget, failure or change in occupant.
      const opts=m.target!==undefined&&b.actions.targetTypeChoices(target)?
        [1,2,-1,-2].filter(loc=>b.validTargetLoc(loc,s.active[k],target)).map(loc=>move+' '+loc):[move];
      return a.canMegaEvo?[...opts,...opts.map(x=>x+' mega')]:opts;
    });
    if(!a.trapped)options.push(...replacements);
    return options;
  });
  const result:string[]=[];
  try {
    for(const a of slots[0])for(const c of slots[1]) {
      const pair=a+', '+c;
      if(blind&&!req.forceSwitch){
        // A live client cannot check hidden trapping or disabling effects.
        // Generate only from the request and target geometry, never probe
        // unchosen actions. Validate the single submitted command in Showdown.
        if(a.endsWith(' mega')&&c.endsWith(' mega'))continue;
        if(a.startsWith('switch ')&&a===c)continue;
        result.push(pair);
        continue;
      }
      if(reviving(req)?!tryChoice(s,pair):s.choose(pair)&&s.isChoiceDone())result.push(pair);
    }
  }finally{if(!blind||req.forceSwitch)s.clearChoice()}
  return result;
}
