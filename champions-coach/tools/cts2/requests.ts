/** Reg M-D doubles action projection from a client's own request.
 * No side, opponent, teams, PRNG, Battle state or prior submitted intent is
 * accepted here. Only Showdown's format and static target geometry are used.
 * An eventual server rejection still supersedes the original client menu.
 */
import { Battle } from 'pokemon-showdown';
import { previewOrders,previewProtocol } from '../../src/preview';
import { formatid } from '../training-pool';
import type { OwnRequest,View } from './menu';

const previews=previewOrders(6).map(previewProtocol);
const fainted=(hp:string)=>/^0(?:\/|\s|$)/.test(hp);
let geometry:Battle|undefined;
const locations=[0,1].map(i=>({getLocOf:()=>-(i+1)}));

export function requestMenu(req:OwnRequest):string[] {
  const members=req.side.pokemon;
  if(req.teamPreview)return members.length===6?[...previews]:[];
  if(members.length!==4||(req.forceSwitch?req.forceSwitch.length!==2:req.active?.length!==2))return [];
  const bench=members.flatMap((m,i)=>i>=2&&!fainted(m.condition)?['switch '+(i+1)]:[]);
  const revivals=members.flatMap((m,i)=>fainted(m.condition)?['switch '+(i+1)]:[]);
  const needed=Math.min(bench.length,req.forceSwitch?.filter(Boolean).length??0);
  const sim=geometry??=new Battle({formatid,seed:[17,3,5,9]});
  const options=locations.map((loc,i)=>{
    const mon=members[i];
    if(req.forceSwitch)return req.forceSwitch[i]?['pass',...(mon.reviving?revivals:bench)]:['pass'];
    const a=req.active?.[i];
    if(!a||fainted(mon.condition)||mon.commanding)return ['pass'];
    const out=a.moves.flatMap((move,k)=>{
      if(move.disabled)return [];
      const cmd='move '+(k+1);
      const target=move.target;
      const commands=target!==undefined&&sim.actions.targetTypeChoices(target)?
        [1,2,-1,-2].flatMap(p=>sim.validTargetLoc(p,loc,target)?[cmd+' '+p]:[]):[cmd];
      return a.canMegaEvo?[...commands,...commands.map(x=>x+' mega')]:commands;
    });
    if(!a.trapped)out.push(...bench);
    return out;
  });
  const result:string[]=[];
  for(const a of options[0])for(const b of options[1]){
    if(a.startsWith('switch ')&&a===b||a.endsWith(' mega')&&b.endsWith(' mega'))continue;
    if(req.forceSwitch&&Number(a!=='pass')+Number(b!=='pass')<needed)continue;
    result.push(a+', '+b);
  }
  return result;
}

export function clientView(v:View) {
  if(!['p1','p2'].includes(v.side)||v.side!==v.request.side.id||
    v.request.side.pokemon.some(m=>!m.ident.startsWith(v.side+': '))||
    v.log.some(l=>typeof l!=='string'||/[\r\n]/.test(l)||/^\|(?:showteam|split|request|choice|sentchoice)\|/.test(l)))
    throw Error('Not a CTS client observation');
  if((v.request as any).wait)throw Error('No current decision');
  for(const p of ['p1','p2']){
    if(v.log.filter(l=>l.startsWith('|poke|'+p+'|')).length!==6)throw Error('Missing six-member Reg M-D preview');
  }
  const options=requestMenu(v.request);
  if(!options.length)throw Error('No client action');
  return options;
}
