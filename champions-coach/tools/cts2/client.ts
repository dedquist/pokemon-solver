import type { Battle } from 'pokemon-showdown';
import type { Player } from '../../src/choices';
import { ctsMenu,tryChoice,uncertainRequest } from './menu';

export type Proposal={command:string;mode:string};
export type Rejection={reason:string;updated:boolean;remaining:number};
// For a potentially trapped or disabled player, Showdown only discloses a
// restriction after an actual choice. Do not query hidden flags in advance.
// Accept a retry only after the owner's request changes and removes that
// command. No replacement game, clock restart or free search on a retry.
export async function resolveChoice<T extends Proposal>(battle:Battle,side:Player,initial:string[],
  choose:(menu:string[],attempt:number)=>Promise<T>,retry:boolean,expires=Infinity) {
  const refusals:Rejection[]=[];
  let commands=initial;
  let previous='';
  for(let attempt=0;;attempt++){
    if(!commands.length)throw Error('Missing client menu');
    const req=battle[side].activeRequest;
    const before=retry&&uncertainRequest(req)?JSON.stringify(req):'';
    const result=await choose(commands,attempt);
    if(!commands.includes(result.command))return {result,refusals,error:'outside-client-menu'};
    const error=tryChoice(battle[side],result.command);
    if(!error)return {result,refusals};
    const updated=!!before&&before!==JSON.stringify(battle[side].activeRequest);
    const next=updated?ctsMenu(battle,side,true):[];
    refusals.push({reason:error,updated,remaining:next.length});
    if(!updated||attempt>=3||next.includes(result.command)||!next.length||before===previous||performance.now()>=expires)
      return {result,refusals,error};
    commands=next;
    previous=before;
  }
}
