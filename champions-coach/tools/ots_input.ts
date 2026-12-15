import {Teams} from 'pokemon-showdown';
import {id,dex} from './cts2/public';
import {buildFeatures,tag,vocab,type Input} from './cts2/features';
import {previewPosition} from './cts2/preview_features';
import type {View} from './cts2/menu';

const dict=vocab().dictionary;
export function publicRoster(v:View,packed:string){
  const prefix='|poke|'+(v.side==='p1'?'p2':'p1')+'|';
  const roster=v.log.filter(s=>s.startsWith(prefix)).map(s=>s.slice(prefix.length).split('|')[0].split(',')[0]);
  if(roster.length!==6||!packed||packed.length>4096||/[\r\n]/.test(packed))throw Error('Missing OTS roster');
  for(const row of packed.split(']')){
    const c=row.split('|');
    if(c.length!==12||c[6]||c[8]||c[9]||c[11]||!/^([MFN])?$/.test(c[7])||! /^(50)?$/.test(c[10]))throw Error('Non-public OTS fields');
  }
  const sets=Teams.unpack(packed);
  if(!sets||sets.length!==6)throw Error('Expected six sheet rows');
  const sheet=sets.map(s=>{
    if(!dex.species.get(s.species).exists||!dex.abilities.get(s.ability).exists||
       (s.item&&!dex.items.get(s.item).exists)||!dex.natures.get(s.nature).exists||
       !s.moves.length||s.moves.length>4||s.moves.some((m:string)=>!dex.moves.get(m).exists))throw Error('Invalid OTS identity');
    return {species:s.species,ability:s.ability,item:s.item,nature:s.nature,
      gender:s.gender,level:s.level,moves:(s.moves as string[]).map(id).sort()};
  });
  const base=(s:string)=>id(dex.species.get(s).baseSpecies);
  if(new Set(sheet.map(s=>base(s.species))).size!==6)throw Error('Ambiguous OTS');
  return roster.map(species=>{
    const candidates=sheet.filter(s=>base(s.species)===base(species));
    if(candidates.length!==1)throw Error('Sheet and room preview disagree');
    return candidates[0];
  });
}
export function otsInput(v:View,commands:string[],packed:string,profile:{history:number;champions?:boolean;benchUpdates?:boolean}={history:24,champions:true,benchUpdates:true}){
  const sheet=publicRoster(v,packed);
  const input=v.request.teamPreview?previewPosition(v):buildFeatures(v,commands,new Map(),profile.history,profile.champions,profile.benchUpdates).input;
  const raw=Buffer.from(input.tokens,'base64');
  const data=new Int16Array(raw.buffer,raw.byteOffset,raw.byteLength/2);
  let count=0;
  for(let i=0;i<data.length;i+=40){
    if(data[i]!==dict.foe)continue;
    const set=sheet.find(s=>tag('species',s.species)===data[i+2]||tag('species',dex.species.get(s.species).baseSpecies)===data[i+2]||
      dex.species.get(dex.species.get(s.species).baseSpecies).otherFormes?.some((form:string)=>tag('species',form)===data[i+2]));
    if(!set)throw Error('Unknown OTS species');
    const gender=set.gender==='M'?4096:set.gender==='F'?-4096:0;
    const level=Math.round((set.level??50)*4096/100);
    if('sets' in input){
      // Initial sheet facts stay separate from the current item, ability and moves.
      // No hidden spread. Damage ranges use only the simulator's neutral hypothesis.
      const k=(input as Input).sets[count][0]*40;
      if(data[k]!==dict.unknown)throw Error('Unexpected catalog');
      data.set([dict.set,data[i+1],tag('items',set.item),tag('abilities',set.ability),tag('natures',set.nature),
        ...set.moves.map(m=>tag('moves',m))],k);
      data[k+12]=4096;data[k+19]=gender;data[k+20]=level;
    }else{
      data.set([tag('abilities',set.ability),tag('items',set.item),tag('natures',set.nature),...set.moves.map(m=>tag('moves',m))],i+5);
      data[i+38]=gender;data[i+39]=level;
    }
    count++;
  }
  if(count!==6)throw Error('Incomplete opponent representation');
  return {...input,tokens:raw.toString('base64')};
}