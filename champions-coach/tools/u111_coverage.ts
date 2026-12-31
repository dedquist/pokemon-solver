/** U111. Read-only coverage audit of saved actor observations, never targets or returns. */
import {vocab,version,type Input} from './cts2/features';
import {championsPhysics} from './cts2/physics';
import assert from 'node:assert/strict';

const d=vocab().dictionary;
export function categories(p:Input,regular:boolean){
  assert(p.version===version && p.vocabHash===championsPhysics);
  const bytes=Buffer.from(p.tokens,'base64');
  assert(bytes.length%80===0);
  const tokens=new Int16Array(bytes.buffer,bytes.byteOffset,bytes.length/2);
  const tags=new Set<string>();
  const phase=regular?'move':'replacement';
  tags.add(phase);
  let own=0,foe=0,nOwn=0,nFoe=0;
  let active=0,other=0;
  for(let i=0;i<tokens.length;i+=40){
    const t=tokens.subarray(i,i+40);
    if(t[0]===d.field){
      if(t[1]===d.weather)tags.add('weather');
      for(const effect of ['grassyterrain','electricterrain','mistyterrain','psychicterrain','trickroom','reflect','lightscreen','auroraveil','tailwind']){
        if(t[2]!==d[effect])continue;
        tags.add(effect);
        if(effect.endsWith('terrain'))tags.add('terrain');
        if(['reflect','lightscreen','auroraveil'].includes(effect))tags.add('screens');
      }
    }
    if(t[0]!==d.own&&t[0]!==d.foe)continue;
    const self=t[0]===d.own;
    if(self)nOwn++;else nFoe++;
    if(t[14]){if(self)own++;else foe++;continue;}
    if(!(t[16]||t[17]))continue;
    if(self)active++;else other++;
    const side=self?'own':'foe';
    // Opponent HP is only the public interval upper bound.
    const hp=t[13];
    tags.add(side+'/hp/'+(hp<0?'unknown':hp<=1024?'0-25':hp<=2048?'25-50':hp<=3072?'50-75':'75-100'));
    if(t[7])tags.add(side+'/status');
    if(t.subarray(33).some(x=>x>0))tags.add(side+'/boost');
    if(t.subarray(33).some(x=>x<0))tags.add(side+'/drop');
  }
  assert(nOwn===4&&nFoe===6&&own<4&&foe<4);
  const balance=own===foe?'level':own>foe?'behind':'ahead';
  tags.add(phase+'/'+balance);
  tags.add(phase+'/alive/'+(4-own)+'v'+(4-foe));
  tags.add(phase+'/active/'+active+'v'+other);
  if(regular&&Math.abs(own-foe)>=2)tags.add('move/'+balance+'2plus');
  if(regular&&tags.has('weather')&&tags.has('terrain'))tags.add('move/weather+terrain');
  return tags;
}
