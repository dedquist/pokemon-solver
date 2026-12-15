/** Compact permutation-equivariant team selection from the actual CTS preview only. */
import { buildFeatures, vocab, vocabHash, type Input } from './features';
import type { View } from './menu';

const tags=vocab().dictionary;
export const previewVersion='regmd-cts-bring/1';
export type PreviewPosition={version:string;vocabHash:string;tokens:string};
export function previewPosition(v:View):PreviewPosition {
  if(!v.request.teamPreview||v.request.side.pokemon.length!==6||v.request.side.id!==v.side||
     v.log.some(l=>/^\|(?:turn|switch|drag|move|showteam|split|request)\|/.test(l)))throw Error('Not a closed team preview');
  const {input}=buildFeatures(v,['team 1234'],new Map(),0);
  return compact(input);
}
function compact(input:Input):PreviewPosition {
  const b=Buffer.from(input.tokens,'base64');
  const data=new Int16Array(b.buffer,b.byteOffset,b.byteLength/2);
  // 12 members and four moves for each of the six owned members only.
  const table=new Int16Array(36*40);
  let own=0,foe=0,move=0;
  for(let i=0;i<data.length;i+=40){
    const type=data[i];
    let row=-1;
    if(type===tags.own){
      own++;move=0;row=own-1;
    }else if(type===tags.foe){
      row=6+foe++;
    }else if(type===tags.move){
      if(foe||own<1||move>=4)throw Error('Unexpected public move at preview');
      row=12+(own-1)*4+move++;
    }
    if(row<0)continue;
    table.set(data.subarray(i,i+40),row*40);
    table[row*40+1]=0; // the model has no incentive to prefer a particular slot
  }
  if(own!==6||foe!==6)throw Error('Expected two complete preview rosters');
  return {version:previewVersion,vocabHash,tokens:Buffer.from(table.buffer).toString('base64')};
}
