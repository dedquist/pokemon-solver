import {test,expect} from 'bun:test';
import {Teams} from 'pokemon-showdown';
import preview from '../examples/preview.json';
import {make,advance} from '../tools/cts2/policy';
import {view} from '../tools/cts2/menu';
import {clientView} from '../tools/cts2/requests';
import {otsInput,publicRoster} from '../tools/ots_input';

test('Showdown OTS excludes private stats and team ordering and responds to public facts',()=>{
 for(const data of [{id:1,seed:42,teams:[preview.own,preview.hypotheses[0].team]} as any]){
  const b=make(data),n=b.log.length;
  b.showOpenTeamSheets();
  const lines=b.log.splice(n);
  const sheet=lines.find(s=>s.startsWith('|showteam|p2|'))!.slice(13);
  const before=view(b,'p1');
  const cols=sheet.split(']')[0].split('|');
  expect(cols[6]+cols[8]).toBe('');
  const input=(v:typeof before,p:string)=>otsInput(v,clientView(v),p);
  const original=input(before,sheet);
  expect(input(before,sheet.split(']').reverse().join(']'))).toEqual(original);
  const changed=sheet.split('|');changed[6]='4,4,4,4,4,4';
  expect(()=>publicRoster(before,changed.join('|'))).toThrow();
  changed[6]='';changed[5]=changed[5]==='Timid'?'Bold':'Timid';
  expect(input(before,changed.join('|'))).not.toEqual(original);
  const copy=structuredClone(data);
  for(const s of copy.teams[1])s.evs={hp:1,atk:0,def:0,spa:0,spd:0,spe:0};
  const other=make(copy);other.showOpenTeamSheets();
  const again=other.log.find(s=>s.startsWith('|showteam|p2|'))!.slice(13);
  expect(again).toEqual(sheet);
  expect(advance(b,[['p1','team 1234'],['p2','team 4321']])).toBeUndefined();
  const current=view(b,'p1');
  const move=input(current,sheet);
  b.p2.active[0].hp=1;
  expect(input(view(b,'p1'),sheet)).toEqual(move);
  expect(input(current,changed.join('|'))).not.toEqual(move);
 }
});