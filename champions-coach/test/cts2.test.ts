import { test, expect } from 'bun:test';
import { allocation, alternatives, changeMask, make, menu, advance, isSwitch, probabilities, sample, randomAt } from '../tools/cts2/policy';
import { family, Registry, type Pair } from '../tools/cts2/schedule';
import { pack } from '../tools/cts2/service';
import { eliteEncoder } from '../src/elite-observation';
import { buildFeatures, indexCatalog, tag, replyId } from '../tools/cts2/features';
import { observe, observedReplies,publicHealth } from '../tools/cts2/public';
import { ctsMenu, view, tryChoice } from '../tools/cts2/menu';
import { Battle } from 'pokemon-showdown';
import { humanPosition } from '../tools/cts2/human';
import { clusters } from '../tools/cts2/cohort';
import { solve,payoff,auditResponse } from '../tools/cts2/matrix';
import { requestMenu,clientView } from '../tools/cts2/requests';
import { acceptRefinement,binding } from '../tools/cts2/search';
import { resolveChoice } from '../tools/cts2/client';
import { previewPosition } from '../tools/cts2/preview_features';
import { LegacyClient } from '../tools/cts2/legacy-client';
import { checkDesign,overlaps } from '../tools/cts2/contract';
import type { Test } from '../tools/cts2/arena';
import { AdviceSession,type Decision,type Answer as AdviceAnswer } from '../tools/cts2/advice';
import { guided,signature,sameSpread,mismatchKind } from '../tools/cts2/guided';
import { historyAPI } from '../tools/cts2/world';
import { rng,sensitiveDecision,decisionStream } from '../tools/cts2/policy';
import { scramble } from '../tools/paired-match';
import { contrasts,responses,category } from '../tools/cts2/proposals';
import { withRanges,probeStats,physicsHash,championsPhysics } from '../tools/cts2/physics';

const team=['Charizard','Venusaur','Blastoise','Pikachu','Gengar','Snorlax'];
test('a registered test refuses unpaired or unprojected inputs and intersecting ranges',()=>{
  const c:Test={id:'fixture',plan:'S2-01',split:'dev',offset:70,count:10,contract:'foo',purpose:'fixture',
    client:true,guard:true,retry:true,projection:true,pooled:true,legDraws:true,primary:[1,0],
    arms:[{kind:'legacy',legacyClient:true,name:'T3',preview:'B',temp:0},{kind:'context',name:'X',preview:'P2',temp:0}],
    opponent:{kind:'open',name:'Open',preview:'Open',temp:0}};
  expect(()=>checkDesign(c,'foo')).not.toThrow();
  for(const field of ['client','guard','retry','projection','legDraws'])expect(()=>checkDesign({...c,[field]:false},'foo')).toThrow();
  expect(()=>checkDesign({...c,arms:[{...c.arms[0],legacyClient:false},c.arms[1]]},'foo')).toThrow();
  expect(()=>checkDesign({...c,split:'train'},'foo')).toThrow();
  expect(()=>checkDesign({...c,primary:[0,0]},'foo')).toThrow();
  expect(overlaps(c,{...c,offset:60})).toBeFalse();
  expect(overlaps(c,{...c,offset:61})).toBeTrue();
  expect(overlaps(c,{...c,offset:79})).toBeTrue();
  expect(overlaps(c,{...c,offset:80})).toBeFalse();
  expect(overlaps(c,{...c,split:'confirm'})).toBeFalse();
});
const other=['Ludicolo','Tyranitar','Garchomp','Salamence','Arcanine','Ditto'];
test('independent draws per leg and role, identical across paired model arms',()=>{
  const build=()=>Array.from({length:32},(_,i)=>
    (['p1','p2'] as const).flatMap(leg=>([0,1] as const).map(role=>decisionStream(7013,i,role,leg)))).flat();
  expect(new Set(build()).size).toBe(128);
  expect(build()).toEqual(build());
  expect(decisionStream(7013,4,0)).toEqual(scramble(7013,4,15317));
  expect(decisionStream(7013,4,1)).toEqual(scramble(7013,4,211013));
});
const pokemon=(species:string)=>({species,level:50,moves:['Protect','Tackle','Taunt','Thunder Punch'],ability:'Pressure',nature:'Hardy',evs:{}});
function job(seed=1,a=team,b=other):Pair {
  return {seed,id:seed,teams:[a.map(pokemon),b.map(pokemon)]} as unknown as Pair;
}

test('CTS2 protects five of six base species including forms and order',()=>{
  const reg=new Registry();
  expect(reg.accept(job(), 'train', false)).toBe(true);
  const a=[...team.slice(0,5),'Dugtrio'].reverse();
  const b=['Ninetales','Raichu','Tauros','Persian','Magmar','Dragonite'];
  expect(reg.accept(job(2,a,b),'dev',true)).toBe(false);
  expect(reg.accept(job(2,a,b),'train',false)).toBe(true);
  expect(reg.accept(job(2,other,b),'train',false)).toBe(false);
  expect(family(b.map(pokemon))).toEqual(family(['Ninetales-Alola',...b.slice(1)].map(pokemon)));
});

test('batch guard checks only decisions near a numerical boundary',()=>{
  expect(sensitiveDecision([1,1],1,.5)).toBe(true);
  expect(sensitiveDecision([1,1],1,.9)).toBe(false);
  expect(sensitiveDecision([1,1.00001],0,.1)).toBe(true);
  expect(sensitiveDecision([1,1,1,1,0,0,0,0],0,.5,4)).toBe(false);
  expect(sensitiveDecision([1,1,1,1,.999999,.999999,.999999,.999999],0,.5,4)).toBe(true);
});

test('only an explicitly listed spread can have either nominal target in the estimated replay',()=>{
  const x='|move|p1a: A|Rock Slide|p2a: B|[spread] p2a,p2b';
  const y=x.replace('p2a: B','p2b: C');
  expect(sameSpread(x,y)).toBe(true);
  expect(mismatchKind(x,y)).toBe('spread/nominal-only');
  for(const [a,b,reason] of [
    [x,y.replace('p2b: C',''),'empty-target'],
    [x,y.replace('p2b: C','p2a: D'),'identity'],
    [x.replace('p2a,p2b',''),y.replace('p2a,p2b',''),'no-hit'],
    [x.replace(',p2b',''),y.replace(',p2b',''),'unhit-target'],
  ]){
    expect(mismatchKind(a,b)).toBe('spread/'+reason);
    expect(sameSpread(a,b)).toBe(false);
  }
  for(const [line,reason] of [
    [y.replace('p2a,p2b','p2b,p2a'),'order'],
    [x.replace(',p2b',''),'different-hits'],
    [y+'|[miss]','effects'],
    [x.split('|[')[0],'presence'],
  ]){
    expect(mismatchKind(x,line)).toBe('spread/'+reason);
    expect(sameSpread(x,line)).toBe(false);
  }
  expect(signature(x)).not.toEqual(signature(y));
  for(const copy of [y.replace('p2b: C','p2a: C'),y.replace('p2b: C','p1b: A'),y.replace('p2a,p2b','p2b,p2a'),
    y.replace('|Rock Slide','|Heat Wave'),y+'|[miss]',y.replace('p1a: A','p1a: E')])expect(sameSpread(x,copy)).toBe(false);
  expect(sameSpread(x.replace('Rock Slide','Tackle'),y.replace('Rock Slide','Tackle'))).toBe(false);
  expect(sameSpread(x.split('|[')[0],y.split('|[')[0])).toBe(false);
  expect(sameSpread(x.replace(',p2b',''),y.replace(',p2b',''))).toBe(false);
});

test('guided particles reject contradictory actions and keep the original public prefix',async()=>{
  const {publicProtocol}=await historyAPI();
  const open=()=>{
    const b=make(job(4251));
    expect(advance(b,[['p1','team 1234'],['p2','team 1234']])).toBeUndefined();
    return b;
  };
  const real=open();
  const offset=publicProtocol(view(real,'p1').log).length;
  expect(advance(real,[['p1','move 2 1, move 1'],['p2','move 2 1, move 1']])).toBeUndefined();
  const v=structuredClone(view(real,'p1'));
  expect(v.log.some(l=>l.startsWith('|-damage|p2a'))).toBe(true);
  const b=open();
  const ev=publicProtocol(v.log);
  expect(guided(b,ev,offset,v,Infinity,rng(4),publicProtocol)).toBeNull();
  expect(view(b,'p1').request).toEqual(v.request);
  expect(publicProtocol(view(b,'p1').log)).toEqual(ev);
  expect(advance(Battle.fromJSON(structuredClone(b.toJSON())),
    [['p1','move 2 1, move 1'],['p2','move 2 1, move 1']])).toBeUndefined();
  expect(guided(open(),ev.map(s=>s.replace('|Tackle|','|Spore|')),offset,v,Infinity,rng(4),publicProtocol)).not.toBeNull();
  expect(signature('|-damage|p2a: Rival|22/100 brn')).toEqual(signature('|-damage|p2a: Rival|23/100 brn'));
  expect(signature('|-damage|p2a: Rival|22/100 brn')).not.toEqual(signature('|-damage|p2a: Rival|0 fnt'));
});

test('an outstanding CTS answer expires on cancel, timeout, superseding request or room close',async()=>{
  const b=make(job(53781));
  const input:Decision={...structuredClone(view(b,'p1')),turn:0,requestId:11,room:'battle-regmd-test'};
  const answers:AdviceAnswer[]=[];
  let time=0;
  const waiters:(()=>void)[]=[];
  const session=new AdviceSession({name:'test',preview:'P2',history:24,temperature:0,previewTemp:0},
    async()=>{await new Promise<void>(resolve=>waiters.push(resolve));return {logits:Array.from({length:360},(_,i)=>-i),value:.55}},
    indexCatalog([]),()=>time);
  const newJob=(requestId:number)=>session.decide({...input,requestId},13,x=>answers.push(x));
  const a=newJob(11), c=newJob(12);
  waiters.shift()!();expect(await a).toBe(false);
  waiters.shift()!();expect(await c).toBe(true);
  expect(session.valid(answers[0])).toBe(true);
  const d=newJob(13);session.cancel(input.room,input.side,13);
  waiters.shift()!();expect(await d).toBe(false);
  expect(session.valid(answers[0])).toBe(false);
  await expect(newJob(11)).rejects.toThrow();
  const e=newJob(14);time=3000;
  waiters.shift()!();expect(await e).toBe(false);
  const f=newJob(15);session.close(input.room,input.side);
  waiters.shift()!();expect(await f).toBe(false);
  expect(answers.length).toBe(1);
});

test('all Champions public health intervals contain the simulator HP including colored status bars',()=>{
  const b=make(job(5763));
  const mon=b.p1.pokemon[0];
  let tested=0, legacyMiss=0;
  for(let max=100;max<=300;max++){
    mon.maxhp=max;
    for(let n=1;n<=max;n++){
      mon.hp=n;
      mon.status=n%2?'brn':'';
      const {shared}=mon.getHealth();
      const {lo,hi,status}=publicHealth(shared);
      if(!(lo<=n/max&&hi>=n/max&&mon.status===status))throw Error('Incorrect interval '+shared);
      legacyMiss+=Number(Number.parseInt(shared,10)/100<n/max);
      tested++;
    }
  }
  expect(tested).toBe(40200);
  expect(legacyMiss).toBeGreaterThan(30000);
  expect(publicHealth('50/100y psn')).toEqual({lo:.5,hi:.5,status:'psn'});
  expect(publicHealth('20/100y par')).toEqual({lo:.2,hi:.21,status:'par'});
  expect(publicHealth('1/100').lo).toBe(0);
  expect(publicHealth('100/100').lo).toBe(1);
  expect(()=>publicHealth('30/100r')).toThrow();
  expect(()=>publicHealth('163/245')).toThrow();
  const source=make(job(1123));
  advance(source,[['p1','team 1432'],['p2','team 4231']]);
  const v=view(source,'p1');
  const old=buildFeatures(v,clientView(v),indexCatalog([])).input;
  const newInput=buildFeatures(v,clientView(v),indexCatalog([]),24,true).input;
  expect(newInput.tokens).not.toEqual(old.tokens);
  expect(newInput.links).toEqual(old.links);
  expect(withRanges(newInput).vocabHash).toBe(championsPhysics);
  expect(withRanges(old).vocabHash).toBe(physicsHash);
});

test('Illusion reveal retains the current public bar, status and actual moves only',()=>{
  const state=observe(['|switch|p2a: Mask|Garchomp, L50|100/100','|move|p2a: Mask|Protect|p2a: Mask',
    '|switch|p2a: Other|Arcanine, L50|100/100','|switch|p2a: Mask|Garchomp, L50|100/100',
    '|move|p2a: Mask|Taunt|p1a: Ace','|-enditem|p2a: Mask|Focus Sash','|-boost|p2a: Mask|spa|1',
    '|-damage|p2a: Mask|1/100 brn','|replace|p2a: Tricky|Zoroark, L50','|-end|p2a: Tricky|Illusion']);
  const mon=state.slots.get('p2a')!;
  expect([mon.lo,mon.hi,mon.status,mon.boosts.spa,mon.item,mon.consumed]).toEqual([0,.02,'brn',1,'focussash',true]);
  expect([...mon.moves]).toEqual(['taunt']);
  expect([...state.mons.get('p2:Mask')!.moves]).toEqual(['protect']);
});

test('offline projection works without a Battle, for every seat and preview',()=>{
  const b=make(job(38123));
  for(const seat of ['p1','p2'] as const) {
    const obs=structuredClone(view(b,seat));
    expect(clientView(obs)).toEqual(ctsMenu(b,seat));
    expect(clientView(obs)).toHaveLength(360);
    for(const l of ['|split|p1','|request|{}','|showteam|p2|secret','|sentchoice|move 1'])
      expect(()=>clientView({...obs,log:[...obs.log,l]})).toThrow();
  }
  advance(b,[['p1','team 1432'],['p2','team 4231']]);
  const v=structuredClone(view(b,'p1'));
  expect(clientView(v)).toEqual(ctsMenu(b,'p1',true));
  const saved=JSON.stringify(v);
  b.p2.active[0].hp=1;
  b.p2.active[0].item='sitrusberry';
  b.p2.active[0].moveSlots[0].id='protect';
  b.p2.pokemon.reverse();
  expect(clientView(v)).toEqual(clientView(view(b,'p1')));
  expect(JSON.stringify(v)).toBe(saved);
  const r=v.request;
  r.forceSwitch=[true,true];
  r.side.pokemon[3].condition='0 fnt';
  expect(requestMenu(r)).toEqual(['pass, switch 3','switch 3, pass']);
  r.side.pokemon[3].condition='8/100';
  expect(requestMenu(r)).toEqual(['switch 3, switch 4','switch 4, switch 3']);
  r.forceSwitch=[false,true];
  expect(requestMenu(r)).toEqual(['pass, switch 3','pass, switch 4']);
});

test('counterstrategy uses frozen responses on a fresh matrix',()=>{
  const fit=[{weight:1,prior:[.5,.5],values:[[1,0],[0,1]]}];
  const fresh=[{weight:1,prior:[.5,.5],values:[[0,1],[1,0]]}];
  const counter=auditResponse(fit,fresh,[1,0]);
  expect(counter.replies).toEqual([1]);
  expect(counter.score).toBe(1);
  expect(counter.loss).toBe(-.5);
  expect(auditResponse(fit,fresh,[.5,.5]).score).toBe(.5);
  expect(()=>auditResponse(fit,[],[1,0])).toThrow();
});
test('every side/source/phase combination appears equally often',()=>{
  const rows=Array.from({length:24},(_,i)=>JSON.stringify(allocation(300000+i)));
  expect(new Set(rows).size).toBe(24);
});
test('switch coverage changes only one alternative at equal cost',()=>{
  const cmds=['move 1, move 1','move 2, move 1','move 1, move 2','move 2, move 2','switch 3, move 1','move 1, switch 4'];
  for(let seed=0;seed<64;seed++){
    const {expanded,control,changed}=alternatives(cmds,0,[.4,.2,.2,.2,0,0],seed);
    expect(control).toEqual([0,1,2,3]);
    expect(expanded.length).toBe(control.length);
    expect([1,2]).toContain(changed);
    expect(changeMask(cmds[0],cmds[expanded[changed]])).toBe(changed);
    expect(isSwitch(cmds[expanded[changed]])).toBe(true);
    expect(new Set(expanded).size).toBe(4);
  }
  expect(alternatives(cmds.slice(0,4),0,[1,0,0,0],7).changed).toBe(-1);
});
test('lotteries do not depend on execution order, reject malformed policies',()=>{
  const p=probabilities([1,2,3]);
  const codes=[23,75,324,15];
  const draw=(s:number)=>sample(p,randomAt(s,3,200));
  expect(codes.map(draw)).toEqual([...codes].reverse().map(draw).reverse());
  expect(probabilities([1,2,3],0)).toEqual([0,0,1]);
  expect(()=>probabilities([1,NaN])).toThrow();
});
test('teacher proposals preserve budget, swap coverage and paired response weights',()=>{
  const cmds=['move 1 1, move 1','move 2 2, move 1','move 1 1, move 2 2','move 2 1, move 2 1','switch 3, move 1','move 1 1, move 2 1'];
  const {indices,top,control,proposed}=contrasts(cmds,0,[.4,.2,.2,.2,0,0],[.1,0,0,0,0,.9],8);
  expect(new Set(indices).size).toBe(5);
  expect(control).toHaveLength(proposed.length);
  expect(proposed).toContain(4);
  expect(proposed).toContain(top);
  expect(proposed[0]).toBe(0);
  expect(responses([],0)).toEqual([{index:-1,weight:1}]);
  expect(responses([.8,.15,.05],.9).map(r=>r.weight)).toEqual([.8,.15,.05]);
  expect(responses([.8,.15,.025,.025],.9)).toEqual([{index:1,weight:1}]);
  expect(category(cmds[2],cmds[5])).toMatchObject({actor:2,target:true,focus:true,mega:false});
});
test('frozen older networks can use a request-only adapter with no simulator objects',()=>{
  const pair=job(307);
  for(const [i,p] of pair.teams[0].entries()){
    p.ability=['Blaze','Overgrow','Torrent','Static','Cursed Body','Immunity'][i];
    p.moves=['Protect'] as unknown as typeof p.moves;
  }
  const b=make(pair);
  const client=new LegacyClient(),encode=eliteEncoder([]);
  const preview=structuredClone(view(b,'p1'));
  expect(client.encode(preview,clientView(preview),encode).actions.length).toBe(360);
  expect(advance(b,[['p1','team 1436'],['p2','team 1234']])).toBeUndefined();
  const current=()=>structuredClone(view(b,'p1'));
  const project=()=>pack(client.encode(current(),clientView(current()),encode));
  const a=project();
  b.p1.active[0].volatiles.secret={id:'secret'};
  b.p2.pokemon[0].hp--;b.p2.pokemon[0].maxhp++;
  b.p2.pokemon[0].storedStats.atk+=25;b.p2.pokemon[0].item='leftovers';
  b.p2.pokemon[2].moveSlots[0].id='encore';
  [b.p2.pokemon[2],b.p2.pokemon[3]]=[b.p2.pokemon[3],b.p2.pokemon[2]];
  expect(project()).toEqual(a);
  expect(()=>new LegacyClient().encode(current(),clientView(current()),encode)).toThrow('Missing own preview');
  const leaked={...current(),log:[...current().log,'|showteam|p2|secret']};
  expect(()=>client.encode(leaked,clientView(current()),encode)).toThrow();
});
test('packed observation includes all menu items without leaking hidden stats',()=>{
  const b=make(job());
  advance(b,[['p1','team 1234'],['p2','team 1234']]);
  const encode=eliteEncoder([]);
  const pos=()=>pack(encode(b,'p1',menu(b,'p1')));
  const a=pos();
  for(const mon of b.p2.pokemon){
    mon.item='leftovers'; mon.storedStats.spe+=8;mon.hp--;mon.maxhp+=1;
  }
  expect(pos()).toEqual(a);
  expect(Buffer.from(a.packed,'base64').length).toBe((a.stateLength+menu(b,'p1').length)*104);
});
test('public weather, slot moves, boosts, conditions and health survive a long history',()=>{
  const lines=['|turn|1','|switch|p1a: Me|Staraptor, L50|100/100','|switch|p2a: Rival|Tyranitar, L50|100/100',
    '|switch|p2b: Ally|Garchomp, L50|100/100','|-weather|RainDance','|-boost|p1a: Me|atk|2','|-boost|p2a: Rival|def|3',
    '|-swapboost|p2a: Rival|p1a: Me|atk, spa|[from] move: Power Swap','|turn|2','|-weather|RainDance|[upkeep]',
    '|-copyboost|p2b: Ally|p2a: Rival|[from] move: Psych Up','|swap|p2b: Ally|0|[from] move: Ally Switch',
    '|-damage|p2b: Rival|46/100 brn','|move|p2b: Rival|Taunt|p1a: Me','|-sidestart|p2: Other|move: Tailwind',
    '|turn|3','|-weather|RainDance|[upkeep]'];
  const state=observe(lines);
  expect(state.field.get('weather/raindance')).toBe(1);
  expect(state.field.get('p2/tailwind')).toBe(2);
  expect(state.slots.get('p2a')!.boosts.def).toBe(3);
  expect(state.slots.get('p2b')!.boosts.atk).toBe(2);
  expect(state.slots.get('p2b')!.lo).toBe(.46);
  expect(state.slots.get('p2b')!.hi).toBe(.47);
  expect(observe(lines,false).slots.get('p2b')!.hi).toBe(.46);
  expect(state.slots.get('p2b')!.moves.has('taunt')).toBe(true);
  expect(observe([...lines,'|-weather|none']).field.has('weather/raindance')).toBe(false);
  expect(()=>observe([...lines,'|-damage|p2b: Rival|12/321'])).toThrow();
  expect(()=>observe([...lines,'|showteam|p2|secret'])).toThrow();
});
test('a public bench revival has no active slot until a subsequent switch',()=>{
  const before=['|turn|1','|switch|p2a: Gone|Gengar, L50|100/100','|faint|p2a: Gone',
    '|switch|p2a: Present|Venusaur, L50|88/100','|turn|2'];
  const log=[...before,'|-heal|p2: Gone|49/100|[from] move: Revival Blessing'];
  expect(observe(before,true,true).mons.get('p2:Gone')?.fainted).toBeTrue();
  expect(observe(log,true,false).mons.get('p2:Gone')?.fainted).toBeTrue();
  const out=observe(log,true,true);
  expect(out.mons.get('p2:Gone')).toMatchObject({lo:.49,hi:.50,slot:-1,fainted:false});
  expect(out.slots.get('p2a')?.name).toBe('Present');
  const active=observe([...log,'|switch|p2b: Gone|Gengar, L50|49/100','|-damage|p2b: Gone|31/100'],true,true);
  expect(active.slots.get('p2b')).toMatchObject({lo:.31,hi:.32,slot:1});
  expect(observe(['|-heal|p2: Hidden|46/100'],true,true).mons.size).toBe(0);
});
test('new encoding separates Taunt and Thunder Punch; identities and requests are CTS-only',()=>{
  const b=make(job());
  expect(advance(b,[['p1','team 1234'],['p2','team 1234']])).toBeUndefined();
  const cmds=ctsMenu(b,'p1');
  const pos=(battle:Battle)=>buildFeatures(view(battle,'p1'),ctsMenu(battle,'p1'),indexCatalog([])).input;
  const a=pos(b);
  expect(tag('moves','taunt')).not.toBe(tag('moves','thunderpunch'));
  expect(replyId('taunt')).not.toBe(replyId('thunderpunch'));
  const links=Buffer.from(a.links,'base64');
  expect(new Set(cmds.map((_,j)=>links.subarray(j*32,j*32+32).toString('base64'))).size).toBe(cmds.length);
  const clone=Battle.fromJSON(structuredClone(b.toJSON()));
  for(const mon of clone.p2.pokemon){
    mon.maxhp+=8;mon.hp-=1;mon.item='sitrusberry';mon.ability='shadowtag';mon.storedStats.spe+=8;
    mon.set.moves[0]='Spore';mon.moveSlots[0].id='spore';
  }
  [clone.p2.pokemon[2],clone.p2.pokemon[3]]=[clone.p2.pokemon[3],clone.p2.pokemon[2]];
  clone.log.push('|split|p2','|-damage|p2a: Ludicolo|132/198','');
  expect(ctsMenu(clone,'p1')).toEqual(cmds);
  expect(pos(clone)).toEqual(a);
  clone.log.push('|move|p2a: Ludicolo|Surf|p1a: Charizard');
  expect(pos(clone).tokens).not.toBe(a.tokens);
});
test('opponent labels exclude interrupted, triggered and ambiguous events',()=>{
  expect(observedReplies(['|cant|p2a: A|flinch','|move|p2b: B|Surf|p1a: X|[from] move: Sleep Talk'],'p1')).toEqual([null,null]);
  expect(observedReplies(['|switch|p2a: A|Ditto|100/100','|move|p2b: B|Protect|p2b: B'],'p1')).toEqual(['switch','protect']);
  expect(observedReplies(['|move|p1a: X|Roar|p2a: Y','|drag|p2a: Z|Tauros|100/100'],'p1')).toEqual([null,null]);
});
test('Showdown decides target legality even at an empty slot',()=>{
  const b=make(job());advance(b,[['p1','team 1234'],['p2','team 1234']]);
  b.p2.active[1].fainted=true;b.p2.active[1].hp=0;
  const cmd='move 2 2, move 1';
  expect(ctsMenu(b,'p1')).toContain(cmd);
  expect(b.choose('p1',cmd)).toBe(true);
});
test('a possibly trapped player cannot test against the hidden trap',()=>{
  const b=make(job());advance(b,[['p1','team 1234'],['p2','team 1234']]);
  const complete=ctsMenu(b,'p1');
  expect(ctsMenu(b,'p1',true)).toEqual(complete);
  b.p1.activeRequest.active[0].maybeTrapped=true;
  expect(()=>ctsMenu(b,'p1')).toThrow();
  const before=JSON.stringify(b.p1.activeRequest);
  b.p1.active[0].trapped=true;
  const blind=ctsMenu(b,'p1',true);
  expect(blind).toEqual(complete);
  expect(JSON.stringify(b.p1.activeRequest)).toBe(before);
  expect(blind).toContain('switch 3, move 1');
  expect(b.choose('p1','switch 3, move 1')).toBe(false);
  expect(b.p1.activeRequest.active[0].trapped).toBe(true);
  expect(ctsMenu(b,'p1',true)).not.toContain('switch 3, move 1');
});
test('a sole move targeting a vacant ally slot still gives a legal choice',()=>{
  const pair=job();
  pair.teams[0][1].moves=['Helping Hand','Protect','Taunt','Thunder Punch'];
  const b=make(pair);
  advance(b,[['p1','team 1234'],['p2','team 1234']]);
  for(const k of [0,2,3]){
    b.p1.pokemon[k].hp=0;b.p1.pokemon[k].fainted=true;
    b.p1.activeRequest.side.pokemon[k].condition='0 fnt';
  }
  for(const m of b.p1.activeRequest.active[1].moves.slice(1))m.disabled=true;
  expect(ctsMenu(b,'p1')).toEqual(['pass, move 1 -1']);
  expect(b.choose('p1','pass, move 1 -1')).toBe(true);
});
test('only an updated public-to-owner request enables a legal retry on the same turn',async()=>{
  const b=make(job());advance(b,[['p1','team 1234'],['p2','team 1234']]);
  b.p1.activeRequest.active[0].maybeTrapped=true;
  const before=ctsMenu(b,'p1',true);
  b.p1.active[0].trapped=true;
  const submitted:string[]=[];
  const out=await resolveChoice(b,'p1',before,async (menu,attempt)=>{
    const command=attempt?'move 1, move 1':'switch 3, move 1';
    submitted.push(command);
    if(attempt)expect(menu).not.toContain('switch 3, move 1');
    return {command,mode:'policy'};
  },true);
  expect(out.error).toBeUndefined();
  expect(out.refusals.length).toBe(1);
  expect(out.refusals[0].updated).toBe(true);
  expect(submitted).toHaveLength(2);
  expect(b.turn).toBe(1);
  expect(advance(b,[['p1',out.result.command],['p2','move 1, move 1']])).toBeUndefined();
  expect(b.turn).toBe(2);
  const bad=await resolveChoice(b,'p1',['switch 7, switch 7'],async()=>({command:'switch 7, switch 7',mode:'policy'}),true);
  expect(bad.error).toBeTruthy();
  expect(bad.refusals.length).toBe(1);
  expect(bad.refusals[0].updated).toBe(false);
});
test('new preview inputs contain no private opposing moves or stats',()=>{
  const b=make(job());
  const v=()=>view(b,'p1');
  const x=previewPosition(v());
  b.p2.pokemon[3].storedStats.atk+=45;
  b.p2.pokemon[3].item='lifeorb';
  b.p2.pokemon[1].moveSlots[0].id='thunderbolt';
  expect(previewPosition(v())).toEqual(x);
  const altered=structuredClone(v());
  altered.request.side.pokemon[0].moves[0]='thunderbolt';
  expect(previewPosition(altered).tokens).not.toBe(x.tokens);
  expect(()=>previewPosition({...v(),log:[...v().log,'|turn|1']})).toThrow();
});
test('Showdown endpoints use public hypotheses and never change legal commands',()=>{
  const pair=job(11,team,['Venusaur',...other.slice(1)]);
  pair.teams[0][0].moves=['Flamethrower','Tackle','Taunt','Thunder Punch'];
  const b=make(pair);
  advance(b,[['p1','team 1234'],['p2','team 1234']]);
  const encode=()=>buildFeatures(view(b,'p1'),ctsMenu(b,'p1'),indexCatalog([])).input;
  const original=encode();
  const stats=probeStats(),calc=withRanges(original,stats);
  expect(calc.vocabHash).toBe(physicsHash);
  expect(calc.links).toEqual(original.links);
  expect(stats.computed).toBeGreaterThan(0);
  const raw=Buffer.from(calc.tokens,'base64');
  const fields=new Int16Array(raw.buffer,raw.byteOffset,raw.byteLength/2);
  const first=Array.from(fields.subarray(116,120));
  expect(first[0]).toBe(1+Math.round(110*4096/155));
  expect(first[1]).toBe(1+Math.round(132*4096/155));
  b.p2.active[0].storedStats.spd+=100;
  b.p2.active[0].hp=4;
  b.p2.active[0].ability='flashfire';
  expect(withRanges(encode())).toEqual(calc);
  expect(()=>withRanges(calc)).toThrow();
});
test('paired sensitivity groups rosters with five shared base species',()=>{
  const b=['Ninetales','Raichu','Tauros','Persian','Magmar','Dragonite'];
  const a=[...team.slice(0,5),'Dugtrio'];
  const c=clusters([job(),job(2,a,b)]);
  expect([c.count,c.max]).toEqual([1,2]);
});
test('one strategy spans hidden worlds and a counter cannot observe our lottery',()=>{
  const game={weight:1,prior:[.9,.1],values:[[1,0],[0,1]]};
  const mixed=solve([game],[.9,.1],400);
  expect(mixed.policy[0]).toBeCloseTo(.5,2);
  expect(mixed.worst).toBeGreaterThan(.49);
  expect(payoff([game],[1,0]).worst).toBe(0);
  const indistinguishable=solve([{weight:.5,values:[[1],[0]],prior:[1]},
    {weight:.5,values:[[0],[1]],prior:[1]}],[.8,.2],200);
  expect(indistinguishable.fixed).toBeCloseTo(.5,8);
  expect(()=>solve([{...game,values:[[1,NaN],[0,1]]}],[1,1])).toThrow();
});
test('a late refinement is invalid outside the same room, side and request',()=>{
  const b=make(job());advance(b,[['p1','team 1234'],['p2','team 1234']]);
  const v=view(b,'p1'),key=binding('room1','p1',12,v),opts=ctsMenu(b,'p1');
  expect(acceptRefinement(key,key,opts,opts[0])).toBe(opts[0]);
  expect(acceptRefinement(key,binding('room1','p1',13,v),opts,opts[0])).toBeNull();
  expect(acceptRefinement(key,binding('room2','p1',12,v),opts,opts[0])).toBeNull();
  expect(acceptRefinement(key,key,opts,'team 1234')).toBeNull();
  expect(()=>binding('room1','p2',12,v)).toThrow();
});
test('human auxiliary encoder masks unavailable private features and rejects team sheets',()=>{
  const b=make(job());
  advance(b,[['p1','team 1234'],['p2','team 1234']]);
  const log=view(b,'p1').log;
  const p=humanPosition(log,'p1',indexCatalog([]));
  const old=Buffer.from(p.tokens,'base64');
  b.p1.active[0].storedStats.atk+=45;
  b.p2.active[1].storedStats.def+=33;
  expect(humanPosition(view(b,'p1').log,'p1',indexCatalog([])).tokens).toEqual(p.tokens);
  const tokens=new Int16Array(old.buffer,old.byteOffset,old.byteLength/2);
  expect([...tokens.slice(40+27,40+33)]).toEqual([0,0,0,0,0,0]);
  expect(()=>humanPosition([...log,'|showteam|p2|secret'],'p1',indexCatalog([]))).toThrow();
});
test('checking Revival Blessing choices does not consume Showdown’s request',()=>{
  const pair=job();
  pair.teams[0][1].moves=['Revival Blessing','Protect','Taunt','Thunder Punch'];
  const b=make(pair);
  advance(b,[['p1','team 1234'],['p2','team 1234']]);
  b.p1.pokemon[2].hp=0;b.p1.pokemon[2].fainted=true;
  expect(advance(b,[['p1','move 1, move 1'],['p2','move 1, move 1']])).toBeUndefined();
  expect(b.p1.activeRequest.forceSwitch).toEqual([false,true]);
  const legal='pass, switch 3';
  expect(ctsMenu(b,'p1')).toEqual([legal]);
  expect(tryChoice(b.p1,legal)).toBeUndefined();
  expect(ctsMenu(b,'p1')).toEqual([legal]);
  expect(advance(b,[['p1',legal]])).toBeUndefined();
  expect(b.p1.pokemon[2].hp).toBeGreaterThan(0);
});
