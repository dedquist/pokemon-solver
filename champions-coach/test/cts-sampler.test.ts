import {test as check} from 'bun:test';
import {allocate,groups,rarity,StartSampler} from '../tools/u111_sampler';
import assert from 'node:assert/strict';
check('visible strata, quota and deterministic weighted draws',()=>{
const seed=1112026;
const test=new StartSampler<number>(seed,0);
const valid=['move','move/'+test.group,'move/active/2v2'];
assert.equal(rarity(new Set([...valid,'screens','own/status','own/boost'])),3);
test.offer(0,new Set(['replacement']),()=>assert.fail());
test.offer(1,new Set([...valid.slice(0,2),'move/active/2v0']),()=>assert.fail());
test.offer(2,new Set(valid),()=>42);
assert.throws(()=>test.offer(2,new Set(valid),()=>1));
const pick=test.finish()!;
assert.equal(pick.payload,42);
assert.throws(()=>test.finish());
assert.throws(()=>allocate(seed,[pick,pick],1));
assert.equal(allocate(seed,[pick],2).reduce((s,g)=>s+g.missing,0),5);
assert.equal(new StartSampler(seed,1).finish(),null);
let boosted=0;
for(let id=0;id<4096;id++){
  const sample=new StartSampler<number>(seed,id);
  const base=['move','move/'+sample.group,'move/active/1v1'];
  sample.offer(0,new Set(base),()=>0);
  sample.offer(1,new Set([...base,'screens']),()=>1);
  boosted+=sample.finish()!.payload;
}
assert(Math.abs(boosted/4096-.75)<.025);
});
