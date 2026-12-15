/** Replay matched CTS teacher commands against both protocol enumerators.
 * Older D1 did not store unmatched commands, so this is a controlled reproduction
 * of the mechanism on saved traces, not a reconstruction of every D1 omission.
 */
import { existsSync,mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { advance,make,menu,terminalScore } from './policy';
import { ctsMenu,reviving,uncertainRequest } from './menu';
import { readSplit } from './schedule';
import { hash,save,read,runPath,snapshot,commonFiles,verify } from './io';
import type { Played } from './arena-worker';

const [id,source,num]=Bun.argv.slice(2);
const count=Number(num);
const folder=runPath(source),dir=runPath(id);
if(existsSync(dir))throw Error('Already exists');
verify();
const end=read(join(folder,'complete.json'));
const meta=read(join(folder,'manifest.json'));
const {plan,split,offset,teach}=meta.config;
if(!teach||split!=='teacher'||hash(join(folder,'manifest.json'))!==end.manifest||
   !Number.isSafeInteger(count)||count<=0||count>meta.config.count)throw Error('Invalid audit');
const pairs=readSplit(plan,split).slice(offset,offset+count);
mkdirSync(dir);
const stats={attempts:0,complete:0,eligible:0,oldEligible:0,oldMatched:0,newMatched:0,mass:0,
              oldMissing:0,unavailable:0,excluded:0,causes:{} as Record<string,number>};
for(const item of end.parts){
  const file=join(folder,'parts',item.file);
  if(hash(file)!==item.hash)throw Error('Modified record');
  for(const rec of read(file).rows as Played[]){
    if(stats.attempts===count)break;
    const pair=pairs[stats.attempts++];
    if(rec.seed!==pair.seed)throw Error('Wrong order');
    const g=rec.games[0][0];
    const t=g.teacher;
    if(!t||g.score===null)continue;
    if(g.hash!==Bun.CryptoHasher.hash('sha256',JSON.stringify(t.trace),'hex'))throw Error('Changed trace');
    stats.complete++;
    const b=make(pair);
    for(const [k,commands] of t.trace.entries()){
      const target=t.rows.find(r=>r.step===k);
      if(target){
        const seat=t.side;
        const req=b[seat].activeRequest;
        const blind=uncertainRequest(req);
        const modern=ctsMenu(b,seat,blind);
        stats.eligible++;
        stats.newMatched+=Number(modern.includes(target.command));
        stats.mass+=Number(Math.abs(modern.reduce((s,p)=>s+(target.policy[p]??0),0)-1)<1.e-4);
        if(blind||reviving(req))stats.excluded++;
        else{
          const old=menu(b,seat);
          if(old.length<=1)stats.unavailable++;
          else{
            stats.oldEligible++;
            if(old.includes(target.command))stats.oldMatched++;
            else{
              stats.oldMissing++;
              const empty=target.command.split(', ').some(p=>{
                const loc=p.startsWith('move ')?Number(p.split(' ').slice(2).find(n=>/^-?\d+$/.test(n))??0):0;
                if(!loc)return false;
                const defender=loc>0?(seat==='p1'?b.p2:b.p1):b[seat];
                const mon=defender.active[Math.abs(loc)-1];
                return !mon||mon.fainted;
              });
              const reason=empty?'vacant-target':req.forceSwitch?'forced-replacement':
                target.command.includes('mega')?'other-mechanic':'other-protocol';
              stats.causes[reason]=(stats.causes[reason]??0)+1;
            }
          }
        }
      }
      if(advance(b,commands))throw Error('Recorded command rejected');
    }
    if(!b.ended||terminalScore(b,t.side)!==g.score)throw Error('Outcome changed');
  }
  if(stats.attempts===count)break;
}
if(stats.attempts!==count)throw Error('Wrong count');
save(join(dir,'complete.json'),{source,original:digest(),stats,code:snapshot(dir,[...commonFiles,...['mapping.ts','policy.ts','menu.ts','schedule.ts'].map(f=>'tools/cts2/'+f)])});
function digest(){return hash(join(folder,'complete.json'))}
console.log(stats);
