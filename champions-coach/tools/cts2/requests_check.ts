/** Independent menu check on saved, non-held-out games only. */
import { existsSync,mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { make,advance,terminalScore,stageOf } from './policy';
import { readSplit } from './schedule';
import { view,ctsMenu,uncertainRequest,reviving } from './menu';
import { clientView } from './requests';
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
const extraSplit=/^train[0-9]{2}$/.test(split)&&read(join(runPath(plan),'schedule-index.json')).splits[split]?.tag==='train';
if(!teach||!['teacher','train','replica'].includes(split)&&!extraSplit||hash(join(folder,'manifest.json'))!==end.manifest||
   !Number.isSafeInteger(count)||count<=0||count>meta.config.count)throw Error('Invalid audit');
const pairs=readSplit(plan,split).slice(offset,offset+count);
mkdirSync(dir);
const code=snapshot(dir,[...commonFiles,...['requests_check.ts','requests.ts','policy.ts','menu.ts','schedule.ts'].map(f=>'tools/cts2/'+f)]);
const stats={attempts:0,complete:0,actions:0,menus:0,unseen:0,refused:0,missing:0,extra:0,mismatch:0,order:0,supervised:0,
              events:{} as Record<string,number>,
              phases:{} as Record<string,number>,issues:{} as Record<string,number>};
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
      for(const [seat,cmd] of commands) {
        const obs=view(b,seat);
        const q=structuredClone(obs);
        const stage=obs.request.teamPreview?'preview':reviving(obs.request)?'revival':
          uncertainRequest(obs.request)?'blind':stageOf(b.turn,b[seat].requestState);
        const before=JSON.stringify(q);
        const live=clientView(q);
        if(JSON.stringify(q)!==before)throw Error('Projection modified its own input');
        const expected=ctsMenu(b,seat,uncertainRequest(obs.request));
        const l=new Set(live),r=new Set(expected);
        stats.menus++;
        stats.phases[stage]=(stats.phases[stage]??0)+1;
        stats.actions+=l.size;
        if(meta.config.both&&!obs.request.teamPreview&&live.length>1){
          const sample=(seat===t.side?t.rows:t.other?.rows)?.find(r=>r.step===k);
          if(!sample||sample.command!==cmd||sample.legal!==l.size||!sample.actor||
            !(sample.actor.probability>0&&sample.actor.probability<=1))throw Error('Missing matching actor');
          const mass=live.reduce((s,c)=>s+(sample.policy[c]??0),0);
          if(!Number.isFinite(mass)||Math.abs(mass-1)>1.e-4)throw Error('Incomplete teacher support');
          const cfg=seat===t.side?meta.config.arms[0]:meta.config.opponent;
          if(cfg.name!==sample.actor.name)throw Error('Actor identity mismatch');
          if(cfg.kind==='open'){
            const prob=cfg.temp===0?1:sample.policy[cmd]/mass;
            if(!(Math.abs(prob-sample.actor.probability)<1.e-6))throw Error('Observed action probability mismatch');
          }
          stats.supervised++;
        }
        if(!l.has(cmd))stats.unseen++;
        if(!r.has(cmd))stats.refused++;
        if(l.size!==live.length||r.size!==expected.length)throw Error('Ambiguous menu');
        const missing=expected.filter(x=>!l.has(x)),extra=live.filter(x=>!r.has(x));
        if(missing.length||extra.length){
          stats.mismatch++;
          stats.issues[stage]=(stats.issues[stage]??0)+1;
          stats.extra+=extra.length;stats.missing+=missing.length;
          if(stats.mismatch<=12)save(join(dir,'issue-'+stats.mismatch+'.json'),{id:rec.id,k,stage,cmd,request:obs.request,missing,extra});
        }else if(!live.every((s,i)=>s===expected[i]))stats.order++;
      }
      if(advance(b,commands))throw Error('Recorded command rejected');
    }
    if(!b.ended||terminalScore(b,t.side)!==g.score)throw Error('Outcome changed');
    const kinds=new Set(viewEvents(extractChannelMessages(b.log.join('\n'),[0])[0]));
    for(const kind of kinds)stats.events[kind]=(stats.events[kind]??0)+1;
  }
  save(join(dir,'progress.json'),stats);
  if(stats.attempts===count)break;
}
function viewEvents(log:string[]){
  const found=[] as string[];
  for(const s of log){
    const [,kind='',who='',value='']=s.split('|');
    if(['-copyboost','-swapboost','-transform','-clearallboost','-swapsideconditions','-formechange',
        'detailschange','swap','replace','-sethp','-cureteam'].includes(kind))found.push(kind);
    if(kind==='-weather'&&value==='[upkeep]')found.push('weather-upkeep');
    if(kind==='-heal'&&/^p[12]: /.test(who))found.push('bench-heal');
    if(kind==='-start'&&['typechange','typeadd'].includes(value))found.push(value);
  }
  return found;
}
if(stats.attempts!==count)throw Error('Wrong count');
const ok=!stats.mismatch&&!stats.order&&!stats.unseen&&!stats.refused;
save(join(dir,'complete.json'),{source,original:hash(join(folder,'complete.json')),stats,code,ok});
verify();
console.log(stats);
if(!ok)process.exitCode=1;
