/** Offline CTS feature extraction. No future event or opposing choice is part of Input. */
import { existsSync, mkdirSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { make, advance, terminalScore } from './policy';
import { view, ctsMenu, uncertainRequest } from './menu';
import { buildFeatures, indexCatalog, labels, version, vocab, vocabHash, healthVersion, type Input } from './features';
import { championsPhysics,withRanges,physicsVersion,probeStats } from './physics';
import { observe } from './public';
import { commonFiles, hash, read, runPath, save, seal, snapshot, status, verify } from './io';
import type { Pair } from './schedule';
import type { Played } from './arena-worker';

export const featureFiles=['policy.ts','menu.ts','public.ts','features.ts'];
const files=[...commonFiles,...[...featureFiles,'prepare.ts'].map(f=>'tools/cts2/'+f)];
export function prepareGame(pair:Pair,game:Played['games'][number][number],catalog:ReturnType<typeof indexCatalog>,
  history:number,write:(input:Input,policy:number[],meta:Record<string,unknown>)=>void,champions=false,benchUpdates=false){
  const t=game.teacher;
  if(!t||game.score===null)return {raw:0,kept:0,unmatched:0,ambiguous:0};
  const b=make(pair);
  const seat=t.side;
  const snapshots=[];
  let raw=0,unmatched=0,ambiguous=0;
  if(Bun.CryptoHasher.hash('sha256',JSON.stringify(t.trace),'hex')!==game.hash)throw Error('Corrupt trace');
  for(const [step,commands] of t.trace.entries()){
    const supervisor=t.rows.find(r=>r.step===step);
    const offset=b.log.length;
    let pending;
    if(supervisor){
      raw++;
      if(commands.find(([player])=>player===seat)?.[1]!==supervisor.command)throw Error('Teacher intent mismatch');
      const cmds=ctsMenu(b,seat,uncertainRequest(b[seat].activeRequest));
      const selected=cmds.indexOf(supervisor.command);
      const targets=cmds.map(cmd=>supervisor.policy[cmd]??0);
      if(!targets.every(x=>Number.isFinite(x)&&x>=0))throw Error('Nonfinite teacher distribution');
      const total=targets.reduce((a,b)=>a+b,0);
      if(total>1.0001)throw Error('Duplicate legal action');
      const actor=supervisor.actor;
      if(actor&&(!(actor.probability>0&&actor.probability<=1)||!(actor.value>=0&&actor.value<=1)))
        throw Error('Invalid student probability or value');
      if(selected<0||total<.999||(!actor&&targets[selected]<=0))unmatched++;
      else{
        const v=view(b,seat);
        const position=buildFeatures(v,cmds,catalog,history,champions,benchUpdates);
        const buf=Buffer.from(position.input.links,'base64');
        const unique=new Set(cmds.map((_,j)=>buf.subarray(j*32,j*32+32).toString('base64')));
        if(unique.size!==cmds.length)ambiguous++;
        else pending={position,step,selected,actor,targets:targets.map(x=>x/total),forced:!!v.request.forceSwitch,
          phase:supervisor.phase,value:supervisor.value};
      }
    }
    const error=advance(b,commands);
    if(error)throw Error('Replay rejected '+error);
    if(pending) {
      const after=extractChannelMessages(b.log.slice(offset).join('\n'),[0])[0];
      snapshots.push({...pending,after});
    }
  }
  if(!b.ended||terminalScore(b,seat)!==game.score||raw!==t.rows.length)throw Error('Changed terminal result');
  const end=observe(extractChannelMessages(b.log.join('\n'),[0])[0],champions,benchUpdates);
  for(const {position,after,targets,forced,step,phase,value,selected,actor} of snapshots) {
    const {next,sets}=labels(position,seat,after,end,forced);
    write(position.input,targets,{pair:pair.seed,seat,step,selected,phase,y:game.score,teacher:value,next,compatible:sets,actor});
  }
  return {raw,kept:snapshots.length,unmatched,ambiguous};
}

async function main(){
  const [name,source,n='24',stream,revision]=Bun.argv.slice(2);
  const champions=revision==='champions';
  if(revision&&!champions)throw Error('Unknown feature revision');
  const probe=probeStats();
  const history=Number(n);
  if(![24,64,96].includes(history))throw Error('Expected 24, 64 or 96 historical events');
  verify();
  const dir=runPath(name),origin=runPath(source);
  mkdirSync(join(dir,'parts'),{recursive:true});
  if(existsSync(join(dir,'complete.json')))throw Error('Dataset already complete');
  const manifest=read(join(origin,'manifest.json'));
  if(!manifest.config.teach)throw Error('Missing teacher traces');
  const {plan,split,offset,count}=manifest.config;
  const sources=[manifest.config.arms[0],...(manifest.config.both?[manifest.config.opponent]:[])];
  const benchUpdates=sources.some(s=>s.benchUpdates);
  if(benchUpdates&&(!champions||sources.some(s=>s.kind==='context'&&!s.benchUpdates)))
    throw Error('Incompatible observer for the recorded student actions');
  const file=join(runPath(plan),split+'.json');
  if(hash(file)!==manifest.schedule)throw Error('Changed schedule');
  const pairs:Pair[]=read(file);
  const priors=await loadSmogonPriors();
  if(!priors)throw Error('Missing catalog');
  const catalog=indexCatalog(priors.opponentSets);
  const config={version,vocabHash:champions?championsPhysics:vocabHash,source,split,history,
    ...(champions?{health:healthVersion,physics:physicsVersion}:{}),
    ...(benchUpdates?{benchUpdates:'public-bench/1'}:{}),
    manifest:hash(join(origin,'manifest.json')),code:snapshot(dir,[...files,'tools/cts2/physics.ts'])};
  seal(dir,config);
  save(join(dir,'vocab.json'),vocab());
  let raw=0,kept=0,unmatched=0,ambiguous=0,attempted=0,games=0;
  const parts:{name:string;source:string;data:string;meta:string}[]=[];
  const started=performance.now();
  function summary(){return {raw,kept,unmatched,ambiguous,attempted,games,seconds:(performance.now()-started)/1000};}
  const sourceComplete=join(origin,'complete.json');
  while(attempted<count){
    const name=String(attempted).padStart(7,'0');
    const part=join(origin,'parts',name+'.json');
    if(!existsSync(part)){
      if(stream!=='follow'||existsSync(sourceComplete)||!existsSync(join(origin,'running.pid')))throw Error('Missing game block '+name);
      await Bun.sleep(2000);continue;
    }
    const chunk=join(dir,'parts',name);
    const sourceHash=hash(part);
    if(!existsSync(chunk+'.json')){
      const data=read(part);
      if(data.offset!==attempted||!data.rows.length)throw Error('Non-contiguous game block');
      let length=0;
      const buffers:Buffer[]=[];
      const index:object[]=[];
      const info={raw:0,kept:0,unmatched:0,ambiguous:0,attempted:data.rows.length,games:0};
      for(const [i,d] of (data.rows as Played[]).entries()){
        const pair=pairs[offset+attempted+i];
        if(pair.seed!==d.seed||pair.id!==d.id)throw Error('Wrong match');
        const game=d.games[0][0];
        const write=(rawInput:Input,probs:number[],labels:Record<string,unknown>)=>{
          const input=champions?withRanges(rawInput,probe):rawInput;
          if(input.vocabHash!==config.vocabHash)throw Error('Input contract changed');
          const a=Buffer.from(input.tokens,'base64'),b=Buffer.from(input.links,'base64');
          const y=Buffer.from(Float32Array.from(probs).buffer);
          if(a.length%80||b.length!==probs.length*32)throw Error('Invalid dimensions');
          index.push({...labels,at:length,n:a.length/80,m:b.length/32,foe:input.foe,sets:input.sets});
          buffers.push(a,b,y);length+=a.length+b.length+y.length;
        };
        const stats=prepareGame(pair,game,catalog,history,write,champions,benchUpdates);
        if(game.teacher&&manifest.config.both){
          const other=game.teacher.other;
          if(!other||other.side===game.teacher.side||game.score===null)throw Error('Missing second side');
          const stats2=prepareGame(pair,{...game,score:1-game.score,teacher:{...other,trace:game.teacher.trace}},
            catalog,history,write,champions,benchUpdates);
          for(const k of Object.keys(stats) as (keyof typeof stats)[])stats[k]+=stats2[k];
        }
        info.raw+=stats.raw;info.kept+=stats.kept;info.unmatched+=stats.unmatched;info.ambiguous+=stats.ambiguous;
        info.games+=Number(stats.kept>0);
      }
      writeFileSync(chunk+'.tmp',Buffer.concat(buffers),{flush:true});
      renameSync(chunk+'.tmp',chunk+'.bin');
      save(chunk+'.json',{index,info,sourceHash,binary:hash(chunk+'.bin')});
    }
    const meta=read(chunk+'.json');
    if(meta.sourceHash!==sourceHash||meta.binary!==hash(chunk+'.bin'))throw Error('Shard changed');
    const info=meta.info;
    raw+=info.raw;kept+=info.kept;unmatched+=info.unmatched;ambiguous+=info.ambiguous;
    games+=info.games;attempted+=info.attempted;
    parts.push({name,source:sourceHash,data:meta.binary,meta:hash(chunk+'.json')});
    if(attempted%480===0||count<=48)console.log(summary());
    save(join(dir,'checkpoint.json'),summary());
    if(attempted===count||attempted===info.attempted||Math.floor(attempted/384)!==Math.floor((attempted-info.attempted)/384))
      status(dir,basename(dir),champions?'Kodning med Champions HP-intervall':'Kodar spelarvyn',
      attempted,count,{...summary(),unit:'källmatcher',metrics:[['Beslut',kept],['Omatchade',unmatched],
        ['Tvetydiga',ambiguous],['Källmatcher',games]]});
  }
  if(stream==='follow')for(let i=0;!existsSync(sourceComplete)&&i<60;i++)await Bun.sleep(500);
  const parent=read(sourceComplete);
  if(parent.manifest!==config.manifest||parts.length!==parent.parts.length||
    parts.some((p,i)=>p.source!==parent.parts[i].hash)||attempted!==count||!kept)throw Error('Unverified parent');
  save(join(dir,'complete.json'),{...summary(),parts,manifest:hash(join(dir,'manifest.json')),source:hash(sourceComplete)});
  status(dir,name,'Kodade CTS-lägen',kept,raw,{...summary(),unit:'beslut',finished:true});
  console.log(summary());
}
if(import.meta.main)await main();
