/** Lock a whole series before the first match. A restart can fill a missing
 * block, never append extra pairs to the registered design.
 */
import { existsSync,mkdirSync,readdirSync,writeFileSync } from 'node:fs';
import { join,resolve } from 'node:path';
import type { Test } from './arena';
import { commonFiles,hash,models,priorExperiments,read,runPath,save,verify,type Frozen } from './io';
import { smogonPriorPath } from '../../src/smogon-priors';

const version='cts-locked-series/1';
const digest=(data:unknown)=>Bun.CryptoHasher.hash('sha256',JSON.stringify(data),'hex');
const cfgPath=(job:string)=>runPath(job)+'-config.json';
const measures=['dev','replication','stress','rosters','confirm','reserve'];
const supported=['S2-smoke','S2-01','S2-real','D14-01','S14-01','S17-01','S24-01','S27-testset','Rank01','Rank02','Rank03','Rank04','Rank05','Rank08','Rank09','Rank10','Rank11','Rank12','Train13','Rank13','Rank14','Long15','StablePanel01','PairPanel02','ReplyPanel04','ReplyPanel05','AnchorPanel06','OppPanel07','OppPanel08','RefreshPanel10','JointPanel12','JointPanel14','EqualPanel17','NormPanel18','NormPanel19','CenterPanel21','MixPanel22','FlowPanel24','FlowPanel29','ExternalPanel30','FlowPanel32','EndPanel41','RollPanel60','AdaptivePanel64','BeliefPanel66','DecayPanel68','RecentPanel70','NormPanel72','BalancePanel74','ClipPanel75','BatchPanel76','EpochPanel77','LambdaPanel78','PredictPanel81','MeanPanel83','ShufflePanel85','MomentPanel87','EntropyPanel89','EvidencePanel91','LeadPanel93','TwinPanel96','MiddlePanel98','BlendPanel100','MarathonPanel106','AdaptivePanel62','RestartPanel111','RepeatPanel112','PhasePanel113'];
export function overlaps(a:Test,b:Test) {
  return a.plan===b.plan&&a.split===b.split&&a.offset<b.offset+b.count&&b.offset<a.offset+a.count;
}
export function checkDesign(cfg:Test,label:string) {
  const match=[...cfg.arms,cfg.opponent];
  const budget=cfg.multiplicity??1;
  if(cfg.contract!==label||cfg.teach||(!cfg.primary&&!cfg.roundSize)||!supported.includes(cfg.plan)||!measures.includes(cfg.split)||
     !cfg.legDraws||!cfg.client||!cfg.projection||!cfg.retry||!cfg.guard||!cfg.pooled||
     !Number.isSafeInteger(budget)||budget<1||!Number.isSafeInteger(cfg.count)||cfg.count<1||
     !Number.isSafeInteger(cfg.offset)||cfg.offset<0)throw Error('Invalid locked design');
  for(const [a,b] of [...(cfg.primary?[cfg.primary]:[]),...cfg.displayAlso??[]]){
    if(a===b||!Number.isInteger(a)||!Number.isInteger(b)||!cfg.arms[a]||!cfg.arms[b])throw Error('Invalid registered contrast');
  }
  for(const p of match){
    if(p.name==='Reply'&&(p!==cfg.opponent||p.kind!=='open'||p.preview!=='P2'))
      throw Error('Invalid held-out reference');
    if(p.kind==='legacy'&&!p.legacyClient||p.kind!=='legacy'&&['B','G37'].includes(p.preview))
      throw Error('Use client-compatible frozen inference');
    if(p.kind==='context'&&p.preview!=='P2')throw Error('Unmarked external bring dependency');
  }
}
function sourceHashes(){
  const local=readdirSync('tools/cts2').filter(f=>/\.(ts|py)$/.test(f)).map(f=>'tools/cts2/'+f);
  local.push('tools/score-nolelle.py');
  local.push('tools/rank_cts.py');
  const external='runs/openvgc-v030/openVGCengine/trainer/vgc_trainer';
  const extra:string[]=[];
  for(const base of [external,'runs/openvgc-v030/native','node_modules/pokemon-showdown/dist']){
    for(const f of readdirSync(base,{recursive:true}) as string[]){
      if(/\.(py|pyd|dll|js|json)$/.test(f)&&!f.includes('__pycache__'))extra.push(join(base,f));
    }
  }
  return Object.fromEntries([...new Set([...local,...commonFiles,...extra,smogonPriorPath,'bun.lock','package.json',
    'node_modules/pokemon-showdown/package.json','../champions-showdown-local/observed-turns.ts',
    '../champions-showdown-local/extension/protocol.mjs'])].sort().map(f=>[f,hash(f)]));
}
function spec(cfg:Test,series:string) {
  checkDesign(cfg,series);
  const plan=runPath(cfg.plan),file=join(plan,cfg.split+'.json');
  const index=join(plan,'schedule-index.json');
  const cluster=join(plan,cfg.split+'.clusters.json');
  const split=read(index).splits[cfg.split];
  if(hash(file)!==split.hash||split.count<cfg.offset+cfg.count)throw Error('Invalid registered schedule');
  const keys:Record<string,string>={};
  function fixed(name:string) {
    const item=models[name as Frozen];
    if(!item||hash(item[0])!==item[1])throw Error('Unverified frozen policy');
    keys[name]=item[1];
  }
  function own(name:string,item?:{file?:string;hash?:string}){
    if(!item?.file||!item.hash||hash(item.file)!==item.hash||keys[name]&&keys[name]!==item.hash)throw Error('Missing local model');
    keys[name]=item.hash;
  }
  for(const p of [...cfg.arms,cfg.opponent]){
    if(p.name==='Nolelle4')own(p.name,p);
    else if(p.kind==='legacy'||p.kind==='open')fixed(p.name);
    else own(p.name,p);
    if(p.kind==='residual')fixed('Open');
    if(p.preview==='P2')own(p.bring?.name??'P2',p.bring??cfg.previewer);
    else fixed(p.preview);
  }
  return {cfg,configHash:hash(cfgPath(cfg.id)),schedule:split.hash,index:hash(index),models:keys,
    clusters:existsSync(cluster)?hash(cluster):null};
}
export function verifyContract(cfg:Test,python:string){
  if(!cfg.contract){
    if(cfg.plan!=='S2-smoke'&&['confirm','reserve','stress','rosters'].includes(cfg.split))
      throw Error('Reserved evaluations require a pre-registered series');
    return;
  }
  const dir=runPath(cfg.contract);
  const file=join(dir,'lock.json');
  const label=hash(file);
  if(read(join(dir,'fingerprint.json')).sha256!==label)throw Error('Altered design');
  const locked=read(file);
  if(locked.version!==version||locked.name!==cfg.contract||locked.bun!==Bun.version||
     locked.runtime!==hash(python)||locked.notes!==hash(runPath(cfg.contract)+'.md')||
     digest(locked.files)!==digest(sourceHashes())||digest(locked.jobs[cfg.id])!==digest(spec(cfg,cfg.contract)))
    throw Error('Code, runtime, models, rule or inputs differ from the lock');
  return label;
}
function create(name:string,python:string,jobs:string[]){
  verify();
  const folder=runPath(name);
  if(!jobs.length||new Set(jobs).size!==jobs.length||existsSync(folder))throw Error('Expected fresh series');
  const out:Record<string,ReturnType<typeof spec>>={};
  const seen:Test[]=[];
  for(const path of priorExperiments()){
    const manifest=join(path,'manifest.json');
    if(!existsSync(manifest))continue;
    const prev=read(manifest).config;
    if(prev?.arms&&prev?.split&&prev?.opponent)seen.push(prev);
  }
  for(const job of jobs){
    const c:Test=read(cfgPath(job));
    if(c.id!==job||existsSync(runPath(job)))throw Error('Existing result or ID mismatch');
    if(c.plan!=='S2-smoke'&&seen.some(v=>overlaps(c,v)))throw Error('Matches already used before lock');
    out[job]=spec(c,name);
  }
  const lock={version,name,bun:Bun.version,runtime:hash(python),time:Date.now()/1000,
    notes:hash(runPath(name)+'.md'),jobs:out,files:sourceHashes(),
    unit:'complete mirrored pair per contrast',limit:3000,sheets:'CTS',noReplacement:true};
  mkdirSync(folder);
  save(join(folder,'lock.json'),lock);
  const sha256=hash(join(folder,'lock.json'));
  writeFileSync(join(folder,'fingerprint.json'),JSON.stringify({sha256})+'\n',{flag:'wx',flush:true});
  console.log(sha256,jobs);
}
if(import.meta.main) {
  const [action,name,py,...ids]=Bun.argv.slice(2);
  if(!name||!py)throw Error('create|verify <series> <python> [job...]');
  const python=resolve(py);
  if(action==='create')create(name,python,ids);
  else if(action==='verify'){
    verify();
    const d=read(join(runPath(name),'lock.json'));
    for(const row of Object.values(d.jobs) as {cfg:Test}[]){
      if(!row.cfg.contract||row.cfg.contract!==name)throw Error('Missing contract ID');
      const code=verifyContract(row.cfg,python);
      const path=join(runPath(row.cfg.id),'manifest.json');
      if(existsSync(path)&&read(path).contract!==code)throw Error('Mismatched job');
      console.log(row.cfg.id,code);
    }
  }else throw Error('Unknown action');
}
