/** Public-only targets. No Showdown request, team sheet, player name, future reveal or policy label is exported. */
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { loadSmogonPriors } from '../../src/smogon-priors';
import { type Player } from '../../src/choices';
import { formatid } from '../training-pool';
import { buildFeatures,indexCatalog,labels,version,vocab,vocabHash } from './features';
import { observe,dex,id,visibleEvents } from './public';
import { commonFiles,hash,read,runPath,save,seal,snapshot,verify } from './io';

const sides:Player[]=['p1','p2'];
const dictionary=vocab().dictionary;
const sha=(s:string)=>Bun.CryptoHasher.hash('sha256',s,'hex');
const folder='runs/replay-vgc-bench-regmd-extended';
const allowed=new Set([...visibleEvents,'poke','turn']);
function bars(line:string){
  const fields=line.split('|');
  const locations=['switch','drag','replace'].includes(fields[1])?[4]:fields[1]==='-sethp'?[3,5]:['-damage','-heal'].includes(fields[1])?[3]:[];
  for(const i of locations){
    const value=/^(\d+)\/(\d+)(.*)$/.exec(fields[i]??'');
    if(value&&Number(value[2])>0&&![48,100].includes(+value[2]))fields[i]=Math.ceil(100*+value[1]/+value[2])+'/100'+value[3];
  }
  return fields.join('|');
}
function clean(replay:any){
  if(replay.private||replay.formatid!==formatid||typeof replay.log!=='string'||replay.log.length>2e6)return;
  const lines=extractChannelMessages(replay.log,[0])[0];
  const players=sides.map(side=>id(lines.find(l=>l.startsWith('|player|'+side+'|'))?.split('|')[3]??''));
  const last=lines.findLastIndex(l=>/^\|(?:win\||tie(?:\||$))/.test(l));
  const winner=players.indexOf(id(lines[last]?.split('|')[2]??''));
  if(!lines.includes('|gametype|doubles')||!players[0]||!players[1]||players[0]===players[1]||last<0||
    (winner<0&&!lines[last].startsWith('|tie')))return;
  const key=sha(lines.filter(l=>/^\|(?:turn|move|switch|faint|win|tie)\|/.test(l)).join('\n'));
  const alt=sha(lines.filter(l=>/^\|(?:turn|move|switch|win|tie)\|/.test(l)).join('\n'));
  const events=lines.slice(0,last).filter(l=>allowed.has(l.split('|')[1])).map(bars);
  if(!events.some(l=>l.startsWith('|turn|'))||sides.some(p=>events.filter(l=>l.startsWith('|poke|'+p+'|')).length!==6))return;
  return {key,alt,players:players.map(sha),winner,events,open:lines.some(l=>l.startsWith('|showteam|'))};
}
type Match=NonNullable<ReturnType<typeof clean>>;
type Catalog=ReturnType<typeof indexCatalog>;

// Reuse the entity representation for a public replay. Missing private fields
// are masked, not imputed. The placeholder action is removed before export.
export function humanPosition(prefix:string[],side:Player,catalog:Catalog,history=24){
  const state=observe(prefix,false);
  const own=[...state.mons.values()].filter(m=>m.side===side);
  own.sort((a,b)=>(a.slot<0?2:a.slot)-(b.slot<0?2:b.slot));
  const unused=[...state.preview[side]];
  for(const mon of own){
    const i=unused.findIndex(p=>id(mon.base)===id(dex.species.get(p).baseSpecies));
    if(i>=0)unused.splice(i,1);
  }
  const members=own.map(m=>({ident:side+': '+m.name,details:m.species,condition:m.fainted?'0 fnt':'',active:m.slot>=0,
    moves:[...m.moves],ability:m.ability,item:m.consumed?undefined:m.item,stats:{}}));
  for(const s of unused)members.push({ident:side+': '+s,details:s,condition:'',active:false,moves:[],ability:undefined,item:undefined,stats:{}});
  const position=buildFeatures({side,log:prefix,request:{side:{id:side,pokemon:members.slice(0,6)}}},['pass, pass'],catalog,history);
  const buf=Buffer.from(position.input.tokens,'base64');
  const tokens=new Int16Array(buf.buffer,buf.byteOffset,buf.byteLength/2);
  // Public-only domain indicator. HP intervals are public bars on both sides.
  tokens[2]=dictionary.missing;
  for(let n=0,i=0;n<tokens.length;n+=40){
    if(tokens[n]!==dictionary.own)continue;
    const mon=own[i++];
    const slot=mon?.slot??-1;
    tokens[n+7]=mon?.status?dictionary[mon.status]??0:0;
    tokens[n+9]=slot>=0?dictionary['slot/'+(slot+12)]:0;
    tokens[n+12]=Math.round(4096*(mon?.lo??-1));
    tokens[n+13]=Math.round(4096*(mon?.hi??-1));
    tokens[n+16]=slot===0?4096:0;
    tokens[n+17]=slot===1?4096:0;
    tokens.fill(0,n+27,n+33);
  }
  return {position,tokens:buf.toString('base64')};
}

function partition(games:Match[]){
  const legacy=readFileSync('runs/replay-vgc-bench-regmd/public-positions.jsonl','utf8').trim().split('\n').slice(1).map(l=>JSON.parse(l));
  const verified=readFileSync(join(folder,'verified-openings.jsonl'),'utf8').trim().split('\n').slice(1).map(l=>JSON.parse(l));
  const old=new Map<string,string>([...legacy,...verified].map(r=>[r.pair,r.split]));
  const devKeys=new Set(legacy.filter(r=>r.split==='validation').map(r=>r.pair));
  const used=new Map<string,string>();
  for(const g of games)if(devKeys.has(g.key))for(const p of g.players)used.set(p,'legacyDev');
  for(const g of games)if(old.has(g.key)||old.has(g.alt))for(const p of g.players)if(!used.has(p))used.set(p,'train');
  // Select player groups without looking at outcomes. Prefer complete closed
  // games that cost the fewest cross-partition discards. Break ties by hash.
  const closed=games.filter(g=>!g.open);
  for(const phase of ['held','calibration']){
    const want=phase==='held'?36:30;
    while(closed.filter(g=>g.players.every(p=>used.get(p)===phase)).length<want){
      const available=closed.filter(g=>g.players.every(p=>!used.has(p)||used.get(p)===phase)&&g.players.some(p=>!used.has(p)));
      if(!available.length)break;
      const cost=available.map(g=>{
        const set=new Set(g.players);
        let dropped=0,gained=0;
        for(const row of closed){
          if(!row.players.some(p=>set.has(p)))continue;
          if(row.players.every(p=>set.has(p)||used.get(p)===phase))gained++;
          else dropped++;
        }
        return {g,cost:(dropped+1)/gained,rank:sha(phase+g.key)};
      }).sort((a,b)=>a.cost-b.cost||a.rank.localeCompare(b.rank));
      for(const p of cost[0].g.players)used.set(p,phase);
    }
  }
  const groups:Record<string,Match[]>={train:[],calibration:[],held:[],legacyDev:[]};
  const dropped={playerOverlap:0,open:0,additionalLegacy:0};
  for(const g of games){
    const [a,b]=g.players.map(p=>used.get(p)??'train');
    if(a!==b){dropped.playerOverlap++;continue}
    if(a==='legacyDev'&&!devKeys.has(g.key)){dropped.additionalLegacy++;continue}
    if(g.open&&a!=='legacyDev'){dropped.open++;continue}
    if((a==='held'||a==='calibration')&&(old.has(g.key)||old.has(g.alt)))throw Error('Previously seen holdout');
    groups[a].push(g);
  }
  const seen=new Set<string>();
  for(const batch of Object.values(groups)){
    const players=new Set(batch.flatMap(r=>r.players));
    for(const p of players){
      if(seen.has(p))throw Error('Player leakage');
      seen.add(p);
    }
  }
  return {groups,dropped};
}

async function main(){
  verify();
  const [name]=Bun.argv.slice(2);
  const output=runPath(name);
  if(existsSync(join(output,'complete.json')))throw Error('Already processed');
  mkdirSync(output,{recursive:true});
  const input=join(folder,'public');
  const sources=[];
  const data=new Map<string,Match>();
  for(const filename of readdirSync(input).filter(x=>x.endsWith('.json')).sort()){
    const file=join(input,filename);
    sources.push(hash(file));
    const game=clean(read(file));
    if(game)data.set(game.key,game);
  }
  const {groups,dropped}=partition([...data.values()]);
  const priors=await loadSmogonPriors();
  if(!priors)throw Error('Missing local priors');
  const catalog=indexCatalog(priors.opponentSets);
  const source=snapshot(output,[...commonFiles,...['menu.ts','public.ts','features.ts','human.ts'].map(f=>'tools/cts2/'+f)]);
  const config={version,vocabHash,source,inputs:sha(sources.join('')),history:24,scanned:sources.length,unique:data.size,dropped,
    split:'player-disjoint/1',groups:Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,v.map(g=>g.key)]))};
  seal(output,config);
  const results:Record<string,object>={};
  for(const [split,games] of Object.entries(groups)){
    const lines:string[]=[];
    let replies=0,sets=0;
    for(const game of games){
      const {key,events,winner}=game;
      const end=observe(events,false);
      const offsets=events.flatMap((l,i)=>l.startsWith('|turn|')?[i]:[]);
      for(const [turn,i] of offsets.entries()){
        const prefix=events.slice(0,i+1);
        const delta=events.slice(i+1,offsets[turn+1]);
        for(const [seat,side] of sides.entries()){
          const {position,tokens}=humanPosition(prefix,side,catalog);
          const aux=labels(position,side,delta,end);
          replies+=aux.next.filter(Boolean).length;
          sets+=aux.sets.filter(s=>s.slice(0,-1).some(Boolean)).length;
          lines.push(JSON.stringify({pair:key,turn:turn+1,seat,tokens,foe:position.input.foe,sets:position.input.sets,
            next:aux.next,compatible:aux.sets,y:winner<0?.5:Number(winner===seat)}));
        }
      }
    }
    const file=join(output,split+'.jsonl');
    writeFileSync(file+'.tmp',lines.join('\n')+'\n',{flush:true});
    renameSync(file+'.tmp',file);
    results[split]={matches:games.length,players:new Set(games.flatMap(g=>g.players)).size,rows:lines.length,replies,sets,
        open:games.filter(g=>g.open).length,hash:hash(file)};
  }
  const info={results,scanned:sources.length,unique:data.size,dropped,manifest:hash(join(output,'manifest.json'))};
  save(join(output,'complete.json'),info);
  console.log(info);
}
if(import.meta.main)await main();
