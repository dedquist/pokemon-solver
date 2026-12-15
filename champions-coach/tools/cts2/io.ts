import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync, copyFileSync, readdirSync,unlinkSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { smogonPriorPath } from '../../src/smogon-priors';
import { lstatSync } from 'node:fs';

export const root = resolve('runs/cts2');
export const legacy = resolve('runs/elite-gpu');
export const models = {
  T3: [join(legacy, 'cts-decision-pilot-3092-noon-3/candidate.pt'), '38deb984d48b6b14d44bb045b898bab5aa7ed9ee3d6fff238efea44c74617d72'],
  B: [resolve('runs/cts-ppo-night-fresh-01/model-03092.pt'), '563be3f9f0dd97ace7ecfec67eb5b9395ebd2af46d8cc73cfc638a8e6b4ed60c'],
  G37: [join(legacy, 'league-night/model-37.pt'), '24f26f6a91af546af47249797ad36fa2ab37a9bfb8b206fe0cf6f426bb4d63b2'],
  R1: [join(legacy, 'cts-decision-pilot-3092-preferences-10h-01/candidate.pt'), 'd9273d432c1453465e673f1d5d44f17a4f5120afddab5ba8b8d954d52ea7a403'],
  D1: [join(legacy, 'cts-teacher-3092-D1/candidate.pt'), 'f668f0ba588890e448c87b905ebc9dbfed90ffbb4f0068a48ec828e7b61be706'],
  Open: [resolve('runs/openvgc-v030/openVGCengine/models/ckpt_61000.pt'), 'ae68af31a3de027c82a94df0f089fbee86fcb07ffbda131785aae507a7d22566'],
  Reply: [resolve('runs/openvgc-v030/openVGCengine/models/reply_policy.pt'), '6b89675c892550e513be49bd54182f277897e7252a53f1eb7f60c2c7828c063a'],
} as const;
export type Frozen = keyof typeof models;
export function read(file: string) { return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, '')); }
export function hash(file: string) { return Bun.CryptoHasher.hash('sha256', readFileSync(file), 'hex'); }
export function save(file: string, value: unknown) {
  const temp = file + '.' + process.pid + '.' + crypto.randomUUID() + '.tmp';
  writeFileSync(temp, JSON.stringify(value) + '\n', { flush: true });
  // Windows can temporarily deny replacement while a dashboard reader
  // holds a handle. Never truncate or delete the last committed status.
  for(let i=0;;i++) {
    try {renameSync(temp,file);return}
    catch(error) {
      if(!['EPERM','EACCES','EBUSY'].includes((error as NodeJS.ErrnoException).code??'')||i>=9){
        if(existsSync(temp))unlinkSync(temp);
        throw error;
      }
      Bun.sleepSync(Math.min(250,5*2**i));
    }
  }
}
export function runPath(label: string) {
  if (!/^[\w-]{1,85}$/.test(label)) throw Error('Invalid run ID');
  return join(root, label);
}
export function verifyPause(league: string, pinFile: string) {
  const stateFile = join(league, 'state.json');
  const state = read(stateFile);
  if (!lstatSync(join(league, 'STOP'), {throwIfNoEntry:false})?.isFile() ||
      existsSync(join(league, 'running.pid')) || resolve(state.best) !== models.G37[0])
    throw Error('Old league is not paused on G37');
  if (!existsSync(pinFile)) {
    if (state.generation !== 735) throw Error('Missing league pause manifest');
    return;
  }
  const pin = read(pinFile);
  if (state.generation !== pin.generation || pin.best !== models.G37[1] ||
      pin.checkpoint !== 'model-' + (state.generation - 1) + '.pt' ||
      resolve(state.latest) !== resolve(league, pin.checkpoint) ||
      hash(stateFile) !== pin.state || hash(join(league,'progress.jsonl')) !== pin.progress ||
      hash(state.latest) !== pin.checkpointHash) throw Error('Old league changed since pause');
}
export function verify() {
  verifyPause(join(legacy,'league-night'), join(root,'league-pause.json'));
  for (const [file, digest] of Object.values(models)) {
    if (hash(file) !== digest) throw Error('Changed checkpoint ' + file);
  }
}
export function snapshot(run: string, files: string[]) {
  const base = join(run, 'source');
  const paths = [...new Set([...files, 'bun.lock', 'package.json', 'tools/cts2/io.ts'])];
  const hashes: Record<string,string> = {};
  for (const path of paths) {
    const file = join(base, path);
    if (!existsSync(file)) {
      mkdirSync(dirname(file), {recursive: true});
      copyFileSync(path, file);
    }
    hashes[path] = hash(file);
    if (hash(path) !== hashes[path]) throw Error('Source changed on resume: '+path);
  }
  hashes[relative('.', smogonPriorPath)] = hash(smogonPriorPath);
  return { hashes, bun: Bun.version, showdown: read('node_modules/pokemon-showdown/package.json').version,
    revision: Bun.spawnSync(['git','rev-parse','HEAD']).stdout.toString().trim() };
}
export function seal(run: string, data: object) {
  const file = join(run, 'manifest.json');
  if (existsSync(file)) {
    if (JSON.stringify(read(file)) !== JSON.stringify(data)) throw Error('Manifest mismatch: '+run);
  } else save(file, data);
}
export function status(run: string, label: string, phase: string, done: number, total: number, extra: object = {}) {
  const value = { label, phase, done, total, updated: Date.now()/1000, ...extra };
  save(join(run, 'status.json'), value);
  // Each run owns its authoritative status. An advisory pointer shared by
  // other concurrent runs must never terminate a training or match block.
  try { save(join(root,'current.json'),value); }
  catch(error) {
    if(!['EPERM','EACCES','EBUSY'].includes((error as NodeJS.ErrnoException).code??''))throw error;
    console.warn('Dashboard pointer busy, individual status saved');
  }
}
export function priorExperiments() {
  return existsSync(root) ? readdirSync(root, {withFileTypes: true}).filter(d=>d.isDirectory()).map(d=>join(root,d.name)) : [];
}
export const commonFiles = ['src/choices.ts','src/elite-observation.ts','src/smogon-priors.ts','src/preview.ts',
  'tools/elite-match-worker.ts','tools/elite-league.ts','tools/paired-match.ts','tools/training-pool.ts',
  'tools/league-team-pool.ts','tools/team-affinity.ts','tools/train-elite.py','tools/cts_ppo.py','tools/elite_upgrade.py'];
