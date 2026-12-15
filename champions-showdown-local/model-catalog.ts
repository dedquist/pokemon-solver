import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';

export type PolicyModel = { id: string; label: string; generation: number; path: string; script?: string; external?: 'openvgc' | 'nolelle'; stamp: number };
const runPatterns = [
  { id: 'cts', label: 'CTS PPO', dir: 'cts-ppo-night-fresh-01', pattern: /^model-(\d+)\.pt$/, script: 'tools/train-elite.py' },
  { id: 'openvgc', label: 'openVGCengine (CTS)', dir: 'openvgc-v030/openVGCengine/models', pattern: /^ckpt_(\d+)\.pt$/, external: 'openvgc' as const, script: 'plugin-openvgc.py' },
  { id: 'nolelle', label: 'Nolelle BC självspel', dir: 'external-nolelle', pattern: /^bc_policy_v(\d+)_selfplay\.pt$/, external: 'nolelle' as const, script: 'tools/score-nolelle.py' },
] as const;

export function modelCatalog(run: string | undefined, coachRoot: string | undefined) {
  const models: PolicyModel[] = [];
  if (run) {
    try {
      const { best } = JSON.parse(readFileSync(join(run, 'state.json'), 'utf8'));
      models.push({ id: 'league', label: 'Regerande liganät', path: best,
        generation: Number(/^model-(\d+)\.pt$/.exec(basename(best))?.[1] ?? 0), stamp: statSync(best).mtimeMs });
    } catch { /* The league is optional. */ }
  }
  coachRoot ??= run ? resolve(run, '../../..') : undefined;
  if (!coachRoot) return models;
  for (const [id, folder] of Object.entries({
    T3:'cts-decision-pilot-3092-noon-3', R1:'cts-decision-pilot-3092-preferences-10h-01', D1:'cts-teacher-3092-D1'
  })) {
    const path=join(coachRoot,'runs','elite-gpu',folder,'candidate.pt');
    const script=join(coachRoot,'tools/train-elite.py');
    if(existsSync(path)&&existsSync(script)) models.push({id,path,label:id,generation:0,stamp:statSync(path).mtimeMs,script});
  }
  const imports = join(coachRoot, 'runs', 'plugin-models');
  const extra = existsSync(imports) ? readdirSync(imports, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && /^[a-z0-9][a-z0-9-]{0,40}$/.test(entry.name))
    .map(entry => ({ id: 'local-' + entry.name, label: entry.name, dir: 'plugin-models/' + entry.name,
      pattern: /^model-(\d+)\.pt$/, script: 'tools/train-elite.py' })) : [];
  for (const { id, label, dir, pattern, ...adapter } of [...runPatterns, ...extra]) {
    const script = adapter.script.startsWith('tools/') ? resolve(coachRoot, adapter.script) : import.meta.dir + '/' + adapter.script;
    if (!existsSync(script)) continue;
    const directory = join(coachRoot, 'runs', dir);
    if (!existsSync(directory)) continue;
    const files = readdirSync(directory, { withFileTypes: true }).filter(entry => entry.isFile())
      .flatMap(entry => {
        const match = pattern.exec(entry.name);
        return match ? [{ path: join(directory, entry.name), generation: Number(match[1]) }] : [];
      }).sort((a, b) => b.generation - a.generation);
    const latest = files.find(entry => { try { return statSync(entry.path).size > 0; } catch { return false; } });
    if (latest) models.push({ id, label, ...latest, script, stamp: statSync(latest.path).mtimeMs,
      external: 'external' in adapter ? adapter.external : undefined });
  }
  return models;
}
