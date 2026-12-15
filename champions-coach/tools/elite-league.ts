import { fileURLToPath } from 'node:url';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { PRNG } from 'pokemon-showdown';
import { buckets, eliteSchema, scalars, tokenFields } from '../src/elite-observation';
import { loadSmogonPriors, type SmogonSet } from '../src/smogon-priors';
import { smogonTeamPool } from './league-team-pool';
import { battleSeed, scramble } from './paired-match';
import type { Game, Job, Position } from './elite-match-worker';

type Evaluation = { logits: number[]; value: number };
type Request = { position: Position; resolve: (evaluation: Evaluation) => void; reject: (error: unknown) => void };
type Tally = { tried: number; complete: number; points: number };
type State = { generation: number; latest: string; best: string; signature: string; weak: number; plateau: boolean };

async function* lines(source: ReadableStream<Uint8Array>) {
  const reader = source.getReader();
  const decoder = new TextDecoder();
  let remainder = '';
  try {
    for (;;) {
      const result = await reader.read();
      if (result.done) break;
      remainder += decoder.decode(result.value, { stream: true });
      const parts = remainder.split('\n');
      remainder = parts.pop() ?? '';
      yield* parts;
    }
    remainder += decoder.decode();
    if (remainder) yield remainder;
  } finally {
    reader.releaseLock();
  }
}

export class Scorer {
  private child;
  private replies;
  private pending: Request[] = [];
  private busy = false;
  private closing = false;
  private failed: unknown;
  private id = 0;

  constructor(python: string, model: string, device: string, threads: string,
    script = './train-elite.py', private readonly batchSize = 32) {
    this.child = Bun.spawn([python, fileURLToPath(new URL(script, import.meta.url)), '-', model, '--score', '--device', device,
      '--cpu-threads', threads, '--batch', String(this.batchSize)], { stdin: 'pipe', stdout: 'pipe', stderr: 'inherit' });
    this.replies = lines(this.child.stdout);
  }

  async score(position: Position) {
    return (await this.evaluate(position)).logits;
  }

  evaluate(position: Position) {
    if (this.failed) return Promise.reject(this.failed);
    return new Promise<Evaluation>((resolve, reject) => {
      this.pending.push({ position, resolve, reject });
      if (!this.busy) {
        this.busy = true;
        setTimeout(() => void this.flush(), 2);
      }
    });
  }

  private async flush() {
    while (this.pending.length && !this.closing) {
      const requests = this.pending.splice(0, this.batchSize);
      const id = this.id++;
      const deadline = setTimeout(() => this.child.kill(), 60_000);
      try {
        this.child.stdin.write(JSON.stringify({ schema: eliteSchema, id, rows: requests.map(row => row.position) }) + '\n');
        await this.child.stdin.flush();
        const response = await this.replies.next();
        if (response.done) throw new Error('Inference process ended: ' + await this.child.exited);
        const parsed = JSON.parse(response.value) as { id: number; rows: Evaluation[] };
        if (parsed.id !== id || parsed.rows?.length !== requests.length) throw new Error('Mismatched inference batch');
        requests.forEach((request, i) => request.resolve(parsed.rows[i]!));
      } catch (error) {
        this.failed = error;
        for (const request of [...requests, ...this.pending.splice(0)]) request.reject(error);
      } finally {
        clearTimeout(deadline);
      }
    }
    this.busy = false;
  }

  async close() {
    this.closing = true;
    this.child.kill();
    await this.child.exited;
  }
}

async function play(jobs: Job[], priors: SmogonSet[], scorers: Map<string, Scorer>, workerCount: number) {
  const workers = Array.from({ length: Math.min(jobs.length, workerCount) },
    () => new Worker(new URL('./elite-match-worker.ts', import.meta.url).href));
  const result: Game[][] = [];
  let next = 0;
  try {
    await Promise.all(workers.map(worker => new Promise<void>((complete, fail) => {
      let index = 0;
      const start = () => {
        if (next === jobs.length) return complete();
        index = next++;
        worker.postMessage({ job: jobs[index] });
      };
      worker.onerror = event => fail(new Error(event.message));
      worker.onmessage = async ({ data }: MessageEvent<{ games?: Game[]; error?: string; model?: string; position?: Position }>) => {
        if (data.error) return fail(new Error(data.error));
        if (data.games) {
          result[index] = data.games;
          start();
        } else {
          try {
            const scorer = scorers.get(data.model!);
            if (!scorer || !data.position) throw new Error('Missing inference route');
            worker.postMessage({ logits: await scorer.score(data.position) });
          } catch (error) {
            fail(error);
          }
        }
      };
      worker.postMessage({ priors });
      start();
    })));
    return result;
  } finally {
    workers.forEach(worker => worker.terminate());
  }
}

export function holdout(base: string) {
  let hash = 2166136261;
  for (const symbol of base) hash = Math.imul(hash ^ symbol.charCodeAt(0), 16777619);
  return (hash >>> 0) % 4 === 0;
}

function read<T>(path: string): T {
  return JSON.parse(readFileSync(path, 'utf8')) as T;
}

function save(path: string, value: unknown) {
  const temp = path + '.partial';
  writeFileSync(temp, JSON.stringify(value) + '\n');
  renameSync(temp, path);
}

function interval(tally: Tally, generation: number) {
  const alpha = 0.05 / (3 * generation * (generation + 1));
  const err = Math.sqrt(Math.log(2 / alpha) / (2 * tally.tried));
  return { score: tally.complete ? tally.points / tally.complete : null,
    low: Math.max(0, tally.points / tally.tried - err),
    high: Math.min(1, (tally.points + tally.tried - tally.complete) / tally.tried + err), ...tally };
}

async function main() {
  const { values, positionals } = parseArgs({ args: Bun.argv.slice(2), allowPositionals: true, options: {
    python: { type: 'string', default: 'python' }, workers: { type: 'string', default: '8' },
    threads: { type: 'string', default: '2' }, 'inference-threads': { type: 'string', default: '1' }, batch: { type: 'string', default: '128' },
    device: { type: 'string', default: 'cuda' }, generations: { type: 'string' },
    'training-pairs': { type: 'string', default: '48' }, 'arena-pairs': { type: 'string', default: '64' },
  } });
  const [directory, initial] = positionals;
  const workers = Number(values.workers), trainPairs = Number(values['training-pairs']), arenaPairs = Number(values['arena-pairs']);
  const limit = values.generations ? Number(values.generations) : Infinity;
  if (positionals.length !== 2 || !initial || !existsSync(initial) ||
    ![workers, trainPairs, arenaPairs, Number(values.threads), Number(values['inference-threads']), Number(values.batch)].every(Number.isSafeInteger) ||
    workers < 1 || workers > 16 || trainPairs < 4 || arenaPairs < 1 ||
    Number(values.threads) < 1 || Number(values['inference-threads']) < 1 || Number(values.batch) < 1 || !(limit >= 1)) {
    throw new Error('Usage: elite-league.ts RUN_DIR INITIAL.pt [--python PATH] [--workers N] [--generations N]');
  }
  const folder = resolve(directory!);
  const statePath = join(folder, 'state.json');
  const stop = join(folder, 'STOP');
  mkdirSync(folder, { recursive: true });
  const lock = join(folder, 'running.pid');
  writeFileSync(lock, String(process.pid), { flag: 'wx' });
  const log = (event: string, fields: object) => {
    const row = JSON.stringify({ at: new Date().toISOString(), event, ...fields });
    appendFileSync(join(folder, 'progress.jsonl'), row + '\n');
    console.log(row);
  };
  try {
    const catalog = await loadSmogonPriors();
    if (!catalog) throw new Error('Missing Smogon catalogue');
    const { id: poolId, pool } = smogonTeamPool(catalog);
    const bootstrap = resolve(initial);
    const signature = JSON.stringify({ version: 1, poolId, workers, trainPairs, arenaPairs,
      threads: values.threads, inferenceThreads: values['inference-threads'], batch: values.batch, device: values.device,
      initial: Bun.CryptoHasher.hash('sha256', readFileSync(bootstrap), 'hex') });
    const state: State = existsSync(statePath) ? read<State>(statePath) :
      { generation: 1, latest: bootstrap, best: bootstrap, signature, weak: 0, plateau: false };
    if (signature !== state.signature) throw new Error('Run configuration changed');
    save(statePath, state);
    log('start', { generation: state.generation, workers, device: values.device, threads: values.threads, inferenceThreads: values['inference-threads'], batch: values.batch, searchNodes: 0 });
    for (let count = 0; count < limit && !state.plateau && !existsSync(stop); count++) {
      const generation = state.generation;
      const candidate = join(folder, 'model-' + generation + '.pt');
      const dataset = join(folder, 'positions-' + generation + '.jsonl');
      const generate = (id: number, stream: number, models: Job['models'], train: boolean, held: boolean): Job => {
        const seed = scramble(scramble(445901, generation, stream), id, 0x5c1834ec);
        const rng = new PRNG(battleSeed(seed));
        return { id, seed, models, train, teams: [pool.drawTeam(rng, base => holdout(base) === held),
          pool.drawTeam(rng, base => holdout(base) === held)] };
      };
      const withScorers = async <T>(models: string[], run: (scorers: Map<string, Scorer>) => Promise<T>) => {
        const scorers = new Map<string, Scorer>();
        try {
          for (const model of new Set(models)) {
            if (!model.startsWith('exponent:')) scorers.set(model, new Scorer(values.python!, model, values.device!, values['inference-threads']!));
          }
          return await run(scorers);
        } finally {
          await Promise.all([...scorers.values()].map(scorer => scorer.close()));
        }
      };
      if (!existsSync(dataset)) {
        const spawnJobs = Array.from({ length: trainPairs }, (_, id) => {
          const validation = id % 4 === 1;
          const opponent = validation ? state.best :
            id % 8 === 0 ? 'exponent:1' : id % 8 === 4 ? 'exponent:4.8' : id % 2 ? state.latest : state.best;
          return generate(id, 0x61c46852, [state.latest, opponent], true, validation);
        });
        const games = await withScorers(spawnJobs.flatMap(job => job.models),
          scorers => play(spawnJobs, catalog.opponentSets, scorers, workers));
        const partitions = { train: 0, validation: 0 };
        const rows = games.flatMap((pair, id) => {
          if (pair.some(game => game.score === null)) return [];
          const split = id % 4 === 1 ? 'validation' : 'train';
          return pair.flatMap((game, mirror) => game.rows.map(row => {
            partitions[split]++;
            return { ...row, pair: id, mirror, split };
          }));
        });
        if (!partitions.train || !partitions.validation) throw new Error('Missing completed training or validation matches');
        const meta = { schema: eliteSchema, buckets, scalars, tokenFields, selfPlay: true, generation, poolId };
        writeFileSync(dataset + '.partial', [meta, ...rows].map(row => JSON.stringify(row)).join('\n') + '\n');
        renameSync(dataset + '.partial', dataset);
        log('self-play', { generation, ...partitions, pairs: games.length,
          capped: games.filter(pair => pair.some(game => game.score === null)).length });
      }
      if (existsSync(stop)) break;
      if (!existsSync(candidate)) {
        const child = Bun.spawn([values.python!, 'tools/train-elite.py', dataset, candidate, '--initialize', state.latest,
          '--device', values.device!, '--cpu-threads', values.threads!, '--batch', values.batch!,
          '--epochs', '1', '--seed', String(84100 + generation)], { stdout: 'inherit', stderr: 'inherit' });
        if (await child.exited !== 0) throw new Error('GPU fit failed');
      }
      log('checkpoint', { generation, candidate });
      const references = [state.best, 'exponent:1', 'exponent:4.8'];
      const budget = arenaPairs + Math.floor(arenaPairs / 4) * (generation - 1);
      const arenaPath = join(folder, 'arena-' + generation + '.json');
      const tallies = existsSync(arenaPath) ? read<Tally[]>(arenaPath) :
        references.map((): Tally => ({ tried: 0, complete: 0, points: 0 }));
      await withScorers([candidate, ...references], async scorers => {
        for (const [index, reference] of references.entries()) {
          const tally = tallies[index]!;
          while (tally.tried < budget && !existsSync(stop)) {
            const jobs = Array.from({ length: Math.min(workers * 4, budget - tally.tried) }, (_, offset) =>
              generate(tally.tried + offset, 0x293d54c0, [candidate, reference], false, true));
            const games = await play(jobs, catalog.opponentSets, scorers, workers);
            for (const pair of games) {
              tally.tried++;
              if (pair.some(game => game.score === null)) continue;
              tally.complete++;
              tally.points += pair.reduce((total, game) => total + game.score!, 0) / 2;
            }
            save(arenaPath, tallies);
            log('arena', { generation, reference: index === 0 ? 'incumbent' : reference, budget, ...interval(tally, generation) });
          }
        }
      });
      if (tallies.some(tally => tally.tried < budget)) break;
      const bounds = tallies.map(tally => interval(tally, generation));
      const promoted = bounds[0]!.low > 0.52;
      if (promoted) state.best = candidate;
      state.weak = !promoted && budget >= 256 && bounds[0]!.high < 0.52 ? state.weak + 1 : 0;
      state.plateau = state.weak >= 4;
      state.latest = candidate;
      state.generation++;
      save(statePath, state);
      log('generation-complete', { generation, promoted, plateau: state.plateau, next: state.generation, bounds });
    }
  } catch (error) {
    log('failure', { message: error instanceof Error ? error.stack : String(error) });
    throw error;
  } finally {
    unlinkSync(lock);
  }
}

if (import.meta.main) await main();
