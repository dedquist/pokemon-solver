import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { PRNG } from 'pokemon-showdown';
import { buckets, eliteSchema, scalars, tokenFields } from '../src/elite-observation';
import { loadSmogonPriors, type SmogonSet } from '../src/smogon-priors';
import { smogonTeamPool } from './league-team-pool';
import { battleSeed, scramble } from './paired-match';
import { priorityRows } from './priority-matches';
import { nextReplayDataset } from './replay-intake';
import type { Game, Job, MatchMode, Position } from './elite-match-worker';
import { approvedArenaRows, arenaInterval, arenaRows, arenaStream, confirmationReason, confirmationStop, historicalPool, improvement, minimumWeakPairs, progressBenchmark, screeningCadence, shouldScreen, trainingMatch, trainingOpponent,
  type Arena, type ArenaRow, type ConfirmationStop, type Phase, type Tally } from './elite-league-schedule';

type Evaluation = { logits: number[]; value: number };
type Request = { position: Position; resolve: (evaluation: Evaluation) => void; reject: (error: unknown) => void };
type State = { generation: number; latest: string; best: string; signature: string; weak: number; plateau: boolean; approved?: number[] };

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

type Score = Pick<Scorer, 'score'> & Partial<Pick<Scorer, 'evaluate'>>;

export async function withWorkers<T>(priors: SmogonSet[], count: number, run: (workers: Worker[]) => Promise<T>) {
  const workers: Worker[] = [];
  try {
    for (let index = 0; index < count; index++) {
      const worker = new Worker(new URL('./elite-match-worker.ts', import.meta.url).href);
      workers.push(worker);
      worker.postMessage({ priors });
    }
    return await run(workers);
  } finally {
    workers.forEach(worker => worker.terminate());
  }
}

const arenaSavePairs = 32;
const arenaBlockPairs = 128;
const arenaFinished = (rows: ArenaRow[], incumbentStop?: ConfirmationStop) =>
  rows.every((row, i) => row.tally.tried >= row.budget || (i === 0 && row.label === 'incumbent' && Boolean(incumbentStop)));

export async function playBlock(
  jobs: Job[], scorers: Map<string, Score>, workers: Worker[],
  progress?: { save: (games: Game[][]) => void; stopped: () => boolean },
) {
  const result: Game[][] = [];
  let next = 0;
  let ready = 0;
  let saved = 0;
  let failed = false;
  const save = () => {
    if (progress && saved < ready) {
      progress.save(result.slice(saved, ready));
      saved = ready;
    }
  };
  await Promise.all(workers.slice(0, jobs.length).map(worker => new Promise<void>((complete, fail) => {
    let index = 0;
    const abort = (error: unknown) => {
      failed = true;
      fail(error);
    };
    const start = () => {
      if (failed || next === jobs.length || progress?.stopped()) return complete();
      index = next++;
      worker.postMessage({ job: jobs[index] });
    };
    worker.onerror = event => abort(new Error(event.message));
    worker.onmessage = async ({ data }: MessageEvent<{ games?: Game[]; error?: string; model?: string; position?: Position }>) => {
      if (failed) return;
      try {
        if (data.error) throw new Error(data.error);
        if (data.games) {
          const expected = jobs[index]!.train ? 1 : 2;
          if (data.games.length !== expected) throw new Error('Unexpected game count for match job');
          result[index] = data.games;
          while (result[ready]) {
            ready++;
            if (ready - saved === arenaSavePairs) save();
          }
          start();
        } else {
          const scorer = scorers.get(data.model!);
          if (!scorer || !data.position) throw new Error('Missing inference route');
          const evaluation = jobs[index]!.recordBehavior
            ? await scorer.evaluate?.(data.position)
            : { logits: await scorer.score(data.position) };
          if (!evaluation) throw new Error('Missing behavior value scorer');
          if (!failed) worker.postMessage(evaluation);
        }
      } catch (error) {
        abort(error);
      }
    };
    start();
  })));
  save();
  return result;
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

async function main() {
  const { values, positionals } = parseArgs({ args: Bun.argv.slice(2), allowPositionals: true, options: {
    python: { type: 'string', default: 'python' }, workers: { type: 'string', default: '8' },
    threads: { type: 'string', default: '2' }, 'inference-threads': { type: 'string', default: '1' }, batch: { type: 'string', default: '128' },
    device: { type: 'string', default: 'cuda' }, generations: { type: 'string' },
    'training-pairs': { type: 'string', default: '48' }, 'arena-pairs': { type: 'string', default: '64' },
    'replay-data': { type: 'string' },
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
  const replayData = values['replay-data'] ? resolve(values['replay-data']) : undefined;
  const replayDigest = replayData ? Bun.CryptoHasher.hash('sha256', readFileSync(replayData), 'hex') : undefined;
  if (replayData) {
    const header = JSON.parse(readFileSync(replayData, 'utf8').split('\n', 1)[0]!);
    if (header.source !== 'verified-showdown-replays/1' || header.schema !== eliteSchema ||
        !(header.train?.matches >= 1 && header.validation?.matches >= 1)) throw new Error('Invalid verified replay dataset');
  }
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
    state.approved ??= existsSync(join(folder, 'progress.jsonl'))
      ? readFileSync(join(folder, 'progress.jsonl'), 'utf8').split('\n').flatMap(line => {
        try {
          const row = JSON.parse(line) as { event: string; generation: number; promoted?: boolean };
          return row.event === 'generation-complete' && row.promoted && Number.isSafeInteger(row.generation)
            ? [row.generation] : [];
        } catch { return []; }
      }) : [];
    save(statePath, state);
    log('start', { generation: state.generation, workers, device: values.device, threads: values.threads, inferenceThreads: values['inference-threads'], batch: values.batch, searchNodes: 0,
      arenaBlockPairs, arenaSavePairs, screeningCadence });
    for (let count = 0; count < limit && !state.plateau && !existsSync(stop); count++) {
      const generation = state.generation;
      const candidate = join(folder, 'model-' + generation + '.pt');
      const dataset = join(folder, 'positions-' + generation + '.jsonl');
      const replayPath = join(folder, 'replay-generation-' + generation + '.json');
      type ReplayFit = { path: string; digest: string; base: string; generation: number; failed?: boolean };
      let replay = existsSync(replayPath) ? read<ReplayFit>(replayPath) : undefined;
      if (!replay && !existsSync(dataset) && !existsSync(candidate)) {
        const queued = nextReplayDataset(folder, replayData && replayDigest ? { path: replayData, digest: replayDigest } : undefined);
        if (queued) {
          replay = { ...queued, base: state.best, generation };
          save(replayPath, replay);
        }
      }
      if (replay && !replay.failed && !existsSync(candidate)) {
        if (existsSync(stop)) break;
        try {
          if (Bun.CryptoHasher.hash('sha256', readFileSync(replay.path), 'hex') !== replay.digest) throw new Error('Replay dataset changed');
          log('replay-fit-start', { generation, dataset: replay.digest, epochs: 1, base: replay.base });
          const fit = Bun.spawn([values.python!, 'tools/train-elite.py', replay.path, candidate, '--initialize', replay.base,
            '--device', values.device!, '--cpu-threads', values.threads!, '--batch', values.batch!,
            '--epochs', '1', '--lr', '0.00005', '--seed', String(84100 + generation)], { stdout: 'pipe', stderr: 'inherit' });
          for await (const line of lines(fit.stdout)) {
            const row = JSON.parse(line);
            if (row.epoch) log('replay-fit-epoch', { ...row, generation, dataset: replay.digest });
          }
          if (await fit.exited !== 0 || !existsSync(candidate)) throw new Error('Replay fit failed');
        } catch (error) {
          if (existsSync(candidate)) throw error;
          replay.failed = true;
          save(replayPath, replay);
          log('replay-fit-failed', { generation, message: error instanceof Error ? error.message : String(error) });
        }
      }
      const replayGeneration = Boolean(replay && !replay.failed && existsSync(candidate));
      if (replay) save(join(folder, 'replay-dataset-' + replay.digest + '.json'), replay);
      const archive = readdirSync(folder).flatMap(name => {
        const match = /^model-(\d+)\.pt$/.exec(name);
        const previous = match ? Number(match[1]) : 0;
        return previous > 0 && previous < generation ? [{ generation: previous, path: join(folder, name) }] : [];
      });
      const historicalTraining = historicalPool(archive, [state.latest, state.best], generation, 0x7ab41c79);
      const approved = archive.filter(model => state.approved!.includes(model.generation));
      const generate = (id: number, stream: number, models: Job['models'], mode: MatchMode, held: boolean,
        seedGeneration = generation): Job => {
        const seed = scramble(scramble(445901, seedGeneration, stream), id, 0x5c1834ec);
        const rng = new PRNG(battleSeed(seed));
        return { id, seed, models, ...mode, teams: [pool.drawTeam(rng, base => holdout(base) === held),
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
      if (!replayGeneration && !existsSync(dataset)) {
        // Preserve the match count and opponent mix while drawing fresh teams for every game.
        const spawnJobs = Array.from({ length: trainPairs * 2 }, (_, id) => {
          const { slot, held, candidateSide } = trainingMatch(id, trainPairs);
          const opponent = trainingOpponent(slot, state.latest, state.best, historicalTraining);
          return generate(id, 0x61c46852, [state.latest, opponent], { train: true, candidateSide }, held);
        });
        const games = await withScorers(spawnJobs.flatMap(job => job.models),
          scorers => withWorkers(catalog.opponentSets, Math.min(spawnJobs.length, workers),
            poolWorkers => playBlock(spawnJobs, scorers, poolWorkers)));
        const partitions = { train: 0, validation: 0 };
        const rows = games.flatMap(([game], id) => {
          if (game!.score === null) return [];
          const split = trainingMatch(id, trainPairs).held ? 'validation' : 'train';
          return game!.rows.map(row => {
            partitions[split]++;
            return { ...row, pair: id, mirror: 0, split };
          });
        });
        if (!partitions.train || !partitions.validation) throw new Error('Missing completed training or validation matches');
        const online = priorityRows(folder, partitions.train);
        const meta = { schema: eliteSchema, buckets, scalars, tokenFields, selfPlay: true, pairing: 'single', generation, poolId };
        writeFileSync(dataset + '.partial', [meta, ...rows, ...online].map(row => JSON.stringify(row)).join('\n') + '\n');
        renameSync(dataset + '.partial', dataset);
        const opponents: Record<string, number> = {};
        for (const job of spawnJobs) {
          if (trainingMatch(job.id, trainPairs).held) continue;
          const path = job.models[1];
          const frozen = historicalTraining.find(model => model.path === path);
          const label = path === state.latest ? 'latest' : path === state.best ? 'incumbent' :
            frozen ? 'model-' + frozen.generation : path;
          opponents[label] = (opponents[label] ?? 0) + 1;
        }
        log('self-play', { generation, ...partitions, priorityPositions: online.length, games: games.length, pairing: 'single', opponents,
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
      const playArena = async (rows: ArenaRow[], phase: Phase, persist: () => void, confirmation?: Arena) => {
        if (existsSync(stop)) return;
        const incumbent = confirmation && rows[0]?.label === 'incumbent' ? rows[0] : undefined;
        const stopIncumbent = () => {
          if (!incumbent || !confirmation) return false;
          if (confirmation.incumbentStop) return true;
          const decision = confirmationStop(incumbent, generation, rows.length);
          if (!decision) return false;
          confirmation.incumbentStop = decision;
          persist();
          log('confirmation-stop', { generation, phase, reference: incumbent.label, budget: incumbent.budget,
            tried: incumbent.tally.tried, reason: 'promotion-unreachable', incumbentStop: decision });
          return true;
        };
        stopIncumbent();
        if (arenaFinished(rows, confirmation?.incumbentStop)) return;
        await withScorers([candidate, ...rows.map(row => row.model)], scorers =>
          withWorkers(catalog.opponentSets, workers, async poolWorkers => {
            for (const row of rows) {
              const { model, label, budget, tally } = row;
              while (tally.tried < budget && !existsSync(stop)) {
                if (row === incumbent && stopIncumbent()) break;
                const blockSize = row === incumbent ? arenaSavePairs - tally.tried % arenaSavePairs : arenaBlockPairs;
                const jobs = Array.from({ length: Math.min(blockSize, budget - tally.tried) }, (_, offset) =>
                  generate(tally.tried + offset, arenaStream[phase], [candidate, model], { train: false }, true, phase === 'benchmark' ? 0 : generation));
                await playBlock(jobs, scorers, poolWorkers, {
                  stopped: () => existsSync(stop),
                  save: games => {
                    for (const pair of games) {
                      tally.tried++;
                      if (pair.some(game => game.score === null)) continue;
                      tally.complete++;
                      tally.points += pair.reduce((total, game) => total + game.score!, 0) / 2;
                    }
                    persist();
                    log('arena', { generation, phase, reference: label, budget, ...arenaInterval(tally, generation, rows.length) });
                  },
                });
              }
            }
          }));
      };
      const legacyPath = join(folder, 'arena-' + generation + '.json');
      const previousPath = join(folder, 'arena-v2-' + generation + '.json');
      const path = existsSync(previousPath) ? previousPath : join(folder, 'arena-v3-' + generation + '.json');
      let phase: Phase | 'training-only';
      let rows: ArenaRow[];
      let benchmark: ArenaRow | undefined;
      let incumbentStop: ConfirmationStop | undefined;
      if (existsSync(legacyPath)) {
        // Keep the original tally, match stream and budget for an in-flight legacy arena.
        phase = 'legacy';
        const saved = read<Tally[]>(legacyPath);
        const budget = arenaPairs + Math.floor(arenaPairs / 4) * (generation - 1);
        rows = arenaRows(state.best, arenaPairs).map((row, i) => ({ ...row, budget, tally: saved[i]! }));
        await playArena(rows, phase, () => save(legacyPath, rows.map(row => row.tally)));
      } else if (!existsSync(path) && !replayGeneration && !shouldScreen(generation)) {
        phase = 'training-only';
        rows = [];
      } else {
        const arena: Arena = existsSync(path) ? read<Arena>(path) : replayGeneration ? {
          version: 3, phase: 'confirm', reason: 'replay-pretraining',
          rows: approvedArenaRows(bootstrap, state.best, approved, generation, arenaPairs, 'confirm'),
          benchmark: progressBenchmark(generation, arenaPairs),
        } : {
          version: 3, phase: 'screen', rows: approvedArenaRows(bootstrap, state.best, approved, generation, arenaPairs, 'screen'),
        };
        if (!existsSync(path)) {
          save(path, arena);
          log(arena.phase === 'confirm' ? 'confirmation-start' : 'screen-start', { generation, reason: arena.reason,
            references: arena.rows.map(row => ({ reference: row.label, budget: row.budget })) });
        }
        if (arena.phase === 'screen') {
          await playArena(arena.rows, 'screen', () => save(path, arena));
          if (arena.rows.some(row => row.tally.tried < row.budget)) break;
          const reason = confirmationReason(generation, arena.rows, arena.version === 3);
          if (reason) {
            const confirmation: Arena = { phase: 'confirm', reason, version: arena.version,
              rows: arena.version === 3 ? approvedArenaRows(bootstrap, state.best, approved, generation, arenaPairs, 'confirm')
                : arenaRows(state.best, arenaPairs, true, historicalPool(archive, [state.best], generation, 0x342187ad)),
              benchmark: arena.version === 3 ? progressBenchmark(generation, arenaPairs) : undefined };
            save(join(folder, 'screen-' + generation + '.json'), arena);
            save(path, confirmation);
            Object.assign(arena, confirmation);
            log('confirmation-start', { generation, reason,
              references: arena.rows.map(row => ({ reference: row.label, budget: row.budget })) });
          }
        }
        if (arena.phase === 'confirm') {
          const ordinary = !replayGeneration && arena.reason !== 'replay-pretraining';
          await playArena(arena.rows, 'confirm', () => save(path, arena), ordinary ? arena : undefined);
        }
        ({ phase, rows, benchmark, incumbentStop } = arena);
        if (benchmark && arenaFinished(rows, incumbentStop) && benchmark.tally.tried < benchmark.budget) {
          if (existsSync(stop)) break;
          log('benchmark-start', { generation, references: [{ reference: benchmark.label, budget: benchmark.budget }] });
          await playArena([benchmark], 'benchmark', () => save(path, arena));
          if (benchmark.tally.tried < benchmark.budget) break;
        }
      }
      if (!arenaFinished(rows, incumbentStop)) break;
      const bounds = rows.map(row => arenaInterval(row.tally, generation, rows.length));
      const confirmed = phase === 'confirm' || phase === 'legacy';
      const promoted = confirmed && !incumbentStop && bounds[0]!.low > improvement &&
        (phase === 'legacy' || bounds.slice(1).every(bound => bound.high >= 0.45));
      if (promoted) {
        state.best = candidate;
        state.approved.push(generation);
      }
      if (confirmed && !replayGeneration) {
        state.weak = !incumbentStop && !promoted && rows[0]!.budget >= minimumWeakPairs && bounds[0]!.high < improvement ? state.weak + 1 : 0;
      }
      state.plateau = state.weak >= 4;
      const replayRejected = replayGeneration && bounds[0]!.high < 0.5;
      if (!replayRejected) state.latest = candidate;
      state.generation++;
      save(statePath, state);
      log('generation-complete', { generation, phase, references: rows.map(row => row.label),
        promoted, plateau: state.plateau, next: state.generation, bounds,
        ...(incumbentStop ? { incumbentStop } : {}),
        ...(replayGeneration ? { source: 'verified-showdown-replays', replayAcceptedForSelfPlay: !replayRejected } : {}),
        benchmark: benchmark ? arenaInterval(benchmark.tally, generation, 1) : undefined });
    }
  } catch (error) {
    log('failure', { message: error instanceof Error ? error.stack : String(error) });
    throw error;
  } finally {
    unlinkSync(lock);
  }
}

if (import.meta.main) await main();
