import { Battle, PRNG } from 'pokemon-showdown';
import { enumerateChoices, enumerateReplacements, type Player } from '../src/choices';
import { eliteEncoder } from '../src/elite-observation';
import type { SmogonSet } from '../src/smogon-priors';
import { scorePolicy } from './experiment-policy';
import { battleSeed, previewChoices, scramble } from './paired-match';
import { formatid, type Entry } from './training-pool';

export type Position = ReturnType<ReturnType<typeof eliteEncoder>>;
export type MatchMode = { train: true; candidateSide: Player } | { train: false };
export type Job = { id: number; seed: number; teams: [Entry[], Entry[]]; models: [string, string] } & MatchMode;
type Decision = Position & { selected: number; side: Player };
export type Game = { score: number | null; rows: (Omit<Decision, 'side'> & { y: number })[] };
const sides = ['p1', 'p2'] as const;
let encode: ReturnType<typeof eliteEncoder>;
let waiting: ((logits: number[]) => void) | undefined;

function request(model: string, position: Position) {
  return new Promise<number[]>(resolve => {
    waiting = resolve;
    self.postMessage({ model, position });
  });
}

function pick(logits: number[], draw: number, explore: boolean) {
  const max = Math.max(...logits);
  if (!explore) return logits.indexOf(max);
  const weights = logits.map(value => Math.exp((value - max) / 0.9));
  let mass = draw * weights.reduce((sum, weight) => sum + weight, 0);
  return weights.findIndex((weight, i) => (mass -= weight) <= 0 || i === weights.length - 1);
}

async function game(job: Job, candidate: Player): Promise<Game> {
  const battle = new Battle({ formatid, seed: battleSeed(job.seed),
    p1: { name: 'p1', team: structuredClone(job.teams[0]) },
    p2: { name: 'p2', team: structuredClone(job.teams[1]) } });
  const rng = [0, 1].map(index => new PRNG(battleSeed(scramble(job.seed, index, 0xde003154))));
  const rows: Decision[] = [];
  let steps = 0;
  while (!battle.ended && battle.turn <= 100 && steps++ < 800) {
    const commands: [Player, string][] = [];
    for (const side of sides) {
      const phase = battle[side].requestState;
      const options = phase === 'teampreview' ? previewChoices(battle, side) :
        phase === 'switch' ? enumerateReplacements(battle, side) :
        phase === 'move' ? enumerateChoices(battle, side, true, true) : undefined;
      if (!options) continue;
      if (!options.length) {
        commands.push([side, 'default']);
        continue;
      }
      const index = side === candidate ? 0 : 1;
      const draw = rng[index]!.random();
      const model = job.models[index]!;
      const protocols = options.map(option => option.protocol);
      const position = encode(battle, side, protocols);
      const reference = model.startsWith('exponent:');
      const weights = reference ? scorePolicy(options, { name: model, exponent: Number(model.slice(9)) }) : [];
      const logits = options.length === 1 ? [0] : reference
        ? weights.map(row => row.legal ? row.value : -1e6)
        : await request(model, position);
      if (logits.length !== protocols.length || !logits.every(Number.isFinite)) throw new Error('Invalid inference logits');
      const selected = pick(logits, draw, job.train || reference);
      const protocol = protocols[selected];
      if (!protocol) throw new Error('Selected action was not legal');
      if (job.train) rows.push({ ...position, selected, side });
      commands.push([side, protocol]);
    }
    if (!commands.length) throw new Error('No requests to advance league match');
    const start = battle.log.length;
    battle.sentLogPos = start;
    for (const [side, command] of commands) {
      if (!battle.choose(side, command)) throw new Error('Invalid simulator choice: ' + battle[side].choice.error);
    }
    if (battle.log.slice(start).some(line => /^\|(?:error|bigerror)\||STACK LIMIT EXCEEDED|LINE LIMIT EXCEEDED/.test(line))) {
      throw new Error('Showdown reported a simulator error');
    }
  }
  const score = !battle.ended ? null : battle.winner ? Number(battle.winner === candidate) : 0.5;
  return { score, rows: score === null ? [] : rows.map(({ side, ...row }) =>
    ({ ...row, y: battle.winner ? Number(battle.winner === side) : 0.5 })) };
}

self.onmessage = async ({ data }: MessageEvent<{ priors: SmogonSet[] } | { job: Job } | { logits: number[] }>) => {
  try {
    if ('priors' in data) encode = eliteEncoder(data.priors);
    else if ('logits' in data) {
      const resolve = waiting;
      waiting = undefined;
      if (!resolve) throw new Error('Unexpected inference response');
      resolve(data.logits);
    } else {
      const games = [];
      const candidateSides = data.job.train && data.job.candidateSide ? [data.job.candidateSide] : sides;
      for (const side of candidateSides) games.push(await game(data.job, side));
      self.postMessage({ games });
    }
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.stack : String(error) });
  }
};
