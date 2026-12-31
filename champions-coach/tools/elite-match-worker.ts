import { Battle, PRNG } from 'pokemon-showdown';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import { enumerateChoices, enumerateReplacements, type Player } from '../src/choices';
import { eliteEncoder, externalBcInput } from '../src/elite-observation';
import type { SmogonSet } from '../src/smogon-priors';
import { scorePolicy } from './experiment-policy';
import { battleSeed, previewChoices, scramble } from './paired-match';
import { formatid, type Entry } from './training-pool';

export type Position = ReturnType<ReturnType<typeof eliteEncoder>>;
export type MatchMode = { train: true; candidateSide: Player } | { train: false };
export type Job = { id: number; seed: number; teams: [Entry[], Entry[]]; models: [string, string];
  recordBehavior?: true; temperature?: number; closedSheets?: true;
  recordExternalChoices?: true;
  previewModels?: [string,string];
  policyArena?: { candidateTemperature: number; deadlineMs: number } } & MatchMode;
type Behavior = { baseline: number; logProbability: number; protocol: string; side: Player };
type Inference = { logits: number[]; value?: number };
type Decision = Position & { selected: number; side: Player; behavior?: Behavior };
export type Game = { score: number | null; rows: (Omit<Decision, 'side'> & { y: number })[];
  externalLabels?: { eligible: number; mapped: number };
  arena?: { turns: number; decisions: [number, number]; maxDecisionMs: [number, number]; aborted?: string } };
const sides = ['p1', 'p2'] as const;
let encode: ReturnType<typeof eliteEncoder>;
let waiting: ((inference: Inference) => void) | undefined;

function request(model: string, position: Position) {
  return new Promise<Inference>(resolve => {
    waiting = resolve;
    self.postMessage({ model, position });
  });
}

function pick(logits: number[], draw: number, temperature: number) {
  const max = Math.max(...logits);
  if (!temperature) return { selected: logits.indexOf(max), logProbability: 0 };
  const scaled = logits.map(value => (value - max) / temperature);
  const weights = scaled.map(value => Math.exp(value));
  const sum = weights.reduce((total, weight) => total + weight, 0);
  let mass = draw * sum;
  const selected = weights.findIndex((weight, i) => (mass -= weight) <= 0 || i === weights.length - 1);
  return { selected, logProbability: scaled[selected]! - Math.log(sum) };
}

async function game(job: Job, candidate: Player): Promise<Game> {
  const battle = new Battle({ formatid, seed: battleSeed(job.seed),
    p1: { name: 'p1', team: structuredClone(job.teams[0]) },
    p2: { name: 'p2', team: structuredClone(job.teams[1]) } });
  const rng = [0, 1].map(index => new PRNG(battleSeed(scramble(job.seed, index, 0xde003154))));
  const rows: Decision[] = [];
  let externalEligible = 0;
  const arena = job.policyArena;
  const decisions: [number, number] = [0, 0];
  const maxDecisionMs: [number, number] = [0, 0];
  const abort = (reason: string): Game => ({ score: null, rows: [],
    arena: { turns: battle.turn, decisions, maxDecisionMs, aborted: reason } });
  let steps = 0;
  const visibleOffset = {p1:0,p2:0};
  while (!battle.ended && battle.turn <= 100 && steps++ < 800) {
    const commands: [Player, string][] = [];
    for (const side of sides) {
      const start = arena ? performance.now() : 0;
      const phase = battle[side].requestState;
      if (job.closedSheets && battle.log.some(line => line.startsWith('|showteam|'))) return abort('open-team-sheet');
      if ((arena || job.closedSheets) && phase === 'move' && battle[side].activeRequest?.active?.some((request: any) =>
        request?.maybeTrapped || request?.maybeLocked || request?.maybeDisabled)) return abort('uncertain-private-legality');
      const options = phase === 'teampreview' ? previewChoices(battle, side) :
        phase === 'switch' ? enumerateReplacements(battle, side) :
        phase === 'move' ? enumerateChoices(battle, side, true, true) : undefined;
      if (!options) continue;
      if (!options.length) {
        if (arena || job.closedSheets) return abort('unsupported-empty-menu');
        commands.push([side, 'default']);
        continue;
      }
      const index = side === candidate ? 0 : 1;
      const draw = rng[index]!.random();
      const moveModel = job.models[index]!;
      const model = phase === 'teampreview' ? job.previewModels?.[index] ?? moveModel : moveModel;
      const protocols = options.map(option => option.protocol);
      if (model === 'openvgc:61000') {
        const log = extractChannelMessages(battle.log.slice(visibleOffset[side]).join('\n'), [0])[0]!;
        visibleOffset[side] = battle.log.length;
        const payload = {uid:job.id+':'+candidate+':'+side, side, log, request: battle[side].activeRequest,
          previewKey:job.previewModels ? job.seed+':'+side : undefined};
        const answer = await request(model, {openvgc: payload} as unknown as Position);
        // The external adapter returns Showdown's own command encoded as character codes.
        const command = String.fromCharCode(...answer.logits);
        if (!/^(team [1-6]{4}|(?:move |switch |pass).*)$/.test(command)) return abort('external-choice:'+command.slice(0,80));
        if (job.recordExternalChoices && phase !== 'teampreview' && options.length > 1) {
          externalEligible++;
          const selected = protocols.indexOf(command);
          if (selected !== -1) rows.push({ ...encode(battle, side, protocols), selected, side });
        }
        commands.push([side,command]);
        continue;
      }
      const bc = model.startsWith('nolelle:');
      const sharedPreview = phase === 'teampreview' && job.models.some(m => m.startsWith('nolelle:'));
      const position = { ...encode(battle, side, protocols), ...(bc && !sharedPreview ? {bc: externalBcInput(battle,side,protocols)} : {}) };
      const reference = model.startsWith('exponent:');
      const weights = reference ? scorePolicy(options, { name: model, exponent: Number(model.slice(9)) }) : [];
      const { logits, value } = sharedPreview || model === 'uniform:cts' ? { logits: protocols.map(() => 0) } :
        options.length === 1 && !job.recordBehavior ? { logits: [0] } : reference
        ? { logits: weights.map(row => row.legal ? row.value : -1e6) }
        : await request(model, position);
      if (logits.length !== protocols.length || !logits.every(Number.isFinite)) throw new Error('Invalid inference logits');
      const temperature = arena ? (index === 0 ? arena.candidateTemperature : 0) :
        job.temperature ?? (job.train || reference ? 0.9 : 0);
      const { selected, logProbability } = pick(logits, draw, temperature);
      const protocol = protocols[selected];
      if (!protocol) throw new Error('Selected action was not legal');
      if (phase==='teampreview' && moveModel==='openvgc:61000') {
        const log=extractChannelMessages(battle.log.join('\n'),[0])[0]!;
        visibleOffset[side]=battle.log.length;
        const payload={uid:job.id+':'+candidate+':'+side,side,log,request:battle[side].activeRequest,forced:protocol};
        const answer=await request(moveModel,{openvgc:payload} as unknown as Position);
        if(String.fromCharCode(...answer.logits)!==protocol)throw Error('Selected bring mismatch');
      }
      if (arena) {
        const elapsed = performance.now() - start;
        decisions[index]++;
        maxDecisionMs[index] = Math.max(maxDecisionMs[index], elapsed);
        if (elapsed >= arena.deadlineMs) return abort((index === 0 ? 'candidate' : 'g37') + '-decision-timeout');
      }
      if (job.train && !job.recordExternalChoices) {
        let behavior: Behavior | undefined;
        if (job.recordBehavior) {
          if (value === undefined || !Number.isFinite(value) || value < 0 || value > 1) throw new Error('Invalid behavior baseline');
          behavior = { baseline: value, logProbability, protocol, side };
        }
        rows.push({ ...position, selected, side, ...(behavior ? { behavior } : {}) });
      }
      commands.push([side, protocol]);
    }
    if (!commands.length) throw new Error('No requests to advance league match');
    const start = battle.log.length;
    battle.sentLogPos = start;
    for (const [side, command] of commands) {
      if (!battle.choose(side, command)) {
        if (job.models.includes('openvgc:61000')) return abort('simulator-rejected:'+battle[side].choice.error);
        throw new Error('Invalid simulator choice: ' + battle[side].choice.error);
      }
    }
    if (battle.log.slice(start).some(line => /^\|(?:error|bigerror)\||STACK LIMIT EXCEEDED|LINE LIMIT EXCEEDED/.test(line))) {
      throw new Error('Showdown reported a simulator error');
    }
  }
  const score = !battle.ended ? null : battle.winner ? Number(battle.winner === candidate) : 0.5;
  if (arena) return score === null ? abort('battle-cap') : { score, rows: [],
    arena: { turns: battle.turn, decisions, maxDecisionMs } };
  return { score, ...(job.recordExternalChoices ? { externalLabels: { eligible: externalEligible, mapped: rows.length } } : {}),
    rows: score === null ? [] : rows.map(({ side, ...row }) =>
    ({ ...row, y: battle.winner ? Number(battle.winner === side) : 0.5 })) };
}

self.onmessage = async ({ data }: MessageEvent<{ priors: SmogonSet[] } | { job: Job } | Inference>) => {
  try {
    if ('priors' in data) encode = eliteEncoder(data.priors);
    else if ('logits' in data) {
      const resolve = waiting;
      waiting = undefined;
      if (!resolve) throw new Error('Unexpected inference response');
      resolve(data);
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
