import { scramble } from './paired-match';

export const exponents = ['exponent:1', 'exponent:4.8'] as const;
export const improvement = 0.52;
export const minimumWeakPairs = 256;
export const screeningCadence = 5;

export function shouldScreen(generation: number) {
  return generation % screeningCadence === 0;
}
export type Frozen = { generation: number; path: string };

export function historicalPool(models: Frozen[], excluded: string[], generation: number, stream: number) {
  const available = models.filter(model => !excluded.includes(model.path))
    .sort((a, b) => a.generation - b.generation);
  const count = Math.min(3, available.length);
  return Array.from({ length: count }, (_, index) => {
    const start = Math.floor(index * available.length / count);
    const end = Math.floor((index + 1) * available.length / count);
    return available[start + scramble(generation, index, stream) % (end - start)]!;
  });
}

export function trainingMatch(id: number, slots: number) {
  const slot = id % slots;
  const candidateSide = id < slots ? 'p1' as const : 'p2' as const;
  return { slot, held: slot % 4 === 1, candidateSide };
}

export function trainingOpponent(id: number, latest: string, best: string, history: Frozen[]) {
  if (id % 4 === 1) return best;
  const slot = id % 12;
  if (history.length && (slot === 2 || slot === 6)) {
    const index = Math.floor(id / 12) * 2 + Number(slot === 6);
    return history[index % history.length]!.path;
  }
  if (id % 16 === 0) return exponents[0];
  if (id % 16 === 4) return exponents[1];
  return id % 3 === 0 ? best : latest;
}

export type Tally = { tried: number; complete: number; points: number };
export type Phase = 'legacy' | 'screen' | 'confirm' | 'benchmark';
export type ArenaRow = { model: string; label: string; budget: number; tally: Tally };
export type ConfirmationStop = { skippedPairs: number; bestPossibleLow: number; worstPossibleHigh: number };
export type Arena = {
  phase: 'screen' | 'confirm';
  rows: ArenaRow[];
  version?: 3;
  benchmark?: ArenaRow;
  reason?: 'milestone' | 'promising' | 'replay-pretraining';
  incumbentStop?: ConfirmationStop;
};

export const arenaStream: Record<Phase, number> = {
  legacy: 0x293d54c0,
  screen: 0x2510849c,
  confirm: 0x73c1eb54,
  benchmark: 0x428e14b3,
};

export function arenaRows(best: string, base: number, confirm = false, history: Frozen[] = []): ArenaRow[] {
  return [
    { model: best, label: 'incumbent', budget: confirm ? base * 8 : Math.min(base, 32) },
    ...exponents.map(model => ({ model, label: model, budget: confirm ? base : Math.min(base, 32) })),
    ...(confirm ? history.map(model => ({ model: model.path, label: 'model-' + model.generation, budget: base })) : []),
  ].map(row => ({ ...row, tally: { tried: 0, complete: 0, points: 0 } }));
}

export function approvedArenaRows(initial: string, best: string, approved: Frozen[], generation: number,
  base: number, phase: 'screen' | 'confirm'): ArenaRow[] {
  const pool = [{ generation: 0, path: initial }, ...approved];
  if (!pool.some(model => model.path === best)) pool.push({ generation: -1, path: best });
  const distinct = [...new Map(pool.map(model => [model.path, model])).values()];
  const sampled = historicalPool(distinct, phase === 'confirm' ? [best] : [], generation,
    phase === 'screen' ? 0x346ab95a : 0x90d58d82);
  const rows = sampled.map(model => ({
    model: model.path, label: model.path === best ? 'incumbent' : model.generation === 0 ? 'initial' : 'model-' + model.generation,
    budget: phase === 'screen' ? Math.min(base, 32) : base,
  }));
  if (phase === 'confirm') rows.unshift({ model: best, label: 'incumbent', budget: base * 8 });
  return rows.map(row => ({ ...row, tally: { tried: 0, complete: 0, points: 0 } }));
}

export function progressBenchmark(generation: number, base: number): ArenaRow | undefined {
  if (generation % 10 === 0) {
    return { model: exponents[1], label: exponents[1], budget: base, tally: { tried: 0, complete: 0, points: 0 } };
  }
}


export function confirmationReason(generation: number, screen: ArenaRow[], approvedOnly = false): Arena['reason'] {
  if (screen.some(({ tally, budget }) => tally.tried < budget)) return;
  if (generation % 10 === 0) return 'milestone';
  if (approvedOnly) {
    const score = screen.reduce((sum, row) => sum + row.tally.points / row.budget, 0) / screen.length;
    return score >= 0.55 ? 'promising' : undefined;
  }
  if (screen[0]!.tally.points / screen[0]!.budget >= 0.55 &&
      screen.slice(1).every(({ tally, budget }) => tally.points / budget >= 0.40)) return 'promising';
}

export function arenaInterval(tally: Tally, generation: number, references: number) {
  // Screen outcomes never enter confirmation's interval. Spend a separate
  // error budget each generation.
  const alpha = 0.05 / (references * generation * (generation + 1));
  const err = tally.tried ? Math.sqrt(Math.log(2 / alpha) / (2 * tally.tried)) : Infinity;
  return { score: tally.complete ? tally.points / tally.complete : null,
    low: tally.tried ? Math.max(0, tally.points / tally.tried - err) : 0,
    high: tally.tried ? Math.min(1, (tally.points + tally.tried - tally.complete) / tally.tried + err) : 1,
    ...tally };
}

export function confirmationStop({ tally, budget }: ArenaRow, generation: number, references: number): ConfirmationStop | undefined {
  const skippedPairs = budget - tally.tried;
  if (!tally.tried || skippedPairs <= 0) return;
  // Keep the original denominator and the pairs already capped. Future pairs
  // are complete wins for the best lower bound and complete losses for the
  // worst upper bound.
  const completed = { tried: budget, complete: tally.complete + skippedPairs, points: tally.points };
  const worstPossibleHigh = arenaInterval(completed, generation, references).high;
  const bestPossibleLow = arenaInterval({ ...completed, points: tally.points + skippedPairs }, generation, references).low;
  if (bestPossibleLow <= improvement && (budget < minimumWeakPairs || worstPossibleHigh >= improvement)) {
    return { skippedPairs, bestPossibleLow, worstPossibleHigh };
  }
}
