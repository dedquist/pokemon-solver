import { expect, test } from 'bun:test';
import { approvedArenaRows, arenaInterval, arenaRows, arenaStream, confirmationReason, confirmationStop, historicalPool, improvement, progressBenchmark, shouldScreen, trainingMatch, trainingOpponent }
  from '../tools/elite-league-schedule';

const archive = Array.from({ length: 24 }, (_, i) => ({ generation: i + 1, path: 'm' + (i + 1) }));

test('sampled historical models span different eras and do not duplicate active models', () => {
  const chosen = historicalPool(archive, ['m23', 'm24'], 25, 771);
  expect(historicalPool([...archive].reverse(), ['m23', 'm24'], 25, 771)).toEqual(chosen);
  expect(chosen.map(model => Math.min(2, Math.floor((model.generation - 1) / 7)))).toEqual([0, 1, 2]);
  expect(chosen.every(model => model.generation < 23)).toBe(true);
  expect(historicalPool(archive.slice(0, 2), ['m2'], 3, 771)).toEqual([archive[0]!]);
});

test('older opponents get eight of 36 development pairs while validation stays separate', () => {
  const history = archive.slice(0, 3);
  const plans = Array.from({ length: 48 }, (_, id) => trainingOpponent(id, 'current', 'best', history));
  const training = plans.filter((_, id) => id % 4 !== 1);
  expect(plans.filter((_, id) => id % 4 === 1)).toEqual(Array(12).fill('best'));
  expect(training.filter(name => history.some(model => model.path === name))).toHaveLength(8);
  expect(training.filter(name => ['best', 'current'].includes(name))).toHaveLength(22);
  expect(training.filter(name => name.startsWith('exponent:'))).toHaveLength(6);
});

test('fixed screen stays cheap and confirmation uses fresh pairs and includes history', () => {
  const screen = arenaRows('best', 64);
  expect(screen.map(row => row.budget)).toEqual([32, 32, 32]);
  expect(confirmationReason(10, screen)).toBeUndefined();
  screen.forEach(row => row.tally = { tried: 32, complete: 32, points: 15 });
  expect(confirmationReason(31, screen)).toBeUndefined();
  expect(confirmationReason(30, screen)).toBe('milestone');
  screen[0]!.tally.points = 18;
  expect(confirmationReason(31, screen)).toBe('promising');
  const confirm = arenaRows('best', 64, true, archive.slice(0, 3));
  expect(confirm.map(row => row.budget)).toEqual([512, 64, 64, 64, 64, 64]);
  expect(confirm.every(row => row.tally.tried === 0)).toBe(true);
  expect(new Set(Object.values(arenaStream)).size).toBe(4);
  const missing = arenaInterval({ tried: 512, complete: 400, points: 200 }, 32, 6);
  expect(missing.low).toBeLessThan(0.5);
  expect(missing.high).toBeGreaterThan(0.5);
});

test('random training games keep the opponent slots and balance the model sides within each split', () => {
  const games = Array.from({ length: 96 }, (_, id) => trainingMatch(id, 48));
  for (const [held, count] of [[false, 36], [true, 12]] as const) {
    for (const side of ['p1', 'p2']) {
      expect(games.filter(game => game.held === held && game.candidateSide === side)).toHaveLength(count);
    }
  }
  expect(games.slice(48).map(game => game.slot)).toEqual(games.slice(0, 48).map(game => game.slot));
});

test('screen and confirmation sample approved nets and schedule 4.8 as a separate milestone measurement', () => {
  const prior = archive.slice(10, 15);
  const screen = approvedArenaRows('bootstrap', 'm15', prior, 19, 64, 'screen');
  expect(screen).toEqual(approvedArenaRows('bootstrap', 'm15', [...prior].reverse(), 19, 64, 'screen'));
  expect(screen).toHaveLength(3);
  expect(new Set(screen.map(row => row.model)).size).toBe(3);
  expect(screen.every(row => row.budget === 32 && ['bootstrap', ...prior.map(model => model.path)].includes(row.model))).toBe(true);
  for (const row of screen) row.tally = { tried: 32, complete: 32, points: 18 };
  expect(confirmationReason(19, screen, true)).toBe('promising');
  const confirm = approvedArenaRows('bootstrap', 'm15', prior, 19, 64, 'confirm');
  expect(confirm[0]).toMatchObject({ model: 'm15', label: 'incumbent', budget: 512 });
  expect(confirm.slice(1).every(row => row.budget === 64 && row.model !== 'm15')).toBe(true);
  expect(confirm.every(row => !row.model.startsWith('exponent:'))).toBe(true);
  expect(progressBenchmark(19, 64)).toBeUndefined();
  expect(progressBenchmark(20, 64)).toMatchObject({ model: 'exponent:4.8', budget: 64 });
});

test('screening runs on multiples of five and keeps the separate ten-generation benchmark', () => {
  const screened = Array.from({ length: 20 }, (_, i) => i + 1).filter(shouldScreen);
  expect(screened).toEqual([5, 10, 15, 20]);
  expect(screened.filter(generation => progressBenchmark(generation, 64))).toEqual([10, 20]);
});

test('confirmation stops only when the full budget rules out promotion and a weak result', () => {
  const [row] = arenaRows('best', 64, true);
  const stop = () => confirmationStop(row!, 535, 2);
  expect(stop()).toBeUndefined();
  row!.tally = { tried: 320, complete: 320, points: 160 };
  expect(stop()).toBeUndefined(); // A perfect finish can still promote.
  row!.tally = { tried: 384, complete: 384, points: 192 };
  expect(stop()).toBeUndefined(); // Promotion is impossible, but the plateau result is open.
  row!.tally = { tried: 416, complete: 400, points: 195 };
  const decision = stop();
  expect(decision?.skippedPairs).toBe(96);
  expect(decision!.bestPossibleLow).toBe(arenaInterval({ tried: 512, complete: 496, points: 291 }, 535, 2).low);
  expect(decision!.worstPossibleHigh).toBe(arenaInterval({ tried: 512, complete: 496, points: 195 }, 535, 2).high);
  expect(decision!.bestPossibleLow).toBeLessThanOrEqual(improvement);
  expect(decision!.worstPossibleHigh).toBeGreaterThanOrEqual(improvement);
  row!.tally = { tried: 512, complete: 496, points: 195 };
  expect(stop()).toBeUndefined();
});
