import { expect, test } from 'bun:test';
import { playBlock } from '../tools/elite-league';
import type { Game, Job } from '../tools/elite-match-worker';

test('persists match pairs in seed order, drains the active jobs, and resumes with the same workers', async () => {
  const started: number[] = [];
  const receive = (_event: MessageEvent) => {};
  const workers = Array.from({ length: 4 }, () => {
    let handler = receive;
    return {
      set onmessage(value: typeof receive) { handler = value; },
      postMessage({ job }: { job: Job }) {
        started.push(job.id);
        const games: Game[] = [{ score: job.id, rows: [] }, { score: 0, rows: [] }];
        setTimeout(() => handler({ data: { games } } as MessageEvent), job.id % 4 === 0 ? 8 : 1);
      },
    } as unknown as Worker;
  });
  const jobs = Array.from({ length: 137 }, (_, id): Job => ({
    id, seed: id, teams: [[], []], models: ['exponent:1', 'exponent:4.8'], train: false,
  }));
  const saved: number[] = [];
  const chunkSizes: number[] = [];
  const save = (pairs: Game[][]) => {
    chunkSizes.push(pairs.length);
    saved.push(...pairs.map(pair => pair[0]!.score!));
  };
  await playBlock(jobs.slice(0, 128), new Map(), workers, { save, stopped: () => saved.length >= 32 });
  expect(chunkSizes[0]).toBe(32);
  expect(saved).toEqual(started);
  expect(saved.length).toBeLessThan(128);

  await playBlock(jobs.slice(saved.length), new Map(), workers, { save, stopped: () => false });
  expect(saved).toEqual(jobs.map(job => job.id));
  expect(started).toEqual(saved);
  expect(chunkSizes.every(size => size > 0 && size <= 32)).toBe(true);
});
