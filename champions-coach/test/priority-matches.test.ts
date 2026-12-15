import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { eliteSchema, tokenFields, scalars } from '../src/elite-observation';
import { priorityRows } from '../tools/priority-matches';

test('completed browser matches add prioritized rows without changing the validation split or taking over training', () => {
  const run = mkdtempSync(join(tmpdir(), 'champions-priority-'));
  try {
    const folder = join(run, 'priority-matches');
    mkdirSync(folder);
    const token = { cat: Array(tokenFields).fill(0), num: Array(scalars).fill(0) };
    const game = { schema: eliteSchema, rows: [{ state: [token], actions: [token], y: 1, selected: 0 }] };
    writeFileSync(join(folder, crypto.randomUUID() + '.json'), JSON.stringify(game));
    writeFileSync(join(folder, crypto.randomUUID() + '.json'), JSON.stringify({ ...game, schema: 'unknown' }));
    writeFileSync(join(folder, crypto.randomUUID() + '.json.partial'), JSON.stringify(game));
    expect(priorityRows(run, 6)).toHaveLength(2);
    const rows = priorityRows(run, 100);
    expect(rows).toHaveLength(3);
    expect(new Set(rows.map(row => row.pair)).size).toBe(1);
    expect(rows.every(row => row.split === 'train' && row.y === 1)).toBe(true);
  } finally { rmSync(run, { recursive: true, force: true }); }
});
