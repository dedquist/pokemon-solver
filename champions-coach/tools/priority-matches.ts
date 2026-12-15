import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { buckets, eliteSchema, scalars, tokenFields } from '../src/elite-observation';
import type { Position } from './elite-match-worker';

type Row = Position & { selected: number; y: number };
function validTokens(tokens: unknown, limit: number) {
  return Array.isArray(tokens) && tokens.length > 0 && tokens.length <= limit && tokens.every(token =>
    Array.isArray(token?.cat) && token.cat.length === tokenFields &&
    token.cat.every((v: number) => Number.isInteger(v) && v >= 0 && v < buckets) &&
    Array.isArray(token.num) && token.num.length === scalars && token.num.every(Number.isFinite));
}

export function priorityRows(run: string, trainingPositions: number) {
  const directory = join(run, 'priority-matches');
  const limit = Math.floor(trainingPositions / 3);
  const added: (Row & { pair: string; split: 'train'; mirror: number })[] = [];
  if (!limit || !existsSync(directory)) return added;
  const matches = readdirSync(directory, { withFileTypes: true })
    .filter(file => file.isFile() && /^[0-9a-f-]{36}\.json$/.test(file.name))
    .flatMap(file => {
      try {
        const path = join(directory, file.name);
        const stat = statSync(path);
        return stat.size > 0 && stat.size <= 16_000_000 ? [{ path, id: file.name, at: stat.mtimeMs }] : [];
      } catch { return []; }
    }).sort((a, b) => b.at - a.at || a.id.localeCompare(b.id)).slice(0, 64);
  const games = matches.flatMap(match => {
    try {
      const file = JSON.parse(readFileSync(match.path, 'utf8')) as { schema: string; rows: Row[] };
      if (file.schema !== eliteSchema || !Array.isArray(file.rows) || !file.rows.length || file.rows.length > 150 ||
          !file.rows.every(row => (row?.y === 0 || row?.y === 0.5 || row?.y === 1) &&
            validTokens(row.state, 2048) && validTokens(row.actions, 1024) && Number.isInteger(row.selected) &&
            row.selected >= 0 && row.selected < row.actions.length)) return [];
      return [{ id: match.id, rows: file.rows }];
    } catch { return []; }
  });
  const longest = Math.max(0, ...games.map(game => game.rows.length));
  for (let repeat = 0; repeat < 3 && added.length < limit; repeat++) {
    for (let index = 0; index < longest && added.length < limit; index++) {
      for (const game of games) {
        const row = game.rows[index];
        if (row) added.push({ ...row, pair: 'human-' + game.id, split: 'train', mirror: 0 });
        if (added.length === limit) break;
      }
    }
  }
  return added;
}
