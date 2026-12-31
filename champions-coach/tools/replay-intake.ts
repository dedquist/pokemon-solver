import { existsSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { eliteSchema } from '../src/elite-observation';

export function nextReplayDataset(folder: string, explicit?: { path: string; digest: string }) {
  const pending = (digest: string) => !existsSync(join(folder, 'replay-dataset-' + digest + '.json'));
  if (explicit && pending(explicit.digest)) return explicit;
  const parent = dirname(folder);
  const ready = readdirSync(parent, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && entry.name.startsWith('replay-'))
    .flatMap(entry => {
      try {
        const directory = join(parent, entry.name);
        const manifest = JSON.parse(readFileSync(join(directory, 'import-progress.json'), 'utf8'));
        const file = manifest.output ?? 'dataset.jsonl';
        const time = Date.parse(manifest.updatedAt);
        if (manifest.stage !== 'ready' || !Number.isFinite(time) || typeof manifest.dataset !== 'string' ||
            !/^[0-9a-f]{64}$/.test(manifest.dataset) || typeof file !== 'string' ||
            !/^[^\\/:]+\.jsonl$/i.test(file) || !pending(manifest.dataset)) return [];
        return [{ path: join(directory, file), digest: manifest.dataset as string, time }];
      } catch {
        return [];
      }
    }).sort((a, b) => a.time - b.time || a.path.localeCompare(b.path));
  for (const { path, digest } of ready) {
    let data: Buffer;
    try {
      data = readFileSync(path);
      if (Bun.CryptoHasher.hash('sha256', data, 'hex') !== digest) continue;
      const newline = data.indexOf(10);
      if (newline < 0) continue;
      const header = JSON.parse(data.toString('utf8', 0, newline));
      if (header.source !== 'verified-showdown-replays/1' || header.schema !== eliteSchema ||
          header.replayStats !== 'modelled' || !(header.train?.matches > 0 && header.validation?.matches > 0)) continue;
    } catch {
      continue;
    }
    // Pin exactly the bytes validated above. An importer may publish a newer
    // snapshot in the same folder while this one is training or recovering.
    const pinned = join(folder, 'replay-input-' + digest + '.jsonl');
    writeFileSync(pinned + '.partial', data);
    renameSync(pinned + '.partial', pinned);
    return { path: pinned, digest };
  }
}
