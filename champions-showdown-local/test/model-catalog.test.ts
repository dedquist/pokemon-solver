import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { modelCatalog } from '../model-catalog';

test('new policy families and checkpoints appear without restart, one latest version per family', () => {
  const root = mkdtempSync(join(tmpdir(), 'champions-models-'));
  try {
    mkdirSync(join(root, 'tools'));
    writeFileSync(join(root, 'tools', 'train-elite.py'), '');
    expect(modelCatalog(undefined, root)).toEqual([]);
    const dir = join(root, 'runs', 'plugin-models', 'experiment');
    mkdirSync(dir, { recursive: true });
    for (const name of ['model-2.pt', 'model-10.pt', 'model-12.pt.partial']) writeFileSync(join(dir, name), 'test');
    expect(modelCatalog(undefined, root)).toMatchObject([{ id: 'local-experiment', generation: 10 }]);
    writeFileSync(join(dir, 'model-12.pt'), 'test');
    expect(modelCatalog(undefined, root)).toMatchObject([{ id: 'local-experiment', generation: 12 }]);
  } finally { rmSync(root, { force: true, recursive: true }); }
});
