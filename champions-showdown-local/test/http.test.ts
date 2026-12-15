import { expect, test } from 'bun:test';
import { requestAdvice, requestInspection, requestTrainingAdvice } from '../extension/transport.mjs';
import { officialCapture, officialFormatId, origin as defaultOrigin } from '../extension/protocol.mjs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Teams } from '../../champions-coach/node_modules/pokemon-showdown/dist/sim/teams.js';
import catalog from '../catalogs/reg-md-doubles.json';
import { applyStep, start, type Set } from '../coach';
import { fixturesModel, snapshot } from './fixtures';
import { trainingCatalog } from '../training-profile';
import { wireObservation } from '../extension/protocol.mjs';
import { resolveServerArgs } from '../server-settings';

function spawnCoach(args: string[], config = join(tmpdir(), 'champions-test-no-config-' + process.pid + '.json'),
  diagnosticLog = join(tmpdir(), 'champions-test-decisions-' + process.pid + '.jsonl')) {
  return Bun.spawn([Bun.argv[0]!, 'run', 'server.ts', ...args, '--port', '0'], {
    stdout: 'pipe', env: { ...process.env, CHAMPIONS_COACH_CONFIG: config, CHAMPIONS_DECISION_LOG: diagnosticLog },
  });
}

async function boundCoach(process: ReturnType<typeof spawnCoach>) {
  const reader = process.stdout.getReader();
  try {
    const ready = await Promise.race([reader.read(), Bun.sleep(5000).then(() => null)]);
    const origin = new TextDecoder().decode(ready?.value).match(/Local coach listening at (http:\/\/127\.0\.0\.1:\d+)/)?.[1];
    if (!origin) throw new Error('Testservern startade inte');
    // These fixtures also lock the behavior of the historical analysis API.
    const transport = (address: string, init?: RequestInit) => {
      if (address.endsWith('/training') && typeof init?.body === 'string') {
        const input = JSON.parse(init.body);
        init = { ...init, body: JSON.stringify({ evaluation: 'legacy', ...input }) };
      }
      return fetch(address.replace(defaultOrigin, origin), init);
    };
    return { origin, transport };
  } finally {
    reader.releaseLock();
  }
}

test('loopback serves a sanitized capture and accepts a deliberate local recommendation request', async () => {
  const process = spawnCoach(['--model', 'fixtures/preview-model.json', '--capture', 'fixtures/preview-capture.json', '--local-room']);
  try {
    const { origin, transport } = await boundCoach(process);
    const address = origin + '/capture?tab=capture-a';
    const response = await fetch(address);
    expect(response.ok).toBe(true);
    const body = await response.text();
    const match = /<script id="showdown-observation" type="application\/json">([^<]+)<\/script>/.exec(body);
    expect(match).toBeTruthy();
    const capture = JSON.parse(match![1]!);
    expect((await requestAdvice(capture, transport)).recommendation.protocol).toStartWith('team ');
    expect((await fetch(origin + '/capture?tab=wrong-tab')).status).toBe(404);
    const room = origin + '/battle-coach?tab=capture-a&room=battle-local-regmd-1';
    expect((await fetch(room)).status).toBe(200);
    const state = room.replace('/battle-coach?', '/battle-coach/state?');
    const observation = await (await fetch(state)).json();
    expect(observation.own.side).toBe('p1');
    expect(observation.own.request.side.id).toBe('p1');
    expect(observation.lines).not.toContain('|split|p2');
    expect((await requestAdvice(observation, transport)).phase).toBe('teampreview');
    expect((await fetch(state.replace('capture-a', 'other-tab'))).status).toBe(404);
    expect((await fetch(state, { method: 'POST', body: '{}' })).status).toBe(404);
    expect((await fetch(origin + '/recommend', {
      method: 'POST', headers: { 'Content-Type': 'application/json', Origin: 'https://play.pokemonshowdown.com' }, body: '{}',
    })).status).toBe(403);
    const source = { room: 'battle-' + officialFormatId + '-123', tab: officialCapture, capture: officialCapture };
    const hosted = { ...observation, source, own: { ...observation.own, source } };
    const inspection = await requestInspection(hosted, transport);
    expect(inspection).toMatchObject({ status: 'inspected', phase: 'teampreview' });
    expect(inspection.recommendation).toBeUndefined();
    expect((await fetch(origin + '/recommend', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ observation: hosted, expected: { ...source, ...hosted.cutoff, side: hosted.side }, consent: true }),
    })).status).toBe(403);
  } finally {
    process.kill();
    await process.exited;
  }
}, 15_000);

test('the default server starts without a team and uses its own Showdown preview', async () => {
  const server = spawnCoach([]);
  try {
    const { transport } = await boundCoach(server);
    const input = await Bun.file('fixtures/preview-capture.json').json();
    const source = { room: 'battle-' + officialFormatId + '-123', tab: officialCapture, capture: officialCapture };
    const hosted = { ...input, source, own: { ...input.own, source } };
    expect(await requestInspection(hosted, transport)).toMatchObject({ status: 'inspected', phase: 'teampreview' });
    const advice = await requestTrainingAdvice(hosted, true, transport);
    expect(advice).toMatchObject({ phase: 'teampreview', ownTeamSource: 'showdown-request' });
    expect(advice.recommendation.protocol).toMatch(/^team [1-6]{4}$/);
  } finally {
    server.kill();
    await server.exited;
  }
}, 15_000);

test('the Reg M-D catalog yields legal preview and turn-one advice from the own request for both Basculegion forms', async () => {
  const server = spawnCoach(['--official-training', '--opponents', 'catalogs/reg-md-doubles.json']);
  try {
    const { transport } = await boundCoach(server);
    const bundled = trainingCatalog();
    for (const set of catalog.opponentSets) {
      const key = set.species.toLowerCase().replace(/[^a-z0-9]/g, '');
      expect(bundled.get(key)?.some(entry => entry.species === set.species && entry.gender === set.gender)).toBe(true);
    }
    for (const [index, gender] of ['M', 'F'].entries()) {
      const opponent = catalog.opponentSets.filter(set => !set.species.startsWith('Basculegion') || set.gender === gender);
      const model = { ...fixturesModel, source: {
        room: 'battle-' + officialFormatId + '-' + (900 + index), tab: officialCapture, capture: officialCapture,
      } };
      const battle = start(model.own, opponent as Set[], model.side, [12, 23, 34, 45]);
      const { observation } = snapshot(battle, model, 1);
      const form = gender === 'M' ? 'Basculegion' : 'Basculegion-F';
      expect(observation.lines).toContain('|poke|p2|' + form + ', L50, ' + gender + '|');
      const advice = await requestTrainingAdvice(observation, true, transport);
      expect(advice).toMatchObject({ status: 'complete', phase: 'teampreview', compatible: 1,
        ownTeamSource: 'showdown-request', hypothesisSource: 'local-set-catalog' });
      const choice = advice.recommendation.protocol;
      expect(choice).toMatch(/^team [1-6]{4}$/);
      expect(new Set(choice.slice(5)).size).toBe(4);
      expect(battle.choose(model.side, choice)).toBe(true);
      expect(battle.choose('p2', 'team 1425')).toBe(true);
      const firstTurn = await requestTrainingAdvice(snapshot(battle, model, 2).observation, true, transport);
      expect(firstTurn).toMatchObject({ status: 'complete', phase: 'move', modelBasis: 'observed-opening', ownTeamSource: 'showdown-request' });
      if (index === 0) {
        const otherRoom = { ...model, source: { ...model.source, room: 'battle-' + officialFormatId + '-902' } };
        await expect(requestTrainingAdvice(snapshot(battle, otherRoom, 2).observation, true, transport))
          .rejects.toThrow('bara de fyra valda');
      }
      expect(battle.choose(model.side, firstTurn.recommendation.protocol)).toBe(true);
    }
  } finally {
    server.kill();
    await server.exited;
  }
}, 15_000);

test('a later turn repairs a missing opponent move without accepting a mismatched own request', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-missing-hypothesis-'));
  const catalogPath = join(folder, 'opponents.json');
  await Bun.write(catalogPath, JSON.stringify({
    format: catalog.format,
    opponentSets: fixturesModel.hypotheses[0]!.opponent.map(set => ({ ...set, completeness: 'complete', weight: 1 })),
  }));
  const server = spawnCoach(['--official-training', '--opponents', catalogPath]);
  try {
    const { transport } = await boundCoach(server);
    const model = { ...fixturesModel, source: {
      room: 'battle-' + officialFormatId + '-992', tab: officialCapture, capture: officialCapture,
    } };
    const opponent = structuredClone(model.hypotheses[0]!.opponent);
    opponent[0]!.moves[0] = 'Dazzling Gleam';
    const battle = start(model.own, opponent, model.side, [12, 23, 34, 45]);
    applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
    applyStep(battle, { p1: 'move 2, move 4', p2: 'move 1, move 4' });
    const { observation } = snapshot(battle, model, 2);
    expect(observation.cutoff.turn).toBe(2);
    expect(observation.lines.some(line => line.includes('|Dazzling Gleam|'))).toBe(true);
    const packed = Teams.pack(battle.p1.team);
    const advice = await requestTrainingAdvice(observation, true, transport, packed);
    expect(advice).toMatchObject({ status: 'complete', phase: 'move', hypothesisSource: 'observed-moves' });
    expect(battle.p1.choose(advice.recommendation.protocol)).toBe(true);
    battle.p1.clearChoice();
    const badOwn = structuredClone(observation);
    badOwn.own.request.side.pokemon[0].stats.spe++;
    expect((await requestTrainingAdvice(badOwn, true, transport, packed)).recommendation).toBeUndefined();
    const missingSpecies = { ...observation, lines: observation.lines.map(line =>
      line.replace(/^\|poke\|p2\|Tyranitar,/, '|poke|p2|Vaporeon,')) };
    const missing = await requestTrainingAdvice(missingSpecies, true, transport, packed);
    expect(missing).toMatchObject({ status: 'preliminary', fallbackReason: expect.stringContaining('Vaporeon') });
    expect(battle.p1.choose(missing.recommendation.protocol)).toBe(true);
  } finally {
    server.kill();
    await server.exited;
    await rm(folder, { recursive: true, force: true });
  }
}, 15_000);

test('unsupported historical transformations still allow a legal preliminary move pair', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-unknown-event-'));
  const log = join(folder, 'decisions.jsonl');
  const server = spawnCoach(['--official-training'], undefined, log);
  try {
    const { transport } = await boundCoach(server);
    const model = { ...fixturesModel, source: {
      room: 'battle-' + officialFormatId + '-993', tab: officialCapture, capture: officialCapture,
    } };
    const battle = start(model.own, model.hypotheses[0]!.opponent, model.side, [12, 23, 34, 45]);
    applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
    applyStep(battle, { p1: 'move 2, move 4', p2: 'move 2, move 4' });
    for (const turn of [2, 3]) {
      const { observation } = snapshot(battle, model, turn);
      const turnTwo = observation.lines.indexOf('|turn|2');
      observation.lines.splice(turnTwo, 0, '|-transform|p2a: Gholdengo|p1a: Gholdengo');
      observation.cutoff.through++;
      observation.own.through++;
      const advice = await requestTrainingAdvice(observation, true, transport, Teams.pack(battle.p1.team));
      expect(advice).toMatchObject({ status: 'preliminary', phase: 'move', cutoff: { turn } });
      expect(advice.fallbackReason).toContain('ännu inte stöder');
      expect(battle.p1.choose(advice.recommendation.protocol)).toBe(true);
      battle.p1.clearChoice();
      expect(await requestInspection(observation, transport)).toMatchObject({ status: 'inspected' });
      if (turn === 2) applyStep(battle, { p1: 'move 2, move 4', p2: 'move 2, move 4' });
    }
    for (let attempt = 0; attempt < 20 && !await Bun.file(log).exists(); attempt++) await Bun.sleep(20);
    const entries = (await Bun.file(log).text()).trim().split('\n').map(line => JSON.parse(line));
    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({ event: '-transform', turn: 1, phase: 'move', reason: 'unsupported-event' });
    expect(JSON.stringify(entries)).not.toContain('Gholdengo');

    // A directory cannot be appended to as a file.
    const blocked = spawnCoach(['--official-training'], undefined, folder);
    try {
      const bound = await boundCoach(blocked);
      const { observation } = snapshot(battle, model, 3);
      observation.lines.splice(-1, 0, '|-transform|p2a: Gholdengo|p1a: Gholdengo');
      observation.cutoff.through++;
      observation.own.through++;
      expect(await requestTrainingAdvice(observation, true, bound.transport, Teams.pack(battle.p1.team)))
        .toMatchObject({ status: 'preliminary' });
    } finally {
      blocked.kill();
      await blocked.exited;
    }
  } finally {
    server.kill();
    await server.exited;
    await rm(folder, { recursive: true, force: true });
  }
}, 15_000);

test('the coach retunes an underestimated attack and keeps serving after an unexplained hit', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-damage-test-'));
  const path = join(folder, 'opponents.json');
  const baseline = structuredClone(fixturesModel.hypotheses[0]!.opponent);
  await Bun.write(path, JSON.stringify({ format: '[Gen 9 Champions] VGC 2026 Reg M-D',
    opponentSets: baseline.map(set => ({ ...set, weight: 1, completeness: 'complete' })) }));
  const server = spawnCoach(['--official-training', '--opponents', path]);
  try {
    const { transport } = await boundCoach(server);
    for (const [index, item] of ['Choice Band', 'Life Orb'].entries()) {
      const actual = structuredClone(baseline);
      actual[1] = { ...actual[1]!, item, nature: 'Adamant', evs: { atk: 32, spd: 32, hp: 2 } };
      const own = structuredClone(fixturesModel.own);
      own[1]!.moves[3] = 'Swords Dance';
      const model = { ...fixturesModel, own, source: {
        room: 'battle-' + officialFormatId + '-' + (950 + index), tab: officialCapture, capture: officialCapture,
      } };
      const battle = start(model.own, actual, model.side, [1, 2, 3, 4]);
      applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
      applyStep(battle, { p1: 'move 2, move 4', p2: 'move 2, move 1 2' });
      const { observation } = snapshot(battle, model, 2);
      const packed = Teams.pack(battle.p1.team);
      const advice = await requestTrainingAdvice(observation, true, transport, packed);
      expect(advice).toMatchObject({ status: 'complete', phase: 'move', hypothesisSource: 'damage-adjusted' });
      expect(battle.p1.choose(advice.recommendation.protocol)).toBe(true);
      battle.p1.clearChoice();
      const inconsistent = { ...observation, lines: observation.lines.map(line =>
        line.startsWith('|-damage|p1b: ') ? line.replace(/\|\d+\/100[^|]*$/, '|1/100') : line) };
      const fallback = await requestTrainingAdvice(inconsistent, true, transport, packed);
      expect(fallback).toMatchObject({ status: 'preliminary', phase: 'move' });
      expect(battle.p1.choose(fallback.recommendation.protocol)).toBe(true);
      expect(await requestInspection(observation, transport)).toMatchObject({ status: 'inspected' });
    }
  } finally {
    server.kill();
    await server.exited;
    await rm(folder, { recursive: true, force: true });
  }
}, 30_000);

test('a forced switch retries with damage-compatible sets in JSON and streaming training', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-damage-switch-test-'));
  const path = join(folder, 'opponents.json');
  const baseline = structuredClone(fixturesModel.hypotheses[0]!.opponent);
  baseline[1]!.moves[0] = 'Close Combat';
  await Bun.write(path, JSON.stringify({ format: '[Gen 9 Champions] VGC 2026 Reg M-D',
    opponentSets: baseline.map(set => ({ ...set, weight: 1, completeness: 'complete' })) }));
  const server = spawnCoach(['--official-training', '--opponents', path]);
  try {
    const { transport } = await boundCoach(server);
    const actual = structuredClone(baseline);
    actual[1] = { ...actual[1]!, item: 'Choice Band', nature: 'Adamant', evs: { atk: 32, spd: 32, hp: 2 } };
    const own = structuredClone(fixturesModel.own);
    own[1]!.moves[3] = 'Swords Dance';
    const model = { ...fixturesModel, own, source: {
      room: 'battle-' + officialFormatId + '-953', tab: officialCapture, capture: officialCapture,
    } };
    const battle = start(own, actual, model.side, [1, 2, 3, 4]);
    applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
    for (let turn = 0; turn < 2; turn++) {
      applyStep(battle, { p1: 'move 2, move 4', p2: 'move 2, move 1 2' });
    }
    expect(battle.p1.requestState).toBe('switch');
    const { observation } = snapshot(battle, model, 3);
    const packed = Teams.pack(battle.p1.team);
    const interim: unknown[] = [];
    const streamed = await requestTrainingAdvice(observation, true, transport, packed, undefined,
      { progress: report => { interim.push(report); } });
    expect(interim[0]).toMatchObject({ status: 'preliminary', phase: 'switch' });
    expect(streamed).toMatchObject({ status: 'complete', phase: 'switch', cutoff: { requestId: 3 },
      hypothesisSource: 'damage-adjusted' });
    expect(battle.p1.choose(streamed.recommendation.protocol)).toBe(true);
    expect(battle.p1.isChoiceDone()).toBe(true);
    battle.p1.clearChoice();
    const direct = await requestTrainingAdvice(observation, true, transport, packed);
    expect(direct).toMatchObject({ status: 'complete', phase: 'switch', hypothesisSource: 'damage-adjusted' });
    expect(battle.p1.choose(direct.recommendation.protocol)).toBe(true);
  } finally {
    server.kill();
    await server.exited;
    await rm(folder, { recursive: true, force: true });
  }
}, 40_000);

test('imports a saved public replay and an optional own Showdown sideupdate packet', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-replay-test-'));
  try {
    const fixture = await Bun.file('fixtures/move-capture.json').json();
    const publicFile = join(folder, 'replay.json');
    const requestFile = join(folder, 'request.txt');
    const output = join(folder, 'imported.json');
    await Bun.write(publicFile, JSON.stringify({ log: fixture.lines.join('\n') + '\n|turn|99' }));
    await Bun.write(requestFile, 'sideupdate\np1\n|request|' + JSON.stringify(fixture.own.request));
    const process = Bun.spawn([Bun.argv[0]!, 'run', 'import-replay.ts', '--public', publicFile, '--own-request', requestFile,
      '--room', fixture.source.room, '--tab', fixture.source.tab, '--capture', fixture.source.capture,
      '--side', fixture.side, '--turn', String(fixture.cutoff.turn), '--through', String(fixture.cutoff.through),
      '--request-id', String(fixture.cutoff.requestId), '--output', output], { stderr: 'pipe' });
    expect(await process.exited).toBe(0);
    const imported = await Bun.file(output).json();
    expect(imported.own.request.side.id).toBe('p1');
    expect(imported.lines).not.toContain('|turn|99');
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test('a saved training setup survives restart and the inspection override leaves it intact', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'champions-config-test-'));
  const config = join(folder, 'server.json');
  const team = join(folder, 'team.txt');
  try {
    await Bun.write(team, Teams.export(fixturesModel.own));
    const setup = Bun.spawn([Bun.argv[0]!, 'run', 'server.ts', '--save-config', '--official-training', '--team', team,
      '--opponents', 'catalogs/reg-md-doubles.json'], { env: { ...process.env, CHAMPIONS_COACH_CONFIG: config } });
    expect(await setup.exited).toBe(0);
    const before = await Bun.file(config).text();
    const override = await resolveServerArgs(['--opponents', 'other.json'], config);
    expect(override?.slice(-2)).toEqual(['--opponents', 'other.json']);
    expect(override?.filter(flag => flag === '--opponents')).toHaveLength(1);
    const input = await Bun.file('fixtures/preview-capture.json').json();
    const source = { room: 'battle-' + officialFormatId + '-123', tab: officialCapture, capture: officialCapture };
    const hosted = { ...input, source, own: { ...input.own, source } };
    for (const args of [[], ['--inspect-only'], []]) {
      const server = spawnCoach(args, config);
      try {
        const { transport } = await boundCoach(server);
        expect(await requestInspection(hosted, transport)).toMatchObject({ status: 'inspected' });
        if (args.length) await expect(requestTrainingAdvice(hosted, true, transport)).rejects.toThrow('--official-training');
        else expect(await requestTrainingAdvice(hosted, true, transport)).toMatchObject({
          status: 'preliminary', phase: 'teampreview', fallbackReason: expect.stringContaining('Kompletta motståndarset saknas'),
        });
      } finally {
        server.kill();
        await server.exited;
      }
    }
    expect(await Bun.file(config).text()).toBe(before);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
}, 15_000);

test('a saved Teambuilder team and public sheet can supply preview advice without a team file or matching catalog', async () => {
  const server = spawnCoach(['--official-training']);
  try {
    const { transport } = await boundCoach(server);
    const model = { ...fixturesModel, source: {
      room: 'battle-' + officialFormatId + '-991', tab: officialCapture, capture: officialCapture,
    } };
    const opponent = structuredClone(model.hypotheses[0]!.opponent);
    // Reveal a held item absent from this species' bundled set.
    opponent[0]!.item = 'Life Orb';
    const battle = start(model.own, opponent, model.side, [12, 23, 34, 45]);
    battle.showOpenTeamSheets();
    const { observation, expected } = snapshot(battle, model, 1);
    const inspection = await requestInspection(observation, transport);
    expect(inspection.opponentSheet).toHaveLength(6);
    expect(inspection.opponentSheet[0]).toMatchObject({ species: opponent[0]!.species, item: 'Life Orb' });
    expect(inspection.opponentSheet[0].evs).toBeUndefined();
    const payload = wireObservation(observation, expected);
    expect(payload.lines.filter(line => line.startsWith('|showteam|'))).toHaveLength(1);
    const own = Teams.pack(battle.p1.team);
    const advice = await requestTrainingAdvice(observation, true, transport, own);
    expect(advice).toMatchObject({ status: 'complete', phase: 'teampreview', hypothesisSource: 'open-team-sheet' });
    expect(battle.choose('p1', advice.recommendation.protocol)).toBe(true);

    const corrupted = { ...observation, lines: observation.lines.map(line =>
      line.startsWith('|showteam|p2|') ? '|showteam|p2|' + Teams.pack(battle.p2.team) : line) };
    expect((await requestInspection(corrupted, transport)).opponentSheet).toBeNull();
  } finally {
    server.kill();
    await server.exited;
  }
}, 15_000);
