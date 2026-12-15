import { expect, test } from 'bun:test';
import { readStandardClient } from '../extension/standard-client.mjs';
import { activeStandardClient } from '../extension/transport.mjs';
import { publicCommands, publicProtocol } from '../extension/protocol.mjs';
import { threeFixtures } from './fixtures';

const { frames } = threeFixtures();
const roomId = 'battle-invented-standard-1';
const url = 'http://127.0.0.1:48733/testclient-new.html';
function room(index: number) {
  const snapshot = frames[index]!.observation;
  const queue = structuredClone(snapshot.lines);
  return { id: roomId, connected: true, side: { id: snapshot.side }, choices: { choices: [] as string[] },
    request: { ...structuredClone(snapshot.own.request), rqid: index + 1 },
    battle: { stepQueue: queue, currentStep: queue.length, ended: false } };
}

test('standard client reads preview, move and forced switch from just the selected room', () => {
  const get = Function('location', 'globalThis', 'return (' + readStandardClient.toString() + ')') as any;
  const read = get(new URL(url), { PS: {
    get rooms() { throw new Error('Must never read any other room'); },
    get room() { return this.selected; }, selected: room(0), connection: { connected: true },
  } });
  expect(read(publicCommands).request.teamPreview).toBe(true);
  for (const index of [0, 1, 2]) {
    const selected = room(index);
    const current = get(new URL(url), { PS: { room: selected, connection: { connected: true } } })(publicCommands);
    expect(current.lines).toEqual(publicProtocol(frames[index]!.observation.lines));
    expect(current.request.side.id).toBe('p1');
    expect(current.request.rqid).toBe(index + 1);
    expect(Boolean(current.request.forceSwitch)).toBe(index === 2);
  }

  const selected = room(1);
  selected.battle.stepQueue.push('|split|p2', '|-damage|p2a: Invented Creature|123/247',
    '|-damage|p2a: Invented Creature|49/100', '|-damage|p1a: Invented Creature|26/129');
  selected.battle.currentStep = selected.battle.stepQueue.length;
  const inspect = get(new URL(url), { PS: { room: selected, connection: { connected: true } } });
  const observed = inspect(publicCommands);
  expect(observed.lines.at(-1)).toBe('|-damage|p1a: Invented Creature|20/100y');
  expect(JSON.stringify(observed)).not.toContain('123/247');
  expect(inspect(publicCommands)?.room).toBe(roomId);
  expect(get(new URL(url), { PS: { room: selected, connection: { connected: false } } })(publicCommands)).toBeNull();
  selected.choices.choices.push('move 1');
  expect(inspect(publicCommands)).toBeNull();

  const old = room(0);
  expect(get(new URL(url), { app: { curRoom: { ...old, side: 'p1' }, socket: { readyState: 1 } } })(publicCommands).room).toBe(roomId);
});

test('same-page room changes, new requests, navigation and disconnect invalidate late standard results', async () => {
  const snapshot = frames[1]!.observation;
  const tab = { id: 6, url };
  const view = { room: roomId, side: 'p1', turn: snapshot.cutoff.turn,
    lines: publicProtocol(snapshot.lines), request: { ...snapshot.own.request, rqid: 4 } };
  let frame = { documentId: 'invented-document', result: view as typeof view | null };
  const tabs = { query: async () => [tab] };
  const scripting = { executeScript: async () => [frame] };
  const active = await activeStandardClient(tabs, scripting);
  await active.verify();
  frame = { ...frame, result: { ...view, room: 'battle-invented-standard-2' } };
  await expect(active.verify()).rejects.toThrow('Showdown-beslutet ändrades');
  frame = { ...frame, result: { ...view, request: { ...view.request, rqid: 5 } } };
  await expect(active.verify()).rejects.toThrow('Showdown-beslutet ändrades');
  frame = { documentId: 'new-document', result: view };
  await expect(active.verify()).rejects.toThrow('Showdown-beslutet ändrades');
  frame = { documentId: 'invented-document', result: null };
  await expect(active.verify()).rejects.toThrow('Inget öppet eget');
  tab.url = 'https://play.pokemonshowdown.com/';
  await expect(activeStandardClient(tabs, scripting)).rejects.toThrow('lokalt');
});

test('official submission checks the same snapshot at the point of sending', () => {
  const get = Function('location', 'globalThis', 'return (' + readStandardClient.toString() + ')') as any;
  const formatId = 'gen9championsvgc2026regmd';
  const official = { origin: 'https://play.pokemonshowdown.com', formatId, tiers: [] };
  const id = 'battle-' + formatId + '-123';
  const commands: unknown[] = [];
  const selected = { ...room(0), id, side: 'p1', choice: { teamPreview: [] as number[] },
    sendDecision: (command: unknown) => commands.push(command),
    endTurn() { this.sendDecision('team ' + this.choice.teamPreview.join('')); } };
  const battle = Object.assign(selected.battle, { rated: false });
  const read = get(new URL(official.origin + '/' + id), { app: { curRoom: selected, socket: { readyState: 1 } } });
  const open = () => read(publicCommands, official).snapshot;
  const submit = (snapshot: string, protocol: string) => read(publicCommands, official, false, { snapshot, protocol });
  const snapshot = open();
  expect(submit(snapshot, 'team 1134')).toBeNull();
  expect(submit(snapshot, 'team 1234\n/forfeit')).toBeNull();
  selected.request.rqid++;
  expect(submit(snapshot, 'team 1234')).toBeNull();
  battle.stepQueue.unshift('|rated|Tournament battle');
  battle.currentStep++;
  expect(submit(open(), 'team 1234')).toBeNull();
  battle.stepQueue.shift();
  battle.currentStep--;
  expect(commands).toEqual([]);
  expect(submit(open(), 'team 1234')).toMatchObject({ submitted: true });
  expect(commands).toEqual(['team 1234']);

  const forced = room(2);
  const forcedRoom = { ...forced, id, battle: { ...forced.battle, rated: false },
    sendDirect: (command: string) => commands.push(command) };
  const readSwitch = get(new URL(official.origin + '/' + id), {
    PS: { room: forcedRoom, connection: { connected: true } },
  });
  forcedRoom.battle.currentStep--;
  const playback = { room: id, side: 'p1', skip: false };
  expect(readSwitch(publicCommands, official).unavailable).toBe('catchup');
  const switchSnapshot = readSwitch(publicCommands, official, false, null, playback).snapshot;
  const bench = forced.request.side.pokemon.findIndex(mon => !mon.active && !mon.condition.endsWith(' fnt')) + 1;
  expect(bench).toBeGreaterThan(0);
  const replace = forced.request.forceSwitch.map(flag => flag ? 'switch ' + bench : 'pass').join(', ');
  expect(readSwitch(publicCommands, official, false, { snapshot: switchSnapshot, protocol: replace }, playback))
    .toMatchObject({ submitted: true });
  expect(commands.at(-1)).toBe('/choose ' + replace + '|' + forced.request.rqid);
});

test('ladder autoplay requires the configured bot account on the actual playing side', () => {
  const get = Function('location', 'globalThis', 'return (' + readStandardClient.toString() + ')') as any;
  const origin = 'https://play.pokemonshowdown.com';
  const formatId = 'gen9championsvgc2026regmd';
  const official = { origin, formatId, tiers: [], botAccount: 'inventedbot' };
  const id = 'battle-' + formatId + '-124';
  const commands: string[] = [];
  const selected = { ...room(0), id, sendDirect: (command: string) => commands.push(command) };
  const queue = selected.battle.stepQueue;
  const ownPlayer = queue.findIndex(line => line.startsWith('|player|p1|'));
  queue[ownPlayer] = '|player|p1|Invented Bot|1';
  queue.push('|rated|Rated battle');
  selected.battle.currentStep = queue.length;
  const user = { userid: 'inventedbot' };
  const read = get(new URL(origin + '/' + id), { PS: { room: selected, user, connection: { connected: true } } });
  const status = (configuration = official) => read(publicCommands, configuration, true);
  expect(status({ ...official, botAccount: '' }).autoplayEligible).toBe(false);
  expect(status().autoplayEligible).toBe(true);
  const snapshot = read(publicCommands, official).snapshot;
  const submit = () => read(publicCommands, official, false, { snapshot, protocol: 'team 1234' });
  user.userid = 'anotheraccount';
  expect(status().autoplayEligible).toBe(false);
  expect(submit()).toBeNull();
  user.userid = 'inventedbot';
  queue[ownPlayer] = '|player|p1|Someone Else|1';
  expect(status().autoplayEligible).toBe(false);
  queue[ownPlayer] = '|player|p1|Invented Bot|1';
  queue.push('|rated|Tournament battle');
  selected.battle.currentStep++;
  expect(status().autoplayEligible).toBe(false);
  expect(submit()).toBeNull();
  queue.pop();
  selected.battle.currentStep--;
  expect(submit()).toMatchObject({ submitted: true });
  expect(commands).toEqual(['/choose team 1234|1']);
});
