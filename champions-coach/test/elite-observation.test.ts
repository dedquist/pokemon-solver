import { expect, test } from 'bun:test';
import { Battle } from 'pokemon-showdown';
import { eliteEncoder } from '../src/elite-observation';
import fixture from '../examples/self-play-pool.json';
import { battleSeed, playPair } from '../tools/paired-match';
import { formatid, type Entry } from '../tools/training-pool';

const own = fixture.entries.slice(0, 6) as Entry[];
const foes = fixture.entries.slice(6, 12) as Entry[];
const encode = eliteEncoder([]);

function preview() {
  return new Battle({ formatid, seed: battleSeed(110), p1: { name: 'p1', team: structuredClone(own) },
    p2: { name: 'p2', team: structuredClone(foes) } });
}

test('encoder ignores hidden enemy stats, sets, exact HP, private log and simulator RNG', () => {
  const battle = preview();
  const species = foes[0]!.species;
  battle.log.push('|switch|p2a: Rival|' + species + ', L50|100/100');
  const before = encode(battle, 'p1', ['team 1234']);
  const mon = battle.p2.pokemon[0];
  mon.item = 'choicescarf';
  mon.ability = 'flashfire';
  mon.hp = 5;
  mon.storedStats.spe = 999;
  mon.moveSlots[0].id = 'ember';
  battle.prng.random();
  battle.log.push('|split|p2', '|-damage|p2a: Rival|5/200', '');
  expect(encode(battle, 'p1', ['team 1234'])).toEqual(before);
  battle.log.push('|-item|p2a: Rival|Choice Scarf');
  expect(encode(battle, 'p1', ['team 1234'])).not.toEqual(before);
});

test('public Flash Fire activation, own Guts status and available reserve facts alter model inputs', () => {
  const battle = preview();
  battle.log.push('|switch|p2a: Rival|' + foes[0]!.species + ', L50|100/100',
    '|-ability|p2a: Rival|Flash Fire');
  const known = encode(battle, 'p1', ['team 1234']);
  battle.log.push('|-activate|p2a: Rival|ability: Flash Fire');
  const activated = encode(battle, 'p1', ['team 1234']);
  expect(activated).not.toEqual(known);
  const ownReserve = battle.p1.pokemon[5];
  ownReserve.ability = 'guts';
  const guts = encode(battle, 'p1', ['team 1234']);
  ownReserve.status = 'brn';
  expect(encode(battle, 'p1', ['team 1234'])).not.toEqual(guts);
  expect(encode(battle, 'p1', ['team 1234']).actions)
    .not.toEqual(encode(battle, 'p1', ['team 1236']).actions);
});

test('modelled replay observations ignore exact stats and spreads in both own perspectives', () => {
  const battle = preview();
  const replayEncoder = eliteEncoder([], { modelOwnStats: true });
  for (const side of ['p1', 'p2'] as const) {
    const before = replayEncoder(battle, side, ['team 1234']);
    const mon = battle[side].pokemon[0];
    mon.storedStats.spe += 37;
    mon.set.evs.atk += 15;
    mon.set.nature = 'Jolly';
    const hp = mon.maxhp;
    mon.hp = hp * 2;
    mon.maxhp = hp * 2;
    expect(replayEncoder(battle, side, ['team 1234'])).toEqual(before);
  }
});

test('real mirrored battles export legal policy labels from preview and turns', () => {
  const pair = playPair({
    id: 33, stage: 'development', teams: [own, foes], seed: 2590, maxTurns: 120, elite: true,
    candidate: { name: 'seed-policy', exponent: 1 }, opponent: { name: 'seed-policy', exponent: 1 },
  });
  for (const game of pair.games) {
    expect(game.score).not.toBeNull();
    expect(game.elite!.length).toBeGreaterThan(2);
    expect(game.elite![0]!.actions).toHaveLength(360);
    expect(game.elite!.every(row => row.selected >= 0 && row.selected < row.actions.length)).toBe(true);
  }
});
