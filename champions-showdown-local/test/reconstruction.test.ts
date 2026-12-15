import { expect, test } from 'bun:test';
import { Battle } from '../../champions-coach/node_modules/pokemon-showdown/dist/sim/battle.js';
import { PRNG } from '../../champions-coach/node_modules/pokemon-showdown/dist/sim/prng.js';
import catalog from '../catalogs/reg-md-doubles.json';
import { applyStep, modelBattle, publicLog, recommend, start, type Scenario, type Set } from '../coach';
import { readObservation } from '../extension/protocol.mjs';
import { continueFromObservation, type ReconstructionDiagnostics } from '../observed-turns';
import { preliminaryMoves } from '../preliminary';
import { fixturesModel, snapshot, threeFixtures } from './fixtures';

test('Rillaboom Fake Out checks both Basculegion formes by slot, and Scrappy bypasses Ghost immunity', () => {
  const rillaboom = catalog.opponentSets.find(set => set.species === 'Rillaboom') as Set;
  const own = [rillaboom, ...fixturesModel.own.slice(0, 5)];
  for (const species of ['Basculegion', 'Basculegion-F']) {
    const ghost = { ...catalog.opponentSets.find(set => set.species === species), name: 'Reserv' } as Set;
    const normal = { ...fixturesModel.hypotheses[0]!.opponent[1]!, name: 'Paus' };
    const opponent = [normal, ghost, ...fixturesModel.hypotheses[0]!.opponent.slice(2, 6)];
    const model = { ...fixturesModel, own, hypotheses: [{ id: species, opponent, weight: 1 }] };
    const battle = start(own, opponent, model.side, [1, 2, 3, 4]);
    applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
    const immune = Battle.fromJSON(structuredClone(battle.toJSON()));
    applyStep(immune, { p1: 'move 1 2, move 2', p2: 'move 4, move 1 1' });
    expect(immune.log.some(line => line.startsWith('|-immune|p2b: Reserv'))).toBe(true);
    const scrappy = [{ ...rillaboom, species: 'Kangaskhan', ability: 'Scrappy',
      moves: ['Fake Out', 'Double-Edge', 'Protect', 'Sucker Punch'] } as Set, ...own.slice(1)];
    const scrappyBattle = start(scrappy, opponent, model.side, [1, 2, 3, 4]);
    applyStep(scrappyBattle, { p1: 'team 1234', p2: 'team 1234' });
    applyStep(scrappyBattle, { p1: 'move 1 2, move 2', p2: 'move 4, move 1 1' });
    expect(scrappyBattle.log.some(line => line.startsWith('|-damage|p2b: Reserv|'))).toBe(true);

    const { observation, expected } = snapshot(battle, model, 1);
    const simulated = recommend(model, observation, expected);
    expect(simulated.status).toBe('complete');
    expect(battle.p1.choose(simulated.recommendation!.protocol!)).toBe(true);
    const preliminary = preliminaryMoves(own, readObservation(observation, expected), 'Test');
    expect(preliminary?.recommendation.protocol).not.toStartWith('move 1 ');
    expect(preliminary?.recommendation.label).toMatch(/motståndarplats [12]/);
  }
}, 30_000);

test('a possible single-hit damage roll survives a sampling gap without overlooking exact own HP or log evidence', () => {
  const model = structuredClone(fixturesModel);
  model.own[1]!.moves[3] = 'Swords Dance';
  model.hypotheses[0]!.opponent[0]!.moves[0] = 'Power Gem';
  const initial = start(model.own, model.hypotheses[0]!.opponent, model.side, [1, 2, 3, 4]);
  applyStep(initial, { p1: 'team 1234', p2: 'team 1234' });
  const step = { p1: 'move 2, move 4', p2: 'move 1 2, move 4' };
  const play = (seed: ConstructorParameters<typeof PRNG>[0]) => {
    const battle = Battle.fromJSON(structuredClone(initial.toJSON()));
    battle.prng = new PRNG(seed);
    applyStep(battle, step);
    const frame = snapshot(battle, model, 2);
    return readObservation(frame.observation, frame.expected);
  };
  const hp = (state: ReturnType<typeof readObservation>) => state.request.side.pokemon[1].condition;
  const previous = Array.from({ length: 16 }, (_, n) =>
    play([317 + n * 2191, 1419 + n * 131, 97 + n * 2731, 4051 + n * 1013]));
  const gap = Array.from({ length: 96 }, (_, n) => play([1, 42, 64, n * 4051 % 65536]))
    .find(state => !state.events.some(line => line.startsWith('|-crit|')) &&
      !previous.some(sample => hp(sample) === hp(state)));
  expect(gap).toBeDefined();
  const [remaining, maximum] = hp(gap!).split('/').map(Number);
  const percent = Math.floor(100 * remaining / maximum);
  expect(gap!.events.some(line => line.startsWith('|-damage|p1b: ') && line.includes('|' + percent + '/100'))).toBe(true);
  const resolve = (events: string[]) => continueFromObservation(initial, events, performance.now() + 5_000);
  const states = resolve(gap!.events);
  expect(states?.some(battle => battle.p1.activeRequest.side.pokemon[1].condition === hp(gap!))).toBe(true);
  const changedHealth = gap!.events.map(line => line.startsWith('|-damage|p1b: ') ? line.replace(/\|\d+\/100[^|]*$/, '|1/100') : line);
  const changedTarget = gap!.events.map(line => line.startsWith('|-damage|p1b: ') ? line.replace('|p1b:', '|p1a:') : line);
  const inventedCritical = gap!.events.flatMap(line => line.startsWith('|-damage|p1b: ')
    ? ['|-crit|' + line.split('|')[2], line] : [line]);
  expect(resolve(changedHealth)).toEqual([]);
  expect(resolve(changedTarget)).toEqual([]);
  expect(resolve(inventedCritical)).toEqual([]);
}, 30_000);

test('fallback selects a legal forced switch even without a reconstructed opponent state', () => {
  const { models, frames } = threeFixtures();
  const model = models[2]!;
  const frame = frames[2]!;
  const state = readObservation(frame.observation, frame.expected);
  const battle = modelBattle(model, model.hypotheses[0] as Scenario);
  const result = preliminaryMoves(model.own, state, 'Okänt motståndarset');
  expect(result).toMatchObject({ status: 'preliminary', phase: 'switch' });
  expect(battle.p1.choose(result!.recommendation.protocol)).toBe(true);
});

test('recovers two direct damage rolls that sixteen ordinary seeds miss', () => {
  const model = structuredClone(fixturesModel);
  model.own[0]!.moves[0] = 'Power Gem';
  model.hypotheses[0]!.opponent[0]!.moves[3] = 'Nasty Plot';
  model.hypotheses[0]!.opponent[1]!.moves[3] = 'Bulk Up';
  const initial = start(model.own, model.hypotheses[0]!.opponent, model.side, [1, 2, 3, 4]);
  applyStep(initial, { p1: 'team 1234', p2: 'team 1234' });
  const play = (seed: ConstructorParameters<typeof PRNG>[0]) => {
    const battle = Battle.fromJSON(structuredClone(initial.toJSON()));
    battle.prng = new PRNG(seed);
    applyStep(battle, { p1: 'move 1 2, move 1 1', p2: 'move 4, move 4' });
    const frame = snapshot(battle, model, 2);
    return readObservation(frame.observation, frame.expected).events;
  };
  const tried = new Set(Array.from({ length: 16 }, (_, n) =>
    play([317 + n * 2191, 1419 + n * 131, 97 + n * 2731, 4051 + n * 1013]).join('\n')));
  const gap = Array.from({ length: 64 }, (_, n) => play([31, 48, 65, n * 991 % 65536]))
    .find(events => events.filter(line => line.startsWith('|-damage|')).length === 2 &&
      !events.some(line => line.startsWith('|-crit|')) && !tried.has(events.join('\n')));
  expect(gap).toBeDefined();
  const resolve = (events: string[], prune: boolean, diagnostics?: ReconstructionDiagnostics) =>
    continueFromObservation(Battle.fromJSON(structuredClone(initial.toJSON())), events, performance.now() + 5_000,
      diagnostics, false, prune);
  const baseline = resolve(gap!, false)!;
  expect(baseline.length).toBeGreaterThan(0);
  const profile = { openingMs: 0, validationMs: 0, reused: 0, cold: 0, worlds: 0, trials: 0, prunedTrials: 0,
    menusMs: 0, restoreMs: 0, simulateMs: 0, protocolMs: 0, stateMs: 0, cacheMs: 0 };
  const summary = (states: typeof baseline) => states.map(battle => {
    const { prng: _prng, log: _log, ...state } = battle.toJSON();
    return { state, public: publicLog(battle).filter(line => !line.startsWith('|t:|')) };
  });
  const diagnostics = { prefix: 0, unsupported: 0, choices: 0, outcomes: 0, profile };
  expect(summary(resolve(gap!, true, diagnostics)!)).toEqual(summary(baseline));
  expect(profile.prunedTrials).toBeGreaterThan(0);
  const impossible = gap!.map(line => line.startsWith('|-damage|p2a: ') ? line.replace(/\|\d+\/100[^|]*$/, '|1/100') : line);
  expect(resolve(impossible, false)).toEqual([]);
  expect(resolve(impossible, true)).toEqual([]);
}, 30_000);

test('tries the other starting ability order when two leads share a Speed stat', () => {
  const own = structuredClone(fixturesModel.own);
  const opponent = structuredClone(fixturesModel.hypotheses[0]!.opponent);
  opponent[1] = structuredClone(own[1]!);
  const model = { ...fixturesModel, own, hypotheses: [{ id: 'speed-tie', opponent, weight: 1 }] };
  const opening = (seed: Scenario['seed']) => {
    const battle = start(own, opponent, 'p1', seed);
    applyStep(battle, { p1: 'team 2134', p2: 'team 2134' });
    return battle;
  };
  const baseline = opening([1, 2, 3, 4]);
  const firstAbility = publicLog(baseline).find(line => line.startsWith('|-ability|'));
  const alternative = Array.from({ length: 16 }, (_, n) => opening([317 + n * 2191, 1419 + n * 131, 97 + n * 2731, 4051 + n * 1013]))
    .find(state => publicLog(state).find(line => line.startsWith('|-ability|')) !== firstAbility);
  expect(alternative).toBeDefined();
  const frame = snapshot(alternative!, model, 2);
  expect(recommend(model, frame.observation, frame.expected)).toMatchObject({ status: 'complete', modelBasis: 'observed-opening' });
}, 30_000);
