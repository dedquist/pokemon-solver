import { Battle, extractChannelMessages } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/battle.js';
import { evaluatePosition } from '../champions-coach/src/evaluation';
import { rankCandidates } from '../champions-coach/src/matrix';
import { rankPreview, type PreviewInput } from '../champions-coach/src/preview';
import { searchOneTurn } from '../champions-coach/src/simulator';
import { enumerateChoices, enumerateReplacements } from '../champions-coach/src/choices';
import { TeamValidator } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/team-validator.js';
import { format, officialCapture, ownRequest, publicProtocol, readObservation, version } from './extension/protocol.mjs';
import { continueFromObservation, observedMega, openingPrefix, type ReconstructionDiagnostics, type ReconstructionProfile } from './observed-turns';
import { chooseExpectedMove, moveCoverage, moveDecisionSeed, probeMoveAlternatives } from './move-ranking';
import { damageShortlist } from './damage-shortlist';
import { neuralDecision, type NeuralAdvice } from './neural-advice';
import { probabilityDecision, type ProbabilityReport } from './probability-search';

export const formatid = 'gen9championsvgc2026regmd';
export const revision = '7aa073fb2e466ad984fa24619312f87e42543a46';
export type Side = 'p1' | 'p2';
export type Set = PreviewInput['own'][number] & { gender?: 'M' | 'F' | 'N'; name?: string; ivs?: PreviewInput['own'][number]['evs'] };
export type Source = { room: string; tab: string; capture: string };
type Step = Partial<Record<Side, string>>;
type Hypothesis = { id: string; weight: number; opponent: Set[] } & Partial<{
  seed: [number, number, number, number];
  history: Step[];
}>;
export type Scenario = Required<Hypothesis>;
export type Model = {
  version: typeof version; revision: string; provenance: 'model-hypotheses'; source: Source;
  side: Side; own: Set[]; hypotheses: Hypothesis[];
};
export const sides = ['p1', 'p2'] as const;
export const other = (side: Side): Side => side === 'p1' ? 'p2' : 'p1';

export function start(own: Set[], opponent: Set[], side: Side, seed: Scenario['seed']) {
  const options = { formatid, seed: [...seed] as Scenario['seed'],
    p1: { name: 'p1', team: structuredClone(side === 'p1' ? own : opponent) },
    p2: { name: 'p2', team: structuredClone(side === 'p2' ? own : opponent) } };
  // Teams are complete user-provided model hypotheses, never taken from an oracle battle.
  return new Battle(options as ConstructorParameters<typeof Battle>[0]);
}

export function publicLog(battle: Battle) {
  return extractChannelMessages(battle.log.join('\n'), [0])[0];
}

export function applyStep(battle: Battle, step: Step) {
  const actionSides = sides.filter(side => battle[side].requestState);
  if (!actionSides.length || Object.keys(step).length !== actionSides.length ||
      actionSides.some(side => typeof step[side] !== 'string')) throw new Error('Val saknas för en lokal request');
  for (const side of actionSides) {
    if (!battle.choose(side, step[side]!)) throw new Error('Showdown avvisade ett modellerat val för ' + side);
  }
}

export function modelBattle(model: Model, hypothesis: Scenario) {
  if (!Array.isArray(hypothesis.history) || hypothesis.history.length > 500 ||
      !Array.isArray(hypothesis.seed) || hypothesis.seed.length !== 4 ||
      !hypothesis.seed.every(value => Number.isInteger(value) && value >= 0 && value <= 65535)) {
    throw new Error('Ogiltig historik eller simuleringsseed');
  }
  const battle = start(model.own, hypothesis.opponent, model.side, hypothesis.seed);
  for (const step of hypothesis.history) applyStep(battle, step);
  return battle;
}

function observedGenders(team: Set[], side: Side, log: string[]) {
  const preview = log.flatMap(line => {
    const [, event, player, details] = line.split('|');
    return event === 'poke' && player === side && details ? [details.split(', ')] : [];
  });
  if (preview.length !== team.length) return team;
  const normalized = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');
  return team.map((set, index) => {
    const [species, ...details] = preview[index]!;
    const gender = details.find((value): value is 'M' | 'F' => value === 'M' || value === 'F');
    return !set.gender && gender && species && normalized(set.species) === normalized(species)
      ? { ...set, gender } : set;
  });
}

function equal(left: unknown, right: unknown) {
  return JSON.stringify(left) === JSON.stringify(right);
}

type Observation = ReturnType<typeof readObservation>;
export type Candidate = { hypothesis: Hypothesis; battle: Battle };
export type ObservationCheckpoint = { latest?: {
  model: Model; events: string[]; requestId: number; candidates: Candidate[];
} };

export type PortableCheckpoint = Omit<NonNullable<ObservationCheckpoint['latest']>, 'model' | 'candidates'> & {
  candidates: { hypothesis: Hypothesis; snapshot: unknown }[];
};

export function restoreCheckpoint(model: Model, saved?: PortableCheckpoint): ObservationCheckpoint {
  return saved ? { latest: { model, events: saved.events, requestId: saved.requestId,
    candidates: saved.candidates.map(({ hypothesis, snapshot }) => ({ hypothesis, battle: Battle.fromJSON(snapshot) })) } } : {};
}

export function saveCheckpoint(checkpoint: ObservationCheckpoint): PortableCheckpoint | undefined {
  const saved = checkpoint.latest;
  if (!saved) return undefined;
  return { events: saved.events, requestId: saved.requestId,
    candidates: saved.candidates.map(({ hypothesis, battle }) => ({ hypothesis, snapshot: battle.toJSON() })) };
}

function openingBattles(side: Side, own: Set[], opponent: Set[], observation: Observation, events: string[]) {
  const pokemon = observation.request?.side.pokemon;
  const foe = other(side);
  const startIndex = events.indexOf('|start');
  const switches = events.slice(startIndex + 1).filter(line => line.startsWith('|switch|'));
  if (startIndex < 0 || switches.length !== 4 || pokemon?.length !== 4 ||
      new Set(switches.map(line => line.split('|')[2]?.slice(0, 3))).size !== 4) return [];

  function locate(team: Set[], details: unknown) {
    if (typeof details !== 'string') return -1;
    const normalize = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');
    const species = normalize(details.split(',')[0]!);
    const matches = team.flatMap((set, index) => normalize(set.species) === species ? [index] : []);
    return matches.length === 1 ? matches[0]! : -1;
  }

  const megas = observation.events.flatMap((line, index) => {
    const mega = observedMega(line, observation.events[index + 1]);
    return mega?.key.startsWith(side) ? [mega] : [];
  });
  const locateOwn = (details: string, name: string) => {
    const ordinary = locate(own, details);
    if (ordinary >= 0) return ordinary;
    const form = details.split(',')[0];
    const mega = megas.find(mega => mega.details.split(',')[0] === form && mega.actor.slice(5) === name);
    if (!mega) return -1;
    const base = locate(own, mega.base);
    return base >= 0 && normalizedItem(own[base]!.item ?? '') === normalizedItem(mega.item) ? base : -1;
  };
  const normalizedItem = (item: string) => item.toLowerCase().replace(/[^a-z0-9]/g, '');
  const currentOrder = pokemon.map(mon => locateOwn(mon.details, mon.ident.slice(4)));
  if (currentOrder.includes(-1) || new Set(currentOrder).size !== 4 ||
      pokemon.some((mon, slot) => mon.active !== (slot < 2))) return [];
  const visibleSwitches = (player: Side, log: string[]) => log.flatMap(line => {
    const [, event, actor, details] = line.split('|');
    if (event !== 'switch' || !actor?.startsWith(player)) return [];
    return [{ slot: actor[2] === 'a' ? 0 : 1, details, name: actor.slice(5) }];
  });
  const ownLeads = visibleSwitches(side, switches).sort((a, b) => a.slot - b.slot);
  const active = ownLeads.map(lead => locate(own, lead.details));
  if (active.length !== 2 || active.some(index => !currentOrder.includes(index))) return [];
  const replacements = [];
  for (const entrance of visibleSwitches(side, observation.events.slice(events.length))) {
    const incoming = locateOwn(entrance.details, entrance.name);
    if (!currentOrder.includes(incoming) || active.includes(incoming)) return [];
    replacements.push({ ...entrance, outgoing: active[entrance.slot]!, incoming });
    active[entrance.slot] = incoming;
  }
  // Showdown swaps the reserve with the outgoing entry in the selected roster.
  const ownOrder = [...currentOrder];
  for (const { slot, outgoing, incoming } of replacements.reverse()) {
    const reserve = ownOrder.indexOf(outgoing);
    if (reserve < 2 || ownOrder[slot] !== incoming) return [];
    [ownOrder[slot], ownOrder[reserve]] = [ownOrder[reserve]!, ownOrder[slot]!];
  }
  if (ownLeads.some(lead => ownOrder[lead.slot] !== locate(own, lead.details))) return [];
  const foeLeads = ['a', 'b'].map(slot => switches.find(line => line.startsWith('|switch|' + foe + slot + ': '))?.split('|'));
  const foeOrder = foeLeads.map(line => locate(opponent, line?.[3]));
  if (foeOrder.includes(-1) || new Set(foeOrder).size !== 2) return [];

  const withOwnNames = own.map((set, index) => {
    const mon = pokemon[currentOrder.indexOf(index)];
    return mon ? { ...set, name: String(mon.ident).slice(4) } : set;
  });
  const withFoeNames = opponent.map((set, index) => {
    const entrance = visibleSwitches(foe, observation.events).find(entrance => locate(opponent, entrance.details) === index);
    return entrance ? { ...set, name: entrance.name } : set;
  });
  const reserves = opponent.flatMap((_, index) => foeOrder.includes(index) ? [] : [index]);
  // All possible reserve pairs start with equal weight within this hypothesis.
  return reserves.flatMap((a, index) => reserves.slice(index + 1).map(b => {
    const yours = 'team ' + ownOrder.map(slot => slot + 1).join('');
    const theirs = 'team ' + [...foeOrder, a, b].map(slot => slot + 1).join('');
    // Sample alternative opening orders for Speed ties. Keep one snapshot per
    // reserve pair and require its whole public opening to match exactly.
    const seeds: Scenario['seed'][] = [[1, 2, 3, 4], [317, 1419, 97, 4051], [2508, 1550, 2828, 5064], [4699, 1681, 5559, 6077]];
    for (const seed of seeds) {
      const battle = start(withOwnNames, withFoeNames, side, seed);
      applyStep(battle, { [side]: yours, [foe]: theirs });
      if (equal(publicProtocol(publicLog(battle)), events)) return { battle, reserves: [a, b] };
    }
    return null;
  }).filter(opening => opening !== null));
}

export function recommend(model: Model, raw: unknown, context: Parameters<typeof readObservation>[1], checkpoint?: ObservationCheckpoint,
  options?: { reconstructionMs: number; allowPartialReconstruction: boolean; damageShortlist?: boolean; searchMs?: number;
    reconstructionProfile?: ReconstructionProfile; pruneMismatchingDamage?: boolean;
    keepProgress?: boolean; prepare?: (candidates: Candidate[]) => void; neural?: NeuralAdvice; onSearch?: Parameters<typeof searchOneTurn>[0]['onProgress'];
    probability?: { budgetMs: number; onReady?: () => void; onProgress?: (progress: ProbabilityReport, cutoff: ReturnType<typeof readObservation>['cutoff']) => void } }) {
  const started = performance.now();
  if (model.version !== version || model.revision !== revision || model.provenance !== 'model-hypotheses' ||
      sides.every(side => model.side !== side) || !Array.isArray(model.own) || model.own.length !== 6 ||
      !Array.isArray(model.hypotheses) || !model.hypotheses.length || model.hypotheses.length > 12 ||
      new Set(model.hypotheses.map(hypothesis => hypothesis.id)).size !== model.hypotheses.length ||
      model.hypotheses.some(hypothesis => !hypothesis.id || !Number.isFinite(hypothesis.weight) || hypothesis.weight <= 0 ||
        !Array.isArray(hypothesis.opponent) || hypothesis.opponent.length !== 6)) throw new Error('Ogiltig lokal hypotesmodell');
  if (!context || context.room !== model.source.room || context.capture !== model.source.capture ||
      context.tab !== model.source.tab || context.side !== model.side) throw new Error('Fel modellkälla eller spelarsida');
  const observation = readObservation(raw, context);
  const { request, cutoff } = observation;
  const publicPreview = cutoff.turn === 0 && !observation.events.includes('|start') &&
    observation.events.some(line => /^\|teampreview(?:\||$)/.test(line));
  const phase = request?.mode ?? (publicPreview ? 'teampreview' : null);
  const expectedMoves = phase === 'move' && observation.source.capture === officialCapture;
  if (!phase) return { status: 'observation-only', reason: 'En egen request behövs för att verifiera drag och byten', cutoff };
  if (phase === 'teampreview' && request && request.maxTeamSize !== 4) {
    return { status: 'unmatched', reason: 'Coachen behöver ett verifierat val av fyra Pokémon', cutoff };
  }
  const validator = new TeamValidator(formatid);
  const profile = options?.reconstructionProfile;
  for (const team of [model.own, ...model.hypotheses.map(row => row.opponent)]) {
    if (team.some(set => !set.evs || !set.ability || !set.nature || typeof set.item !== 'string' || set.moves.length !== 4)) {
      throw new Error('Lokala hypoteser behöver kompletta set');
    }
    const errors = validator.validateTeam(structuredClone(team) as Parameters<typeof validator.validateTeam>[0]);
    if (errors?.length) throw new Error('Ogiltigt hypoteslag: ' + errors.join('; '));
  }
  const visible = observation.events.flatMap(line => {
    const [, event, side, details] = line.split('|');
    return event === 'poke' && side === other(model.side) ? [details.split(',')[0]] : [];
  });
  if (profile) profile.validationMs += performance.now() - started;
  const hasReplay = (hypothesis: Hypothesis): hypothesis is Scenario =>
    Array.isArray(hypothesis.seed) && Array.isArray(hypothesis.history);
  const observedModel = phase !== 'teampreview' && !model.hypotheses.some(hasReplay);
  const opening = observedModel ? openingPrefix(observation.events) : null;
  if (observedModel && !opening) {
    return { status: 'unmatched', reason: 'Den offentliga loggen saknar ett verifierbart dragförlopp fram till beslutet', cutoff };
  }
  const observedOpening = opening?.length === observation.events.length;
  let reconstructionIncomplete = false;
  const deadline = started + Math.min(options?.reconstructionMs ?? 5_000, options?.probability?.budgetMs ?? Infinity);
  const diagnostics: ReconstructionDiagnostics = { prefix: 0, unsupported: 0, choices: 0, outcomes: 0, profile };
  let ownRequestMismatches = 0;
  let openingCandidates = 0;
  const observedOwn = observedGenders(model.own, model.side, observation.events);
  const matches = (battle: Battle) => !battle.ended && battle.turn === cutoff.turn && battle[model.side].requestState === phase &&
    equal(publicProtocol(publicLog(battle)), observation.events) &&
    (!request || equal(ownRequest(battle[model.side].activeRequest, model.side), request));
  const extend = (battle: Battle, hypothesis: Hypothesis, key: string): Candidate[] => {
    if (reconstructionIncomplete) return [];
    if (performance.now() >= deadline) {
      reconstructionIncomplete = true;
      return [];
    }
    if (profile) profile.worlds++;
    const states = continueFromObservation(battle, observation.events, deadline, diagnostics, options?.keepProgress,
      options?.pruneMismatchingDamage);
    if (!states) {
      reconstructionIncomplete = true;
      return [];
    }
    const matching = states.filter(matches);
    ownRequestMismatches += states.filter(state => state.turn === cutoff.turn && state[model.side].requestState === phase &&
      request && !equal(ownRequest(state[model.side].activeRequest, model.side), request)).length;
    return matching.map((state, index) => ({ battle: state, hypothesis: { ...hypothesis,
      id: key + '/' + index, weight: hypothesis.weight / matching.length } }));
  };
  const cached = checkpoint?.latest;
  const useCheckpoint = observedModel && cached?.model === model && cutoff.requestId !== null &&
    cached.requestId < cutoff.requestId && cached.events.length < observation.events.length &&
    cached.events.every((line, index) => observation.events[index] === line);
  const cold = () => model.hypotheses.flatMap(hypothesis => {
    const observedHypothesis = { ...hypothesis, opponent: observedGenders(hypothesis.opponent, other(model.side), observation.events) };
    if (opening) {
      const before = profile ? performance.now() : 0;
      const openings = openingBattles(model.side, observedOwn, observedHypothesis.opponent, observation, opening);
      if (profile) profile.openingMs += performance.now() - before;
      openingCandidates += openings.length;
      return openings.flatMap(({ battle, reserves }) => extend(battle,
        { ...observedHypothesis, weight: hypothesis.weight / openings.length }, JSON.stringify([hypothesis.id, ...reserves])));
    }
    if (phase === 'teampreview') {
      const battle = start(observedOwn, observedHypothesis.opponent, model.side, [1, 2, 3, 4]);
      return matches(battle) ? [{ hypothesis: observedHypothesis, battle }] : [];
    }
    if (!hasReplay(hypothesis)) return [];
    const original = modelBattle(model, hypothesis);
    if (matches(original)) return [{ hypothesis: observedHypothesis, battle: original }];
    const battle = modelBattle({ ...model, own: observedOwn }, { ...hypothesis, opponent: observedHypothesis.opponent });
    return matches(battle) ? [{ hypothesis: observedHypothesis, battle }] : [];
  });
  if (profile && useCheckpoint) profile.reused++;
  const reused = useCheckpoint ? cached.candidates.flatMap(({ battle, hypothesis }) =>
    extend(Battle.fromJSON(structuredClone(battle.toJSON())), hypothesis, hypothesis.id)) : [];
  const needsCold = !reused.length && !reconstructionIncomplete;
  if (profile && needsCold) profile.cold++;
  let compatible = needsCold ? cold() : reused;
  reconstructionIncomplete ||= performance.now() >= deadline;
  if (options?.keepProgress && !options.probability && compatible.length > 96) {
    compatible = compatible.sort((a, b) => b.hypothesis.weight - a.hypothesis.weight).slice(0, 96);
    diagnostics.limited = true;
  }
  if ((options?.probability && diagnostics.limited) ||
      (reconstructionIncomplete && !(options?.allowPartialReconstruction && compatible.length)) ||
      (observedModel && compatible.length > 96)) {
    return { status: 'incomplete', reason: 'Matchförloppet överskred budgeten för att verifiera alla scenarier', cutoff };
  }
  if (!compatible.length) {
    const mismatch = diagnostics.outcomeMismatch;
    const outcomeReason = 'Inget provat simuleringsutfall matchade det offentliga matchförloppet' +
      (mismatch ? '. Den längsta matchningen stannade på tur ' + mismatch.turn + ' (' + mismatch.kind + ')' : '');
    const reason = !observedModel ? 'Ingen lokal hypotes matchar den offentliga loggen och din request' :
      ownRequestMismatches ? 'Simuleringen matchade den offentliga loggen men inte din exakta begäran' :
      !openingCandidates && !useCheckpoint ? 'Inget startläge stämde med laguppställningen och den synliga öppningen' :
      diagnostics.outcomes ? outcomeReason :
      diagnostics.choices ? 'De observerade dragen kunde inte återskapas med hypotesernas drag och mål' :
      diagnostics.unsupported ? 'Den offentliga loggen innehåller ett förlopp som rekonstruktionen ännu inte stöder' :
      'Den offentliga loggen stämde inte med något av de simulerade startlägena';
    return { status: 'unmatched', reason, cutoff, unknownEvent: diagnostics.unknownEvent };
  }
  if (observedModel && checkpoint && !reconstructionIncomplete && !diagnostics.limited &&
      cutoff.requestId !== null && (!cached || cached.requestId < cutoff.requestId)) {
    const before = profile ? performance.now() : 0;
    checkpoint.latest = { model, events: observation.events, requestId: cutoff.requestId, candidates: compatible.map(({ battle, hypothesis }) =>
      ({ hypothesis, battle: Battle.fromJSON(structuredClone(battle.toJSON())) })) };
    if (profile) profile.cacheMs += performance.now() - before;
  }
  if (options?.prepare) {
    options.prepare(compatible);
    return { status: 'incomplete' as const, reason: 'Prepared for policy inference', cutoff };
  }
  if (options?.neural) {
    const { neural } = options;
    if (options.probability) {
      const experiment = options.probability;
      experiment.onReady?.();
      const search = probabilityDecision(compatible, model.side, neural, started + experiment.budgetMs,
        progress => experiment.onProgress?.(progress, cutoff));
      const metadata = { format, phase, cutoff, compatible: compatible.length, neuralGeneration: neural.generation,
        analysisOnly: true as const, probability: search?.probability,
        elapsedMs: Math.round(performance.now() - started) };
      if (!search?.recommendation) return { ...metadata, status: 'incomplete',
        reason: search ? 'Sannolikhetsanalysen kunde inte styrka ett val inom budgeten.' : 'Inget gemensamt lagligt val att värdera.' };
      return { ...metadata, status: 'complete', recommendation: search.recommendation };
    }
    const search = neuralDecision(compatible, model.side, neural,
      moveDecisionSeed(observation.source.room, model.side, cutoff.turn, cutoff.requestId), options.searchMs ?? 8_000, options.onSearch);
    if (!search || search.incomplete) return { status: 'incomplete', reason: search ?
      'Nätet har ännu inte värderat alla dragpar i sökningen' : 'Inget gemensamt lagligt val att värdera', cutoff };
    return { status: 'complete', format, phase, cutoff, compatible: compatible.length,
      recommendation: search.recommendation, neuralGeneration: neural.generation, coverage: search.coverage,
      ...(observedModel ? { modelBasis: observedOpening ? 'observed-opening' : 'observed-continuation',
        reusedObservation: reused.length > 0, reconstructionPartial: reconstructionIncomplete || Boolean(diagnostics.limited),
        elapsedMs: Math.round(performance.now() - started) } : {}) };
  }
  if (phase === 'teampreview') {
    const ranking = rankPreview({ schemaVersion: 1, own: model.own, visible,
      hypotheses: compatible.map(({ hypothesis }) => ({ id: hypothesis.id, weight: hypothesis.weight, team: hypothesis.opponent })) });
    return { status: 'complete', format, phase, cutoff, compatible: compatible.length, recommendation: ranking.best };
  }
  // Preserve samples in every compatible scenario as the number of possible benches grows.
  const maxPairs = observedModel ? Math.max(2, Math.min(6, Math.floor(Math.sqrt(200 / compatible.length)))) : 12;
  const searchStarted = performance.now();
  const ownLegal = observedModel && phase === 'move' ? compatible.map(({ battle }) =>
    new Set(enumerateChoices(battle, model.side, true).map(choice => choice.protocol))) : [];
  const legalPairs = (battle: Battle, side: Side) => enumerateChoices(battle, side, true, !observedModel || side !== model.side)
    .filter(choice => side !== model.side || !observedModel ||
      (choice.protocol.split(', ').every(action => action.startsWith('move ') || action === 'pass') &&
        ownLegal.every(legal => legal.has(choice.protocol))))
    .sort((a, b) => (a.policyPenalty ?? 0) - (b.policyPenalty ?? 0) || b.weight - a.weight || a.protocol.localeCompare(b.protocol));
  const shortlist = (battle: Battle, side: Side, legal = legalPairs(battle, side)) => {
    const withMegaCoverage = (choices: typeof legal) => {
      const slots = [0, 1].map(slot => choices.find(choice => choice.protocol.split(', ')[slot]?.endsWith(' mega')))
        .filter(choice => choice !== undefined);
      if (!slots.length) return choices.slice(0, maxPairs);
      const ordinary = choices.find(choice => !choice.protocol.includes(' mega'));
      return [...new Set([ordinary, ...slots, ...choices].filter(choice => choice !== undefined))].slice(0, Math.max(maxPairs, 1 + slots.length));
    };
    if (expectedMoves) return moveCoverage(battle, side, legal, maxPairs);
    if (side !== model.side || !options?.damageShortlist) return withMegaCoverage(legal);
    const ranked = damageShortlist(legal, maxPairs, side, compatible.map(({ battle, hypothesis }) =>
      ({ battle, weight: hypothesis.weight })), performance.now() + 120);
    return withMegaCoverage([...new Set([...ranked, ...legal])]);
  };
  const scenarios = compatible.map(({ hypothesis, battle }) => ({ setId: hypothesis.id, battle: battle.toJSON(),
    opponentChoices: phase === 'move' ? shortlist(battle, other(model.side)) : undefined }));
  const ownBattle = compatible[0]!.battle;
  const allOwn = phase === 'move' ? legalPairs(ownBattle, model.side) : [];
  let ownChoices = phase === 'move' ? shortlist(ownBattle, model.side, allOwn) : undefined;
  if (observedModel && phase === 'move' && (!ownChoices?.length || scenarios.some(scenario => !scenario.opponentChoices?.length))) {
    return { status: 'unmatched', reason: 'Lagliga dragpar kunde inte verifieras i alla kompatibla lägen', cutoff };
  }
  if (expectedMoves && ownChoices?.length) {
    const bestScenario = compatible.reduce((best, candidate, index) =>
      candidate.hypothesis.weight > compatible[best]!.hypothesis.weight ? index : best, 0);
    try {
      ownChoices = probeMoveAlternatives(model.side, scenarios[bestScenario]!, allOwn, ownChoices,
        Math.min(4, maxPairs), 350);
    } catch {
      // The short probe can hit an unsupported combination. The full search
      // still has its ordinary shortlist and verifies every reported choice.
    }
  }
  const total = compatible.reduce((sum, { hypothesis }) => sum + hypothesis.weight, 0);
  const weights = new Map(compatible.map(({ hypothesis }) => [hypothesis.id, hypothesis.weight / total]));
  const branchCount = ownChoices ? ownChoices.length * scenarios.reduce((sum, scenario) =>
    sum + (scenario.opponentChoices?.length ?? 0), 0) : compatible.reduce((sum, { battle }) => {
    const foe = other(model.side);
    const replies = battle[foe].requestState ? enumerateReplacements(battle, foe).length : 1;
    return sum + enumerateReplacements(battle, model.side).length * replies;
  }, 0);
  const nodeBudget = Math.max(24, branchCount * 5);
  const searchBudget = options?.searchMs ?? 8_000;
  const search = searchOneTurn({ player: model.side, scenarios, ownChoices, expectedFormat: formatid, allowReserves: true,
    maxDepth: 1, minSamples: 2, nodeBudget,
    timeMs: options?.damageShortlist || expectedMoves ? Math.max(1, searchBudget - (performance.now() - searchStarted)) : searchBudget, seed: 116 },
    weights, evaluatePosition);
  if (!search.minimumSamplesComplete) return { status: 'incomplete', reason: 'Sökbudgeten räckte inte till motdragen i kortlistan', cutoff };
  const robust = expectedMoves ? undefined : rankCandidates(search.rows).robust[0];
  const recommendation = expectedMoves
    ? chooseExpectedMove(search.rows, moveDecisionSeed(observation.source.room, model.side, cutoff.turn, cutoff.requestId))
    : robust?.protocol ? { protocol: robust.protocol, label: robust.ownPair, heuristic: robust.value } : null;
  if (!recommendation) return { status: 'incomplete', reason: 'Sökningen gav inget rangordnat dragpar', cutoff };
  if (observedModel && phase === 'switch' && compatible.some(({ battle }) =>
    !enumerateReplacements(battle, model.side).some(choice => choice.protocol === recommendation.protocol))) {
    return { status: 'unmatched', reason: 'Inget byte kunde verifieras i alla kompatibla scenarier', cutoff };
  }
  return { status: 'complete', format, phase, cutoff, compatible: compatible.length,
    recommendation,
    ...(options?.keepProgress ? { searchPartial: search.attempted < nodeBudget } : {}),
    coverage: { scope: ownChoices ? 'shortlisted-move-pairs' : 'enumerated-forced-replacements',
      maxPairsPerSide: ownChoices ? Math.max(ownChoices.length, ...scenarios.map(scenario => scenario.opponentChoices?.length ?? 0)) : null,
      ...(expectedMoves ? { ownPairs: ownChoices!.length, replyPairsPerScenario: [
        Math.min(...scenarios.map(scenario => scenario.opponentChoices!.length)),
        Math.max(...scenarios.map(scenario => scenario.opponentChoices!.length)),
      ] } : {}),
      samplesPerBranch: search.samplesPerBranch, totalBranches: search.totalBranches },
    ...(observedModel ? { modelBasis: observedOpening ? 'observed-opening' : 'observed-continuation',
      reusedObservation: reused.length > 0, reconstructionPartial: reconstructionIncomplete || Boolean(diagnostics.limited),
      elapsedMs: Math.round(performance.now() - started) } : {}) };
}
