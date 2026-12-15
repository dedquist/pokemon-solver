import { Teams } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/teams.js';
import { TeamValidator } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/team-validator.js';
import { Battle } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/battle.js';
import { Dex } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/dex.js';
import pool from '../champions-coach/examples/self-play-pool.json';
import bundledCatalog from './catalogs/reg-md-doubles.json';
import { preferObserved } from '../champions-coach/src/observed-sets';
import { formatid, other, revision, start, type Model, type Set } from './coach';
import { format, readObservation, version } from './extension/protocol.mjs';

type Observation = ReturnType<typeof readObservation>;
type CatalogSet = Omit<Set, 'moves'> & { moves: string[]; weight: number; completeness?: string };
type WeightedSet = Set & { weight: number };
export class MissingOpponentHypotheses extends Error {}
const id = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');
const validator = new TeamValidator(formatid);
const dex = Dex.forFormat(formatid);
function complete(set: Omit<Set, 'moves'> & { moves: string[] }): set is Set {
  return typeof set?.species === 'string' && typeof set.item === 'string' &&
    typeof set.ability === 'string' && Boolean(set.ability) &&
    typeof set.nature === 'string' && Boolean(set.nature) &&
    Array.isArray(set.moves) && set.moves.length === 4 && set.moves.every(move => typeof move === 'string' && move) &&
    Boolean(set.evs) && typeof set.evs === 'object' && !Array.isArray(set.evs);
}

export function importTrainingTeam(text: string): Set[] {
  const own: Set[] = Teams.import(text);
  if (own?.length !== 6 || !own.every(complete)) throw new Error('Exportera ditt lag med sex kompletta set från Showdown Teambuilder.');
  if (validator.validateTeam(structuredClone(own))?.length) {
    throw new Error('Lagimporten är inte ett giltigt Reg M-D-lag. Kontrollera drag, nature och statspoäng.');
  }
  return own;
}

function previewRoster(state: Observation, side: Model['side']) {
  return state.events.flatMap(line => {
    const [, event, player, details] = line.split('|');
    return event === 'poke' && player === side && details ? [details.split(',')[0]!] : [];
  });
}

const statNames = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'] as const;
type BattleSet = Parameters<Battle['statModify']>[1];

export function teamFromRequest(state: Observation): Set[] | null {
  const request = state.request;
  const roster = previewRoster(state, state.side);
  if (request?.mode !== 'teampreview' || request.side.pokemon.length !== 6 || roster.length !== 6) return null;
  const calculator = new Battle({ formatid, seed: [1, 2, 3, 4] });
  const own: Set[] = [];
  for (const [index, mon] of request.side.pokemon.entries()) {
    const [name, ...details] = mon.details?.split(', ') ?? [];
    if (!name || id(name) !== id(roster[index]!) ||
        typeof mon.item !== 'string' || typeof mon.baseAbility !== 'string' || !mon.baseAbility ||
        !Array.isArray(mon.moves) || mon.moves.length !== 4) return null;
    const species = calculator.dex.species.get(name);
    if (!species.exists) return null;
    const hp = Number(/^(\d+)\/\1$/.exec(mon.condition)?.[1]);
    const stats = { ...mon.stats, hp };
    if (!statNames.every(stat => Number.isSafeInteger(stats[stat]) && stats[stat] > 0)) return null;
    const gender = details.find((detail): detail is 'M' | 'F' => detail === 'M' || detail === 'F');
    const set: BattleSet = {
      name: mon.ident.slice(4), species: species.name,
      item: calculator.dex.items.get(mon.item).name, ability: calculator.dex.abilities.get(mon.baseAbility).name,
      moves: mon.moves.map(move => calculator.dex.moves.get(move).name),
      level: 50, gender: gender ?? species.gender ?? '', nature: 'Hardy',
      evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      happiness: 255, pokeball: 'pokeball', teraType: species.types[0]!,
    };
    if ((mon.item && !set.item) || !set.ability || set.moves.some(move => !move)) return null;
    // Enumerate spreads with Showdown's own stat calculation. Choose a legal
    // equivalent when rounding or a different nature leaves the stats unchanged.
    let fitted: Set | undefined;
    for (const nature of calculator.dex.natures.all()) {
      set.nature = nature.name;
      const matches = statNames.every(stat => {
        for (let points = 0; points <= 32; points++) {
          set.evs[stat] = points;
          if (calculator.statModify(species.baseStats, set, stat) === stats[stat]) return true;
        }
        return false;
      });
      if (!matches || validator.validateSet(structuredClone(set), {})?.length) continue;
      const { species: name, item, ability, moves, level, nature: chosenNature, evs, ivs, gender } = set;
      fitted = { name: set.name, species: name, item, ability, moves: moves as Set['moves'], level,
        nature: chosenNature, evs: { ...evs }, ivs, ...(gender ? { gender } : {}) };
      break;
    }
    if (!fitted) return null;
    own.push(fitted);
  }
  if (validator.validateTeam(structuredClone(own))?.length) return null;
  const checked = start(own, own, state.side, [1, 2, 3, 4])[state.side].getRequestData().pokemon;
  return ownRequestMatches(request.side.pokemon, checked) ? own : null;
}

function ownRequestMatches(observed: NonNullable<Observation['request']>['side']['pokemon'],
  checked: ReturnType<Battle['p1']['getRequestData']>['pokemon']) {
  return observed.every((mon, index) => {
    const expected = checked[index]!;
    return mon.details === expected.details && mon.condition === expected.condition &&
      id(mon.item) === id(expected.item) && id(mon.baseAbility) === id(expected.baseAbility) &&
      mon.moves.map(id).join(',') === expected.moves.map(id).join(',') &&
      statNames.slice(1).every(stat => stat !== 'hp' && mon.stats[stat] === expected.stats[stat]);
  });
}

export function teamFromSite(packs: string[], state: Observation) {
  const roster = previewRoster(state, state.side).map(id);
  const observed = state.request?.side.pokemon;
  const preview = state.request?.mode === 'teampreview';
  if (roster.length !== 6 || !observed || observed.length !== (preview ? 6 : 4)) return null;
  const changed = new Set(state.events.flatMap(line => {
    const [, event, actor] = line.split('|');
    return actor?.startsWith(state.side) && ['-item', '-enditem'].includes(event!) ? [actor.slice(5)] : [];
  }));
  const matches = [];
  for (const packed of new Set(packs)) {
    let team: Set[];
    try { team = importTrainingTeam(packed); } catch { continue; }
    if (team.some((set, index) => id(set.species) !== roster[index])) continue;
    const battle = start(team, team, state.side, [1, 2, 3, 4]);
    const data = battle[state.side].getRequestData().pokemon;
    const found = new Set<number>();
    const same = observed.every(mon => {
      const species = id(mon.details.split(',')[0]!);
      const index = roster.indexOf(species);
      const before = data[index];
      if (!before || found.has(index)) return false;
      found.add(index);
      const max = /^(?:\d+)\/(\d+)/.exec(mon.condition)?.[1];
      const originalMax = /^(?:\d+)\/(\d+)/.exec(before.condition)?.[1];
      return (!max ? !preview && mon.condition === '0 fnt' : max === originalMax) &&
        typeof mon.item === 'string' && (changed.has(mon.ident.slice(4)) || id(mon.item) === id(before.item)) &&
        id(mon.baseAbility ?? '') === id(before.baseAbility) &&
        Array.isArray(mon.moves) && mon.moves.map(id).join(',') === before.moves.map(id).join(',') &&
        ['atk', 'def', 'spa', 'spd', 'spe'].every(stat => Number.isSafeInteger(mon.stats?.[stat]) &&
          mon.stats[stat] === before.stats[stat as keyof typeof before.stats]);
    });
    if (same) matches.push({ team, packed });
    if (matches.length > 1) return 'ambiguous';
  }
  return matches[0] ?? null;
}

export function readOpponentSheet(state: Observation): Set[] | null {
  if (!state.opponentSheet) return null;
  const parsed = Teams.unpack(state.opponentSheet);
  if (!parsed || parsed.length !== 6) throw new Error('Det öppna lagbladet saknar ett komplett sexmannalag.');
  return parsed;
}

function sheetVariants(sheet: Set, candidates: WeightedSet[]): WeightedSet[] {
  const moves = (set: Set) => set.moves.map(id).sort().join(',');
  const matched = candidates.filter(set => id(set.item ?? '') === id(sheet.item ?? '') &&
    id(set.ability ?? '') === id(sheet.ability ?? '') && moves(set) === moves(sheet) &&
    (!sheet.nature || id(set.nature ?? '') === id(sheet.nature)) && (!sheet.gender || !set.gender || set.gender === sheet.gender));
  if (matched.length) return matched.map(set => ({ ...set, ...sheet, evs: set.evs, ivs: set.ivs }));
  // The sheet omits stat points. Use a catalog spread for this species when
  // available and an explicit zero-point baseline otherwise.
  return [{ ...sheet, nature: sheet.nature || candidates[0]?.nature || 'Hardy',
    evs: candidates[0]?.evs ?? {}, weight: 1 }];
}

export function opponentMoveEvidence(state: Observation) {
  const foe = other(state.side);
  const roster = new Set(previewRoster(state, foe).map(id));
  type Stint = { actor: string; species: string; moves: globalThis.Set<string>; transformed?: boolean };
  // Keep the moves with this stint until an Illusion reveal can identify their user.
  const stints: Stint[] = [];
  const active = new Map<string, Stint>();
  for (const line of state.events) {
    const [, event, actor, value, ...tags] = line.split('|');
    const slot = actor?.slice(0, 3) ?? '';
    if (event === 'swap') {
      active.clear();
      continue;
    }
    if ((slot !== foe + 'a' && slot !== foe + 'b') || actor?.[3] !== ':' || !value) continue;
    if (['switch', 'drag', 'replace'].includes(event!)) {
      const form = dex.species.get(value.split(',')[0]!);
      const species = roster.has(form.id) ? form.id : form.isMega && roster.has(id(form.baseSpecies)) ? id(form.baseSpecies) : '';
      const earlier = active.get(slot);
      if (event === 'replace' && earlier) {
        earlier.species = species;
        earlier.actor = actor;
      } else {
        const stint = { actor, species, moves: new Set<string>() };
        active.set(slot, stint);
        stints.push(stint);
      }
      continue;
    }
    const stint = active.get(slot);
    if (!stint || stint.actor !== actor) continue;
    if (event === '-transform' || event === '-start' && ['mimic', 'movemimic'].includes(id(value))) stint.transformed = true;
    if (event !== 'move' || stint.transformed || tags.some(tag => tag.startsWith('[from]'))) continue;
    const move = dex.moves.get(value);
    if (move.exists && !['struggle', 'recharge'].includes(move.id)) stint.moves.add(move.id);
  }
  const moves = new Map<string, string[]>();
  for (const { species, moves: observed } of stints) {
    if (species && observed.size) moves.set(species, [...new Set([...(moves.get(species) ?? []), ...observed])].sort());
  }
  return new Map([...moves].sort(([a], [b]) => a.localeCompare(b)));
}

function moveVariants(candidates: WeightedSet[], observed: readonly string[]): WeightedSet[] {
  if (!observed.length) return candidates;
  const exact = candidates.filter(set => observed.every(move => set.moves.some(name => id(name) === move)));
  if (exact.length || observed.length > 4) return exact;
  // Keep complete legal sets. Replace an unobserved move before dropping any
  // observed evidence, and retain alternatives for the other move slots.
  const patched: WeightedSet[] = [];
  const seen = new Set<string>();
  for (const candidate of candidates) {
    const retained = candidate.moves.filter(move => !observed.includes(id(move)));
    const required = observed.map(move => dex.moves.get(move).name);
    for (let mask = (1 << retained.length) - 1; mask >= 0; mask--) {
      const unknown = retained.filter((_, index) => mask & (1 << index));
      if (unknown.length + required.length !== 4) continue;
      const moves = [...required, ...unknown] as Set['moves'];
      const set = { ...candidate, moves };
      const key = JSON.stringify(set);
      if (seen.has(key) || validator.validateSet(structuredClone(set), {})?.length) continue;
      seen.add(key);
      patched.push(set);
      if (patched.length === 12) return patched;
    }
  }
  return patched;
}

export function trainingCatalog(input?: { format: string; opponentSets: CatalogSet[] }, observed: CatalogSet[] = []) {
  if (input && (input.format !== format || !Array.isArray(input.opponentSets))) {
    throw new Error('Använd en Reg M-D-katalog från champions-coach import:sets.');
  }
  const entries: CatalogSet[] = input
    ? input.opponentSets.filter(set => set?.completeness === 'complete')
    : preferObserved([...pool.entries.map(set => ({ ...set, weight: set.setWeight })),
      ...bundledCatalog.opponentSets as CatalogSet[]], observed);
  const bySpecies = new Map<string, WeightedSet[]>();
  for (const set of entries) {
    if (!complete(set) || !Number.isFinite(set.weight) || set.weight <= 0 || set.weight > 1 ||
        validator.validateSet(structuredClone(set), {})?.length) continue;
    const key = id(set.species);
    const group = bySpecies.get(key) ?? [];
    group.push({ ...set, moves: set.moves as Set['moves'], level: set.level ?? 50 });
    bySpecies.set(key, group);
  }
  for (const group of bySpecies.values()) group.sort((a, b) => b.weight - a.weight);
  return bySpecies;
}

export function trainingModel(own: Set[], catalog: ReturnType<typeof trainingCatalog>, state: Observation,
  observed = opponentMoveEvidence(state)): Model {
  const ownPreview = previewRoster(state, state.side);
  if (ownPreview.length !== 6 || ownPreview.some((name, index) => id(name) !== id(own[index]!.species))) {
    throw new Error('Det importerade laget måste matcha dina sex Pokémon och deras ordning i lagförhandsvisningen.');
  }
  const foePreview = previewRoster(state, other(state.side));
  if (foePreview.length !== 6 || new Set(foePreview.map(id)).size !== 6) {
    throw new Error('Hela motståndarens lagförhandsvisning behöver synas i matchloggen.');
  }
  const sheet = readOpponentSheet(state);
  const bySpecies = new Map(sheet?.map(set => [id(set.species), set]));
  if (sheet && (bySpecies.size !== 6 || foePreview.some(name => !bySpecies.has(id(name))))) {
    throw new Error('Det öppna lagbladet matchar inte den offentliga lagförhandsvisningen.');
  }
  const missing = foePreview.filter(name => !sheet && !catalog.has(id(name)));
  if (missing.length) throw new MissingOpponentHypotheses('Kompletta motståndarset saknas i den lokala katalogen för ' + missing.join(', ') + '. Lägg till en katalog med --opponents.');
  let candidates: Array<{ opponent: Set[]; weight: number }> = [{ opponent: [], weight: 1 }];
  for (const name of foePreview) {
    const knownSets = catalog.get(id(name)) ?? [];
    const publicSet = bySpecies.get(id(name));
    const variants = (publicSet ? sheetVariants(publicSet, knownSets) : moveVariants(knownSets, observed.get(id(name)) ?? [])).slice(0, 12);
    if (!variants.length) throw new MissingOpponentHypotheses(
      'Inget lagligt set för ' + name + ' innehåller de verifierade dragen i matchloggen.');
    candidates = candidates.flatMap(({ opponent, weight }) => variants
      .filter(set => !set.item || !opponent.some(mon => id(mon.item ?? '') === id(set.item!)))
      .map(set => ({ opponent: [...opponent, set], weight: weight * set.weight })))
      .sort((a, b) => b.weight - a.weight).slice(0, 48);
  }
  const hypotheses = candidates.filter(candidate => !validator.validateTeam(structuredClone(candidate.opponent))?.length)
    .slice(0, 12).map((candidate, index) => ({ ...candidate, id: 'catalog-' + (index + 1) }));
  if (!hypotheses.length) throw new MissingOpponentHypotheses('Katalogen saknar en komplett laglig motståndarhypotes för den synliga laguppställningen.');
  return { version, revision, provenance: 'model-hypotheses', source: state.source, side: state.side, own, hypotheses };
}
