import { Battle, extractChannelMessages } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/battle.js';
import { PRNG } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/prng.js';
import { enumerateChoices, enumerateReplacements } from '../champions-coach/src/choices';
import { publicProtocol } from './extension/protocol.mjs';

type Side = 'p1' | 'p2';
const players = ['p1', 'p2'] as const;
const slot = (ident?: string) => /^(p[12][ab]): /.exec(ident ?? '')?.[1];
const at = (side: Side, index: number) => side + (index === 0 ? 'a' : 'b');
const visible = (battle: Battle) => publicProtocol(extractChannelMessages(battle.log.join('\n'), [0])[0]);
const matchesPrefix = (events: string[], prefix: string[]) =>
  prefix.length <= events.length && prefix.every((line, i) => line === events[i]);
const unsupported = new Set(['drag', 'replace', 'swap', '-transform', '-formechange', '-mega', 'detailschange']);

export function observedMega(change: string, confirmation?: string) {
  const [, event, actor, details] = change.split('|');
  const [, effect, sameActor, base, item] = confirmation?.split('|') ?? [];
  const key = slot(actor);
  if (event !== 'detailschange' || !key || effect !== '-mega' || actor !== sameActor ||
      !details?.split(',')[0]?.includes('-Mega') || !base || !item) return null;
  return { key, actor: actor!, details, base, item };
}

export function openingPrefix(events: string[]) {
  const end = events.indexOf('|turn|1');
  return end < 0 ? null : events.slice(0, end + 1);
}

function turnEvidence(lines: string[]) {
  const moves = new Map<string, { name: string; target?: string }>();
  const entrants = new Map<string, { species: string; name: string }>();
  const interrupted = new Set<string>();
  const megas = new Set<string>();
  const redirect = lines.some(line => {
    const [, event, , value] = line.split('|');
    return event === 'move' && ['Follow Me', 'Rage Powder', 'Spotlight'].includes(value ?? '') ||
      event === '-activate' && /(?:Lightning Rod|Storm Drain|Follow Me|Rage Powder|Spotlight)/.test(value ?? '');
  });
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index]!;
    const [, event, actor, data, target, ...tags] = line.split('|');
    const key = slot(actor);
    const mega = observedMega(line, lines[index + 1]);
    if (mega && !megas.has(mega.key)) {
      megas.add(mega.key);
      index++;
      continue;
    }
    if (unsupported.has(event ?? '')) return { unknown: event! } as const;
    if (event === 'switch' && key && actor && data && moves.size === 0 && !entrants.has(key)) {
      entrants.set(key, { species: data.split(',')[0]!, name: actor.slice(5) });
    }
    if (event === 'cant' && (!key || data !== 'flinch' || moves.has(key))) return { unknown: 'cant' } as const;
    if ((event === 'faint' || event === 'cant') && key) interrupted.add(key);
    if (event !== 'move') continue;
    if (!key || !data || moves.has(key) || interrupted.has(key) || tags.some(tag => tag.startsWith('[from]'))) return { unknown: 'move' } as const;
    moves.set(key, { name: data, target: slot(target) });
  }
  const damage = lines.filter(line => line.startsWith('|-damage|'));
  const direct = damage.filter(line => !line.includes('|[from] '));
  return { moves, entrants, interrupted, megas, redirect, samples: damage.length ? 16 : 4,
    sweepHits: direct.length <= 2 && !lines.some(line => line.startsWith('|-hitcount|'))
      ? direct.map(line => lines.indexOf(line)) : [] };
}

function targetSlot(side: Side, location: number) {
  const targetSide = location < 0 ? side : side === 'p1' ? 'p2' : 'p1';
  return at(targetSide, Math.abs(location) - 1);
}

function historicalChoices(battle: Battle, side: Side, evidence: Extract<ReturnType<typeof turnEvidence>, { moves: unknown }>) {
  const team = battle[side];
  if (!team.requestState) return [''];
  const matchesSwitch = (action: string, key: string) => {
    const match = /^switch (\d+)$/.exec(action);
    const expected = evidence.entrants.get(key);
    const mon = match && team.pokemon[Number(match[1]) - 1];
    return Boolean(expected && mon && mon.species.name === expected.species && mon.name === expected.name);
  };
  if (team.requestState === 'switch') {
    return enumerateReplacements(battle, side).map(choice => choice.protocol).filter(protocol =>
      protocol.split(', ').every((action, i) => action === 'pass' || matchesSwitch(action, at(side, i))));
  }
  if (team.requestState !== 'move') return [];
  const names = team.active.map(mon => mon?.getMoveRequestData().moves);
  return enumerateChoices(battle, side, true, evidence.entrants.size > 0).map(choice => choice.protocol)
    .filter(protocol => protocol.split(', ').every((action, i) => {
      const key = at(side, i);
      if (evidence.entrants.has(key)) return matchesSwitch(action, key);
      const mon = team.active[i];
      if (!mon || mon.fainted) return action === 'pass';
      const [, number, location, mega] = /^move (\d+)(?: (-?\d+))?( mega)?$/.exec(action) ?? [];
      if (!number || Boolean(mega) !== evidence.megas.has(key)) return false;
      const observed = evidence.moves.get(key);
      if (!observed) return evidence.interrupted.has(key);
      return names[i]?.[Number(number) - 1]?.id === battle.dex.moves.get(observed.name).id &&
        (!location || !observed.target || observed.target === targetSlot(side, Number(location)) || evidence.redirect);
    }));
}

export type ReconstructionDiagnostics = { prefix: number; unsupported: number; choices: number; outcomes: number;
  unknownEvent?: { kind: string; turn: number };
  outcomeMismatch?: { kind: string; turn: number; offset: number };
  profile?: ReconstructionProfile;
  limited?: boolean };

export type ReconstructionProfile = {
  openingMs: number; validationMs: number; reused: number; cold: number; worlds: number; trials: number; prunedTrials?: number;
  menusMs: number; restoreMs: number; simulateMs: number; protocolMs: number; stateMs: number; cacheMs: number;
};

const damageMismatch = Symbol('public damage mismatch');

function watchPublicDamage(log: string[], expected: { line: string; index: number }[], limit: number, end: number) {
  let split = 0;
  let damage = 0;
  // Showdown only rewrites its last move/animation line. A public damage line
  // is final as soon as its three-line split has been emitted.
  log.push = function (...lines) {
    for (const line of lines) {
      Array.prototype.push.call(this, line);
      if (split) {
        split--;
        if (split) continue;
      } else if (line === '|split|p1' || line === '|split|p2') {
        split = 2;
        continue;
      }
      if (!line.startsWith('|-damage|')) continue;
      const observed = expected[damage++];
      if ((observed?.index ?? end) <= limit && observed?.line !== line) throw damageMismatch;
    }
    return this.length;
  };
}

export function continueFromObservation(battle: Battle, events: string[], deadline: number, diagnostics?: ReconstructionDiagnostics,
  keepProgress = false, pruneMismatchingDamage = false) {
  const profile = diagnostics?.profile;
  const initial = visible(battle);
  if (!matchesPrefix(events, initial)) {
    if (diagnostics) diagnostics.prefix++;
    return [];
  }
  const pending = new Map([[initial.length, new Map([['initial', battle]])]]);
  const timedOut = () => {
    if (!keepProgress) return null;
    if (diagnostics) diagnostics.limited = true;
    return [...(pending.get(events.length)?.values() ?? [])];
  };
  while (pending.size) {
    const offset = Math.min(...pending.keys());
    const states = pending.get(offset)!;
    if (offset === events.length) return [...states.values()];
    pending.delete(offset);
    const nextTurn = events.findIndex((line, i) => i >= offset && line.startsWith('|turn|'));
    const evidence = turnEvidence(events.slice(offset, nextTurn < 0 ? undefined : nextTurn + 1));
    if (evidence.unknown) {
      if (diagnostics) {
        diagnostics.unsupported++;
        const turnMarker = events.slice(0, offset).findLast(line => line.startsWith('|turn|'));
        diagnostics.unknownEvent ??= { kind: evidence.unknown, turn: Number(turnMarker?.slice(6) ?? 0) };
      }
      continue;
    }
    const observedDamage = pruneMismatchingDamage ? events.slice(offset).flatMap((line, i) =>
      line.startsWith('|-damage|') ? [{ line, index: offset + i }] : []) : [];
    for (const state of states.values()) {
      let mark = profile ? performance.now() : 0;
      const p1 = historicalChoices(state, 'p1', evidence);
      const p2 = historicalChoices(state, 'p2', evidence);
      if (profile) profile.menusMs += performance.now() - mark;
      if (!p1.length || !p2.length) {
        if (diagnostics) diagnostics.choices++;
        continue;
      }
      const from = state.toJSON();
      for (const a of p1) for (const b of p2) {
        const run = (seed: number, rolls: number[] = [], stopAt = -1) => {
          mark = profile ? performance.now() : 0;
          const copy = Battle.fromJSON(structuredClone(from));
          if (profile) {
            profile.restoreMs += performance.now() - mark;
            profile.trials++;
            mark = performance.now();
          }
          // Sample outcomes locally. The match RNG seed is unavailable to the coach.
          copy.prng = new PRNG([317 + seed * 2191, 1419 + seed * 131, 97 + seed * 2731, 4051 + seed * 1013]);
          const original = copy.randomizer;
          if (rolls.length) {
            let hit = 0;
            copy.randomizer = function (base: number) {
              const roll = rolls[hit++];
              if (roll === undefined) return original.call(this, base);
              // Select a legal RNG outcome and let Showdown apply its own damage formula.
              const random = this.random;
              const descriptor = Object.getOwnPropertyDescriptor(this, 'random');
              this.random = function (min, max) {
                const drawn = random.call(this, min, max);
                return min === 16 && max === undefined ? roll : drawn;
              };
              try {
                return original.call(this, base);
              } finally {
                if (descriptor) Object.defineProperty(this, 'random', descriptor);
                else Reflect.deleteProperty(this, 'random');
              }
            };
          }
          const watch = pruneMismatchingDamage && stopAt >= (observedDamage[0]?.index ?? events.length);
          if (watch) watchPublicDamage(copy.log, observedDamage, stopAt, events.length);
          let accepted = false;
          try {
            accepted = Boolean(a || b) && (!a || copy.choose('p1', a)) && (!b || copy.choose('p2', b));
          } catch (error) {
            if (error !== damageMismatch) throw error;
            // The rejected branch may still have an unfinished move log line.
            // Keep it out of the diagnostics that locate the longest full replay.
            if (diagnostics) diagnostics.outcomes++;
            if (profile) profile.prunedTrials = (profile.prunedTrials ?? 0) + 1;
          } finally {
            if (rolls.length) delete copy.randomizer;
            if (watch) Reflect.deleteProperty(copy.log, 'push');
          }
          if (profile) {
            profile.simulateMs += performance.now() - mark;
            mark = performance.now();
          }
          if (!accepted) return null;
          const projected = visible(copy);
          if (profile) profile.protocolMs += performance.now() - mark;
          return { copy, projected };
        };
        const collect = (trial: NonNullable<ReturnType<typeof run>>) => {
          const { copy, projected } = trial;
          let matched = offset;
          while (matched < projected.length && events[matched] === projected[matched]) matched++;
          if (projected.length <= offset || matched !== projected.length) {
            if (diagnostics) {
              diagnostics.outcomes++;
              const kind = events[matched]?.split('|')[1];
              if (kind && matched >= offset && matched > (diagnostics.outcomeMismatch?.offset ?? -1)) {
                const marker = events.slice(0, matched).findLast(line => line.startsWith('|turn|'));
                diagnostics.outcomeMismatch = { kind, turn: Number(marker?.slice(6) ?? 0), offset: matched };
              }
            }
            return matched;
          }
          mark = profile ? performance.now() : 0;
          const { prng: _rng, log: _log, inputLog: _inputs, ...stateData } = copy.toJSON();
          const key = JSON.stringify(stateData);
          const branch = pending.get(projected.length) ?? new Map<string, Battle>();
          if (!branch.has(key)) {
            if (keepProgress && branch.size >= 12) {
              if (diagnostics) diagnostics.limited = true;
            } else branch.set(key, copy);
          }
          pending.set(projected.length, branch);
          if (profile) profile.stateMs += performance.now() - mark;
          return branch.size > 12 ? Infinity : matched;
        };
        const [first, second] = evidence.sweepHits.map(hit => offset + hit);
        const seeds: { seed: number; matched: number }[] = [];
        let bestMatched = -1;
        for (let sample = 0; sample < evidence.samples; sample++) {
          if (performance.now() >= deadline) return timedOut();
          // A rejected trial may still supply the seed for the legal roll sweep.
          // Stop only if it cannot beat an already observed prefix in that sweep.
          const trial = run(sample, [], first === undefined ? Infinity : bestMatched);
          if (!trial) continue;
          const matched = collect(trial);
          if (matched === Infinity) return null;
          if (first !== undefined && matched >= first) {
            seeds.push({ seed: sample, matched });
            bestMatched = Math.max(bestMatched, matched);
          }
        }
        // Keep ordinary accuracy, crits, order and effects. First find rolls
        // that reach the next observed hit before varying that hit separately.
        // The entire public prefix must still match.
        const seed = seeds.sort((a, b) => b.matched - a.matched)[0]?.seed;
        if (seed === undefined) continue;
        let secondRolls = 0;
        for (let roll = 0; roll < 16; roll++) {
          if (performance.now() >= deadline) return timedOut();
          const trial = run(seed, [roll], second === undefined ? Infinity : second - 1);
          if (!trial) continue;
          const matched = collect(trial);
          if (matched === Infinity) return null;
          if (second === undefined || matched < second) continue;
          // A weak hit or a KO can share one public HP value across many
          // first rolls. Bound second-hit retries per choice pair.
          for (let next = 0; next < 16 && secondRolls < 64; next++, secondRolls++) {
            if (performance.now() >= deadline) return timedOut();
            const two = run(seed, [roll, next], Infinity);
            if (two && collect(two) === Infinity) return null;
          }
        }
      }
    }
  }
  return [];
}
