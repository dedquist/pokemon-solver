import { Dex } from '../champions-coach/node_modules/pokemon-showdown/dist/sim/dex.js';
import { formatid, other, start, type Set } from './coach';
import { ownRequest, readObservation } from './extension/protocol.mjs';
import { previewOrders, previewProtocol } from '../champions-coach/src/preview';
import { observedMega } from './observed-turns';

type Observation = ReturnType<typeof readObservation>;
const dex = Dex.forFormat(formatid);
const id = (value: string) => dex.toID(value);
const speciesOf = (details: string) => dex.species.get(details.split(',')[0]!);
function health(condition: string) {
  if (condition === '0 fnt') return 0;
  const [, hp, max] = /^(\d+)\/(\d+)(?: [a-z]+)?$/.exec(condition ?? '') ?? [];
  return hp && max && Number(max) >= Number(hp) && Number(max) > 0 ? Number(hp) / Number(max) : null;
}

export function visibleField(state: Observation) {
  const field = new Map<string, { details: string; ident: string; changedForm?: boolean; uncertainType?: boolean }>();
  for (const row of state.events) {
    const [, event, ident, details] = row.split('|');
    const slot = /^(p[12][ab]): /.exec(ident ?? '')?.[1];
    if (!slot) continue;
    const current = field.get(slot);
    if (event === 'faint') field.delete(slot);
    if (['switch', 'drag', 'replace'].includes(event!) && details) {
      field.set(slot, { details, ident: ident!.slice(5) });
    } else if (current && (event === 'detailschange' || event === '-formechange') && details) {
      field.set(slot, { ...current, details, changedForm: true });
    } else if (current && (event === '-transform' || (event === '-start' && /typechange|typeadd/i.test(details ?? '')))) {
      current.uncertainType = true;
    } else if (event === 'swap' && /^[01]$/.test(details ?? '')) {
      const destination = slot.slice(0, 2) + (details === '0' ? 'a' : 'b');
      const partner = field.get(destination);
      if (current) field.set(destination, current);
      else field.delete(destination);
      if (partner) field.set(slot, partner);
      else field.delete(slot);
    }
  }
  return field;
}

export function preliminaryMoves(own: Set[], state: Observation, reason: string) {
  const { request } = state;
  if (!request || request.side.pokemon.length !== (request.mode === 'teampreview' ? 6 : 4) ||
      request.side.pokemon.some(mon => mon.commanding || mon.reviving)) return null;

  // Verify the exact own set independently from the opponent hypotheses.
  const ownPreview = start(own, own, state.side, [1, 2, 3, 4]);
  const expected = ownRequest(ownPreview[state.side].activeRequest, state.side);
  const known = new Map(expected.side.pokemon.map(mon => [speciesOf(mon.details).id, mon]));
  const field = visibleField(state);
  // Verify a previously observed Mega even when it has fainted or switched out.
  for (const [index, event] of state.events.entries()) {
    const mega = observedMega(event, state.events[index + 1]);
    if (!mega?.key.startsWith(state.side)) continue;
    const slot = own.findIndex(set => id(set.species) === id(mega.base) && id(set.item ?? '') === id(mega.item));
    const pokemon = ownPreview[state.side].pokemon[slot];
    const form = speciesOf(mega.details);
    if (!pokemon || !form.isMega || id(pokemon.canMegaEvo ?? '') !== form.id) continue;
    const seen = state.events.slice(0, index).some(line => {
      const [, command, actor, details] = line.split('|');
      return command === 'switch' && actor === mega.actor && details && speciesOf(details).id === id(mega.base);
    });
    if (!seen || !pokemon.formeChange(form, pokemon.getItem(), true)) continue;
    const entry = pokemon.getSwitchRequestData();
    known.set(form.id, { ...entry, ident: state.side + ': ' + mega.actor.slice(5) });
  }
  for (const mon of request.side.pokemon) {
    const set = known.get(speciesOf(mon.details).id);
    if (health(mon.condition) === null) return null;
    const species = speciesOf(mon.details);
    const observedForm = [...field].some(([slot, entry]) => slot.startsWith(state.side) &&
      entry.changedForm && entry.ident === mon.ident.slice(4) && speciesOf(entry.details).id === species.id);
    if (!species.isMega && observedForm && expected.side.pokemon.some(candidate => candidate.ident === mon.ident &&
        speciesOf(candidate.details).baseSpecies === species.baseSpecies &&
        JSON.stringify(candidate.moves) === JSON.stringify(mon.moves))) continue;
    if (!set || (species.isMega && mon.ident !== set.ident) ||
        mon.baseAbility !== set.baseAbility || (mon.item && mon.item !== set.item) ||
        JSON.stringify(mon.stats) !== JSON.stringify(set.stats) || JSON.stringify(mon.moves) !== JSON.stringify(set.moves)) return null;
  }
  if (request.mode === 'teampreview') {
    if (request.maxTeamSize !== 4 || request.side.pokemon.some((mon, index) =>
      speciesOf(mon.details).id !== id(own[index]!.species))) return null;
    const foes = state.events.flatMap(line => {
      const [, command, side, details] = line.split('|');
      return command === 'poke' && side === other(state.side) && details ? [speciesOf(details)] : [];
    });
    if (!foes.length || foes.some(species => !species.exists)) return null;
    const coverage = own.map(set => foes.map(foe => Math.max(0, ...set.moves.map(name => {
      const move = dex.moves.get(name);
      if (move.category === 'Status' || !move.basePower || !dex.getImmunity(move.type, foe)) return 0;
      return 2 ** dex.getEffectiveness(move.type, foe) * Math.min(move.basePower, 100);
    }))));
    const value = (order: number[]) => foes.reduce((sum, _, foe) => sum +
      Math.max(...order.map(index => coverage[index]![foe]!)) +
      0.3 * Math.max(...order.slice(0, 2).map(index => coverage[index]![foe]!)), 0);
    const [order] = previewOrders(own.length).sort((a, b) => value(b) - value(a));
    if (!order) return null;
    const labels = order.map(index => own[index]!.species);
    return { status: 'preliminary', phase: 'teampreview', cutoff: state.cutoff, fallbackReason: reason,
      recommendation: { protocol: previewProtocol(order), label: 'Välj ' + labels.join(', '),
        leads: labels.slice(0, 2), reserves: labels.slice(2) } };
  }
  const active = request.side.pokemon.filter(mon => mon.active);
  if (active.length !== 2) return null;
  if (request.mode === 'switch') {
    if (request.forceSwitch.length !== 2 || !request.forceSwitch.some(Boolean)) return null;
    const reserves = request.side.pokemon.flatMap((mon, index) => {
      const hp = health(mon.condition);
      return !mon.active && hp ? [{ protocol: 'switch ' + (index + 1), label: 'Byt till ' + speciesOf(mon.details).name, hp }] : [];
    }).sort((a, b) => b.hp - a.hp);
    if (!reserves.length) return null;
    const actions = request.forceSwitch.map(needed => needed ? reserves.shift() : undefined);
    return { status: 'preliminary', phase: 'switch', cutoff: state.cutoff, fallbackReason: reason,
      recommendation: { protocol: actions.map(action => action?.protocol ?? 'pass').join(', '),
        label: actions.flatMap(action => action ? [action.label] : []).join(' + ') } };
  }
  if (request.active.length !== 2) return null;

  const foe = other(state.side);
  if (active.some((mon, index) => {
    if (health(mon.condition) === 0) return request.active[index] != null;
    const visible = field.get(state.side + (index === 0 ? 'a' : 'b'));
    return !visible || visible.ident !== mon.ident.slice(4) || speciesOf(visible.details).id !== speciesOf(mon.details).id;
  })) return null;
  const targets = ['a', 'b'].flatMap((slot, index) => {
    const visible = field.get(foe + slot);
    if (!visible) return [];
    const species = speciesOf(visible.details);
    return species.exists ? [{ species, index: index + 1, uncertainType: visible.uncertainType }] : [];
  });
  if (!targets.length) return null;

  const decisions = request.active.map((slot, slotIndex) => {
    const mon = active[slotIndex]!;
    if (!slot) return health(mon.condition) === 0 ? [{ protocol: 'pass', label: 'Pass', score: 0, mega: false }] : [];
    if (!Array.isArray(slot.moves)) return [];
    const base = speciesOf(mon.details);
    const stone = dex.items.get(mon.item);
    const megaName = stone.megaStone?.[base.name];
    const megaForm = typeof megaName === 'string' ? dex.species.get(megaName) : null;
    const forms = [{ attacker: base, mega: false }];
    if (slot.canMegaEvo === true && megaForm?.exists && megaForm.isMega) forms.push({ attacker: megaForm, mega: true });
    return forms.flatMap(({ attacker, mega }) => slot.moves.flatMap((move, index) => {
      const data = dex.moves.get(move.id);
      if (move.disabled !== false || !Number.isInteger(move.pp) || move.pp <= 0 || !data.exists) return [];
      const command = 'move ' + (index + 1);
      const choice = (target: string, label: string, score: number) => ({
        protocol: command + target + (mega ? ' mega' : ''),
        label: label + (mega ? ' (Mega)' : ''), score, mega,
      });
      if (data.id === 'protect' && move.target === 'self') return [choice('', data.name, 0.1)];
      if (data.category === 'Status' || !data.basePower || id(move.id) === 'fakeout') return [];
      const score = (target: typeof targets[number]) => {
        const typeFactor = target.uncertainType ? 1 : dex.getImmunity(data.type, target.species)
          ? 2 ** dex.getEffectiveness(data.type, target.species) : 0;
        const stat = data.category === 'Physical' ? 'atk' : 'spa';
        const estimatedOffense = mega ? (attacker.baseStats[stat] + 50) / (base.baseStats[stat] + 50) : 1;
        return data.basePower * typeFactor * (attacker.types.includes(data.type) ? 1.5 : 1) *
          (data.accuracy === true ? 1 : data.accuracy / 100) * estimatedOffense;
      };
      if (move.target === 'allAdjacentFoes') {
        return [choice('', data.name, targets.reduce((sum, target) => sum + score(target), 0) * (targets.length > 1 ? 0.75 : 1))];
      }
      if (!['normal', 'adjacentFoe'].includes(move.target)) return [];
      return targets.map(target => choice(' ' + target.index,
        data.name + ' → ' + target.species.name + ' (motståndarplats ' + target.index + ')', score(target)));
    })).filter(choice => choice.score > 0);
  });
  const [left, right] = decisions;
  const best = left?.flatMap(a => (right ?? []).flatMap(b => a.mega && b.mega ? [] : [[a, b]]))
    .sort((a, b) => b[0]!.score + b[1]!.score - (a[0]!.score + a[1]!.score))[0];
  if (!best) return null;
  return { status: 'preliminary', phase: 'move', cutoff: state.cutoff, fallbackReason: reason,
    recommendation: { protocol: best.map(choice => choice.protocol).join(', '),
      label: best.map(choice => choice.label).join(' + ') } };
}
