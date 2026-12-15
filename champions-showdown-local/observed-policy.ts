import { start, other, type Model } from './coach';
import { readObservation } from './extension/protocol.mjs';
import { neutralChoices } from './neural-advice';
import { visibleField } from './preliminary';
import { eliteEncoder, observed } from '../champions-coach/src/elite-observation';
import { structuredPreviewRows } from './structured-preview';

// Construct encoder inputs only. Never advance or checkpoint this estimated position.
export function observedPolicy(model: Model, state: ReturnType<typeof readObservation>, encode: ReturnType<typeof eliteEncoder>,
  { allowLockedRequests = false } = {}) {
  const request = state.request;
  if (!request || !['teampreview', 'move', 'switch'].includes(request.mode) || state.side !== model.side ||
      state.source.room !== model.source.room || request.side.pokemon.length !== (request.mode === 'teampreview' ? 6 : 4)) return;
  const battle = start(model.own, model.own, model.side, [1, 2, 3, 4]);
  const side = battle[model.side];
  const roster = request.side.pokemon;
  const team = side.pokemon.slice();
  const field = visibleField(state);
  const ownView = observed(state.events, other(model.side));
  const order = [];
  for (const [i, row] of roster.entries()) {
    const species = battle.dex.species.get(row.details.split(',')[0]);
    const mon = team.find(p => p.species.id === species.id) ??
      team.find(p => p.species.name === species.baseSpecies);
    const hp = /^(\d+)\/(\d+)(?: (\w+))?$/.exec(row.condition);
    if (!mon || order.includes(mon) || !species.exists || row.reviving || row.commanding ||
        (!hp && row.condition !== '0 fnt') || (hp && (+hp[2]! < +hp[1]! || +hp[2]! < 1)) ||
        !Array.isArray(row.moves) || !row.stats || typeof row.item !== 'string' ||
        ['atk','def','spa','spd','spe'].some(k => !Number.isFinite(row.stats[k]))) return;
    order.push(mon);
    const seen = ownView.mons.get(row.ident.slice(4));
    mon.species = species;
    mon.types = seen?.types ?? species.types.slice();
    mon.position = i;
    mon.hp = hp ? +hp[1]! : 0;
    if (hp) mon.maxhp = +hp[2]!;
    mon.fainted = mon.hp === 0;
    mon.status = battle.dex.toID(hp?.[3] ?? '');
    mon.ability = battle.dex.toID(row.ability ?? row.baseAbility);
    mon.item = battle.dex.toID(row.item);
    Object.assign(mon.storedStats, row.stats);
    Object.assign(mon.boosts, seen?.boosts);
    for (const effect of seen?.effects ?? []) mon.volatiles[effect] = { id: effect };
    const moves = row.active && request.mode === 'move' && request.active[i] ? request.active[i].moves :
      row.moves.map((id: string) => ({ id }));
    mon.moveSlots = moves.map((m: { id: string; pp?: number; maxpp?: number }) => {
      const data = battle.dex.moves.get(m.id);
      return { id: data.id, move: data.name, target: data.target, pp: m.pp, maxpp: m.maxpp };
    });
  }
  if (request.mode === 'teampreview') {
    if (request.maxTeamSize !== 4 || order.some((mon, i) => mon !== team[i])) return;
    battle.log = state.events;
    const choices = neutralChoices(battle, model.side);
    return { phase: request.mode, cutoff: state.cutoff, choices, observedPolicy: true,
      rows: structuredPreviewRows(battle, model.side, choices.map(c => c.protocol), encode, 1) };
  }
  if (!roster[0].active || !roster[1].active || roster.slice(2).some(mon => mon.active)) return;
  side.pokemon = order;
  side.active = order.slice(0, 2);
  side.activeRequest = request as typeof side.activeRequest;
  battle.log = state.events;
  battle.turn = state.cutoff.turn;
  const bench = roster.flatMap((row, i) => row.active || order[i]!.fainted ? [] :
    [{ protocol: 'switch ' + (i + 1), id: 'Byt till ' + order[i]!.species.name }]);
  const pass = { protocol: 'pass', id: 'Pass' };
  const need = request.forceSwitch?.filter(Boolean).length ?? 0;
  if (request.mode === 'switch' && request.forceSwitch.length !== 2) return;
  const slots = side.active.map((mon, i) => {
    if (request.mode === 'switch') return request.forceSwitch[i] ? [...bench, ...(bench.length < need ? [pass] : [])] : [pass];
    const menu = request.active[i];
    if (mon.fainted) return [pass];
    if (!menu || field.get(model.side + 'ab'[i])?.ident !== roster[i].ident.slice(4)) return [];
    const locked = menu.moves[0];
    // On the second turn of a charging move or during recharge, Showdown sends
    // only the move's ID/name. The numeric choice lets Showdown reuse its target.
    if (allowLockedRequests && menu.trapped && menu.moves.length === 1 && locked && locked.target === undefined &&
        locked.pp === undefined && (locked.id === 'recharge' || battle.dex.moves.get(locked.id).exists)) {
      return [{ protocol: 'move 1', id: locked.move }];
    }
    const moves = menu.moves.flatMap((m, j) => {
      if (m.disabled || m.pp === 0 || !battle.dex.moves.get(m.id).exists || !m.target) return [];
      const targets = battle.actions.targetTypeChoices(m.target) ? [1,2,-1,-2].filter(loc => {
        const slot = Math.abs(loc) - 1;
        return (loc > 0 ? field.has(other(model.side) + 'ab'[slot]) : !side.active[slot]!.fainted) &&
          battle.validTargetLoc(loc, mon, m.target);
      }) : [0];
      return targets.flatMap(loc => (menu.canMegaEvo ? [false,true] : [false]).map(mega => ({
        protocol: 'move ' + (j + 1) + (loc ? ' ' + loc : '') + (mega ? ' mega' : ''),
        id: m.move + (loc ? ' → ' + (loc > 0 ? 'motståndarplats ' : 'egen plats ') + Math.abs(loc) : '') + (mega ? ' (Mega)' : ''),
      })));
    });
    return [...moves, ...(menu.trapped || menu.maybeTrapped ? [] : bench)];
  });
  const choices = slots[0]!.flatMap(a => slots[1]!.flatMap(b => {
    if (a.protocol.endsWith(' mega') && b.protocol.endsWith(' mega') ||
        a.protocol.startsWith('switch ') && a.protocol === b.protocol ||
        request.mode === 'switch' && [a,b].filter(x => x.protocol.startsWith('switch ')).length !== Math.min(bench.length,need)) return [];
    return [{ protocol: a.protocol + ', ' + b.protocol, id: a.id + ' + ' + b.id }];
  }));
  if (!choices.length) return;
  return { phase: request.mode, cutoff: state.cutoff, choices, observedPolicy: true,
    rows: [{ weight: 1, position: encode(battle, model.side, choices.map(c => c.protocol)) }] };
}
