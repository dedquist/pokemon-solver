import type { Battle } from 'pokemon-showdown';
import type { Choice } from './simulator';

export type Player = 'p1' | 'p2';
export const otherSide = (player: Player): Player => player === 'p1' ? 'p2' : 'p1';

type SlotChoice = Choice & { setsTailwind?: boolean };

type RequestedMove = { id: string; move: string; target: string; disabled?: boolean | string };

export function enumerateChoices(battle: Battle, player: Player, allowMega = false, allowSwitch = false, allowTera = false): Choice[] {
  const side = battle[player];
  if (side.requestState !== 'move') throw new Error('Expected a Showdown move request for ' + player);
  const foe = battle[otherSide(player)];
  const slots: SlotChoice[][] = side.active.map((pokemon: any, slot: number) => {
    if (!pokemon || pokemon.fainted || pokemon.volatiles.commanding) {
      return [{ id: 'Pass', protocol: 'pass', weight: 1 }];
    }
    const request = pokemon.getMoveRequestData();
    const moves: RequestedMove[] = request.moves;
    const legal = moves.flatMap<SlotChoice>((move, index) => {
      if (move.disabled) return [];
      const protocol = 'move ' + (index + 1);
      const moveData = battle.dex.moves.get(move.id);
      const moveType = moveData.category;
      const setsTailwind = move.id === 'tailwind';
      // Selection uses current side conditions and the acting Pokemon's own state.
      const policyPenalty = Number(setsTailwind && Boolean(side.sideConditions.tailwind)) +
        Number(Boolean(moveData.stallingMove && pokemon.volatiles.stall)) +
        2 * Number(move.id === 'fakeout' && pokemon.activeMoveActions > 0);
      if (!battle.actions.targetTypeChoices(move.target)) {
        const weight = moveType === 'Status' ? 1 : 4;
        return [{ id: move.move, protocol, weight, policyPenalty, setsTailwind }];
      }
      const targets = [
        ...foe.active.map((target: any, i: number) => ({ target, loc: i + 1 })),
        ...side.active.map((target: any, i: number) => ({ target, loc: -i - 1 })),
      ].filter(({ target, loc }) => target && !target.fainted && battle.validTargetLoc(loc, pokemon, move.target));
      if (!targets.length) return [];
      return targets.map(({ target, loc }) => ({
        id: move.move + ' → ' + target.name + ' (' + (loc > 0 ? 'motståndarplats ' : 'egen plats ') + Math.abs(loc) + ')',
        protocol: protocol + ' ' + loc,
        policyPenalty: policyPenalty + 2 * Number(loc < 0 && moveType !== 'Status'),
        weight: (loc > 0 && moveType !== 'Status' ? 4 : 1) / targets.length,
      }));
    });
    if (allowSwitch && !pokemon.trapped) {
      for (const [index, reserve] of side.pokemon.entries()) {
        if (!reserve.fainted && !side.active.includes(reserve)) {
          legal.push({ id: 'Switch to ' + reserve.species.name, protocol: 'switch ' + (index + 1),
            weight: 0.7 + reserve.hp / reserve.maxhp, policyPenalty: 0, setsTailwind: false });
        }
      }
    }
    if (!legal.length && (pokemon.getLockedMove() || !moves.some(move => !move.disabled))) {
      return [{ id: 'Forced move in slot ' + (slot + 1), protocol: 'default', weight: 1 }];
    }
    const gimmick = allowMega && request.canMegaEvo ? 'mega' : allowTera && request.canTerastallize ? 'terastallize' : '';
    if (gimmick) {
      return [...legal, ...legal.filter(choice => choice.protocol.startsWith('move '))
        .map(choice => ({ ...choice, id: choice.id + (gimmick === 'mega' ? ' (Mega)' : ' (Tera)'),
          protocol: choice.protocol + ' ' + gimmick }))];
    }
    return legal;
  });
  const result: Choice[] = [];
  for (const first of slots[0] ?? []) {
    for (const second of slots[1] ?? []) {
      const pair = {
        id: first.id + ' + ' + second.id,
        protocol: first.protocol + ', ' + second.protocol,
        weight: first.weight * second.weight,
        policyPenalty: (first.policyPenalty ?? 0) + (second.policyPenalty ?? 0) +
          Number(Boolean(first.setsTailwind && second.setsTailwind)),
      };
      if (side.choose(pair.protocol) && side.isChoiceDone()) result.push(pair);
    }
  }
  side.clearChoice();
  return result;
}

export function enumerateReplacements(battle: Battle, player: Player): Choice[] {
  const side = battle[player];
  if (side.requestState !== 'switch') throw new Error('Expected a replacement request for ' + player);
  const reserves = side.pokemon.flatMap((pokemon: any, index: number) =>
    pokemon.fainted || side.active.includes(pokemon) ? [] :
      [{ protocol: 'switch ' + (index + 1), weight: 1 + pokemon.hp / pokemon.maxhp }]);
  const slots = [{ protocol: 'pass', weight: 1 }, ...reserves];
  const result: Choice[] = [];
  for (const first of slots) for (const second of slots) {
    const protocol = first.protocol + ', ' + second.protocol;
    if (side.choose(protocol) && side.isChoiceDone()) result.push({ id: protocol, protocol, weight: first.weight * second.weight });
  }
  side.clearChoice();
  return result;
}

export function applyContinuationWeights(choices: Choice[]): Choice[] {
  const minimum = choices.reduce((best, choice) => Math.min(best, choice.policyPenalty ?? 0), Infinity);
  return choices.map(choice => (choice.policyPenalty ?? 0) === minimum ? choice : { ...choice, weight: 0 });
}

export function sampleChoice(choices: Choice[], fraction: number, uniform: boolean): Choice {
  if (!choices.length) throw new Error('Showdown has no supported move pair');
  if (!uniform) choices = applyContinuationWeights(choices).filter(choice => choice.weight > 0);
  if (!choices.length) throw new Error('No move pair has positive policy weight');
  let draw = fraction * choices.reduce((sum, choice) => sum + (uniform ? 1 : choice.weight), 0);
  for (const choice of choices) {
    draw -= uniform ? 1 : choice.weight;
    if (draw < 0) return choice;
  }
  return choices[choices.length - 1]!;
}
