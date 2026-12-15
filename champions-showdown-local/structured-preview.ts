import type { Battle } from '../champions-coach/node_modules/pokemon-showdown';
import type { eliteEncoder } from '../champions-coach/src/elite-observation';
import type { Player } from '../champions-coach/src/choices';

export function structuredPreviewRows(battle: Battle, side: Player, protocols: readonly string[],
  encode: ReturnType<typeof eliteEncoder>, weight: number) {
  const player = battle[side];
  const original = player.pokemon;
  const canonical = [...original].sort((a, b) => a.species.id.localeCompare(b.species.id));
  const menus = protocols.map(protocol => [...protocol.slice(5)].map(digit => original[Number(digit) - 1]!));
  try {
    // Every Pokémon occupies every roster slot once. Keep the requested lead
    // and reserve order intact while translating the corresponding action.
    return canonical.map((_, offset) => {
      const roster = canonical.slice(offset).concat(canonical.slice(0, offset));
      player.pokemon = roster;
      const mapped = menus.map(menu => 'team ' + menu.map(mon => roster.indexOf(mon) + 1).join(''));
      return { position: encode(battle, side, mapped), weight: weight / canonical.length };
    });
  } finally {
    player.pokemon = original;
  }
}
