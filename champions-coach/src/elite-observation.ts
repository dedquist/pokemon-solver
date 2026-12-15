import { Dex, type Battle } from 'pokemon-showdown';
import { extractChannelMessages } from 'pokemon-showdown/dist/sim/battle.js';
import type { Player } from './choices';
import type { SmogonSet } from './smogon-priors';

export const eliteSchema = 'reg-md-relational/1';
export const tokenFields = 8;
export const scalars = 18;
export const buckets = 32768;
const dex = Dex.forFormat('gen9championsvgc2026regmd');
const stats = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'] as const;
const id = (value: string) => dex.toID(value) as string;
const statVector = (record?: Record<string, number>, scale = 200) =>
  stats.map(stat => (record?.[stat] ?? 0) / scale);

type Token = { cat: number[]; num: number[] };
function token(kind: string, attrs: string[] = [], values: number[] = []): Token {
  return {
    cat: Array.from({ length: tokenFields }, (_, i) => {
      const key = i === 0 ? kind : attrs[i - 1];
      if (!key) return 0;
      let hash = 2166136261;
      for (const char of key) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
      return 1 + (hash >>> 0) % (buckets - 1);
    }),
    num: Array.from({ length: scalars }, (_, i) => values[i] ?? 0),
  };
}
const tagged = (kind: string, value: string | undefined) => value ? kind + ':' + id(value) : '';
function moveToken(move: string, slot: string, pp?: number, maxpp?: number, disabled = false, weight = 1, rules = dex) {
  const data = rules.moves.get(move);
  return token('move', [slot, tagged('move', move), tagged('type', data.type), tagged('category', data.category),
    tagged('target', data.target)], [data.basePower / 200 || 0, data.accuracy === true ? 1 : (data.accuracy || 0) / 100,
    data.priority / 7 || 0, pp === undefined ? -1 : pp / Math.max(1, maxpp ?? pp), Number(disabled), weight]);
}

type Seen = {
  key: string; species: string; base: string; hp?: [number, number]; status?: string; faint?: boolean;
  statusKnown?: boolean; ability?: string; item?: string; consumed?: boolean; moves: Set<string>;
  boosts: Record<string, number>; effects: Set<string>; types?: string[];
};
const knownEvents = new Set([
  'switch', 'drag', 'replace', 'detailschange', '-formechange', '-mega', 'move', 'faint', '-damage', '-heal', '-sethp',
  '-status', '-curestatus', '-boost', '-unboost', '-setboost', '-clearboost', '-clearallboost', '-swapboost',
  '-copyboost', '-clearnegativeboost', '-invertboost', '-ability', '-endability', '-item', '-enditem', '-weather',
  '-fieldstart', '-fieldend', '-sidestart', '-sideend', '-start', '-end', '-activate', '-miss', '-fail', '-crit',
  '-immune', 'cant', '-singleturn', '-singlemove', '-supereffective', '-resisted', '-terastallize',
]);

export function observed(log: readonly string[], player: Player) {
  const opponent = player === 'p1' ? 'p2' : 'p1';
  const lines = extractChannelMessages(log.join('\n'), [0])[0]!;
  const preview: string[] = [];
  const mons = new Map<string, Seen>();
  const slots = new Map<string, string>();
  const field = new Map<string, number>();
  const history: Token[] = [];
  let turn = 0;
  const last = (actor: string) => mons.get(actor.slice(5));
  for (const line of lines) {
    const [, event, subject = '', value = '', detail = '', ...extra] = line.split('|');
    const tags = [detail, ...extra];
    const sourced = tags.some(tag => tag.startsWith('[from]'));
    if (event === 'turn') turn = Number(subject) || turn;
    if (event === 'poke' && subject === opponent) preview.push(value.split(',')[0]!);
    if (!event || !knownEvents.has(event)) continue;
    const position = subject.slice(0, 3);
    const foe = subject.startsWith(opponent) && subject[3] === ':';
    const effect = id(value.replace(/^(?:move|ability|item): /, ''));
    const fieldSide = subject.startsWith(player) ? 'own' : subject.startsWith(opponent) ? 'foe' : 'field';
    if (event === '-weather') {
      if (!tags.includes('[upkeep]')) {
        for (const name of field.keys()) if (name.startsWith('weather:')) field.delete(name);
        if (id(subject) !== 'none') field.set('weather:' + id(subject), turn);
      }
    }
    if (event === '-fieldstart') field.set('field:' + id(subject.replace(/^move: /, '')), turn);
    if (event === '-fieldend') field.delete('field:' + id(subject.replace(/^move: /, '')));
    if (event === '-sidestart') field.set(fieldSide + ':' + effect, turn);
    if (event === '-sideend') field.delete(fieldSide + ':' + effect);
    const ref = (text: string) => /^(p[12])([ab]):/.test(text)
      ? (text.startsWith(player) ? 'own:' : 'foe:') + text[2] : '';
    const entityValue = ['switch', 'drag', 'replace', 'detailschange', '-formechange', 'move',
      '-ability', '-endability', '-item', '-enditem', '-status', '-curestatus', '-start', '-end', '-activate',
      '-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend', '-boost', '-unboost', '-setboost',
      '-singleturn', '-singlemove'].includes(event);
    history.push(token('history', [tagged('event', event), ref(subject) || fieldSide,
      entityValue ? tagged('event-value', event.startsWith('-weather') || event.startsWith('-field') ? subject : value.split(',')[0]) : '',
      ref(detail)], [turn / 30]));
    if (event === '-clearallboost') for (const mon of mons.values()) mon.boosts = {};
    if (!foe) continue;
    if (['switch', 'drag', 'replace'].includes(event)) {
      const key = subject.slice(5);
      const old = last(subject);
      if (event === 'replace') mons.delete(slots.get(position) ?? '');
      const species = value.split(',')[0]!;
      const base = dex.species.get(species).baseSpecies;
      mons.set(key, { key, species, base, item: old?.item, consumed: old?.consumed, ability: old?.ability,
        moves: old?.moves ?? new Set(), boosts: {}, effects: new Set() });
      slots.set(position, key);
    }
    const mon = last(subject);
    if (!mon) continue;
    if (event === 'detailschange' || event === '-formechange') {
      mon.species = value.split(',')[0]!;
      mon.ability = undefined;
      mon.types = undefined;
    }
    if (event === 'move' && !sourced && !mon.effects.has('transform')) mon.moves.add(value);
    if (event === '-ability') mon.ability = effect;
    if (event === '-activate' && value.startsWith('ability:')) {
      mon.ability ??= effect;
      mon.effects.add(effect);
    }
    if (event === '-item' || event === '-enditem') {
      mon.item = effect;
      mon.consumed = event === '-enditem';
    }
    if (event === 'faint') {
      mon.faint = true;
      mon.hp = [0, 0];
    }
    if (event === '-status' || event === '-curestatus') {
      mon.status = event === '-status' ? value : undefined;
      mon.statusKnown = true;
    }
    if (event === '-boost' || event === '-unboost' || event === '-setboost') {
      const delta = Number(detail);
      if (Number.isFinite(delta)) mon.boosts[value] = Math.max(-6, Math.min(6,
        event === '-setboost' ? delta : (mon.boosts[value] ?? 0) + (event === '-boost' ? delta : -delta)));
    }
    if (event === '-clearboost') mon.boosts = {};
    if (event === '-clearnegativeboost') for (const key of Object.keys(mon.boosts)) mon.boosts[key] = Math.max(0, mon.boosts[key]!);
    if (event === '-invertboost') for (const key of Object.keys(mon.boosts)) mon.boosts[key] = -mon.boosts[key]!;
    if (event === '-start' || event === '-end') {
      if (effect === 'typechange') mon.types = event === '-start' ? detail.split('/') : undefined;
      if (event === '-start') mon.effects.add(effect);
      else mon.effects.delete(effect);
    }
    const bar = ['switch', 'drag', 'replace'].includes(event) ? detail :
      ['-damage', '-heal', '-sethp'].includes(event) ? value : '';
    const hp = /^(\d+)\/(\d+)(?: (\w+))?/.exec(bar);
    if (hp && Number(hp[2]) > 0) {
      // Public Showdown bars are quantized. Never feed an opponent's exact HP.
      const current = Number(hp[1]), max = Number(hp[2]);
      mon.hp = [Math.max(0, current - 1) / max, current / max];
      mon.status = hp[3];
      mon.statusKnown = true;
    }
  }
  return { preview, mons, slots, field, history };
}

export function externalBcInput(battle: Battle, side: Player, protocols: string[]) {
  type OwnMon = {
    fainted: boolean; isActive: boolean; species: { baseSpecies: string; isMega?: boolean };
    hp: number; maxhp: number; item: string; ability: string; status: string;
    boosts: Record<string, number>; moves: readonly string[];
  };
  const own: { active: (OwnMon | null)[]; pokemon: OwnMon[]; activeRequest: unknown } = battle[side];
  const visible = observed(battle.log, side);
  const foe = side === 'p1' ? 'p2' : 'p1';
  const seen = [...visible.mons.values()];
  const active = ['a','b'].map(slot => visible.mons.get(visible.slots.get(foe + slot) ?? ''));
  const conditions = (prefix: string) => [...visible.field.keys()].filter(k => k.startsWith(prefix+':')).map(k => k.split(':')[1]);
  const ownPreview = observed(battle.log, foe).preview.map(id);
  const state = {
    our: {active: own.active.map(m => !m || m.fainted ? null : {species:id(m.species.baseSpecies), hp_fraction:m.hp/m.maxhp,
      mega:!!m.species.isMega,item:m.item || '<none>',ability:m.ability,status:m.status,boosts:m.boosts,revealed_moves:[...m.moves].sort()}),
      bench:own.pokemon.filter(m=>!m.isActive&&!m.fainted).map(m=>({species_id:id(m.species.baseSpecies),hp_fraction:m.hp/m.maxhp})),
      preview_species:ownPreview, unseen_count:Math.max(0,ownPreview.length-observed(battle.log,foe).mons.size),side_conditions:conditions('own')},
    opp:{active:active.map(m=>!m||m.faint?null:{species:id(m.base),mega:!!dex.species.get(m.species).isMega,
      hp_fraction:m.hp?.[1]??1,item:m.consumed?'<none>':m.item,ability:m.ability,status:m.status,boosts:m.boosts,revealed_moves:[...m.moves].map(id).sort()}),
      bench:seen.filter(m=>!active.includes(m)&&!m.faint).map(m=>({species_id:id(m.base),hp_fraction:m.hp?.[1]??1})),
      preview_species:visible.preview.map(id),unseen_count:Math.max(0,visible.preview.length-seen.length),side_conditions:conditions('foe')},
    field:{turn:battle.turn,trick_room:visible.field.has('field:trickroom'),terrain:conditions('field').find(k=>k?.endsWith('terrain'))?.replace('terrain',''),
      weather:({raindance:'rain',sunnyday:'sun',sandstorm:'sand',snow:'snow',hail:'snow'} as Record<string,string>)[conditions('weather')[0]??'']}
  };
  const request = own.activeRequest as {active?:{moves:{id:string,target?:string}[]}[]} | null;
  const choices = protocols.map(protocol=>protocol.split(',').map((part,slot)=>{
    const [kind,idx,...flags]=part.trim().split(/\s+/);
    if(kind!=='move')return [kind==='switch'?'<switch>':'<pass>','<none>'];
    const move=request?.active?.[slot]?.moves[Number(idx)-1];
    if(!move)throw Error('Missing own move');
    const target=move.target??dex.moves.get(move.id).target, loc=Number(flags.find(f=>/^[+-]?\d+$/.test(f))??0);
    return [move.id,['all','allAdjacent','allAdjacentFoes'].includes(target)?'spread':
      ['normal','any','adjacentFoe','adjacentAlly','adjacentAllyOrSelf'].includes(target)?(loc<0?'ally':loc===2?'opp1':'opp0'):'self_or_field'];
  }));
  return {state,choices};
}

type SetPrior = Pick<SmogonSet, 'species' | 'moves' | 'ability' | 'item' | 'nature' | 'weight' | 'evs'>;
export function elitePublicPosition(log: readonly string[], player: Player, turn: number) {
  const foe = player === 'p1' ? 'p2' : 'p1';
  const publicView = observed(log, player);
  const ownView = observed(log, foe);
  const state = [token('position', ['phase:move'], [turn / 30]), token('public-replay')];
  for (const [effect, started] of publicView.field) state.push(token('field', [effect], [(turn - started) / 8]));
  for (const [view, side, prefix] of [[ownView, player, 'own'], [publicView, foe, 'foe']] as const) {
    const remaining = view.preview.slice();
    for (const mon of view.mons.values()) {
      const index = remaining.findIndex(species => dex.species.get(species).baseSpecies === mon.base);
      if (index >= 0) remaining.splice(index, 1);
    }
    const mons = [...view.mons.values(), ...remaining.map((species): Seen =>
      ({ key: '', species, base: species, moves: new Set(), boosts: {}, effects: new Set() }))];
    for (const [index, mon] of mons.entries()) {
      const member = prefix + '-member:' + index;
      const species = dex.species.get(mon.species);
      const active = mon.key ? ['a', 'b'].findIndex(slot => view.slots.get(side + slot) === mon.key) + 1 : 0;
      const [type1, type2] = mon.types ?? species.types;
      const fields = [member, tagged('species', mon.species), tagged('ability', mon.ability),
        tagged('item', mon.item), tagged('type', type1), tagged('type', type2), tagged('status', mon.status)];
      const hp = mon.faint ? [0, 0] : mon.hp ?? [-1, -1];
      state.push(prefix === 'own'
        ? token('own-mon', fields, [hp[1]!, Number(Boolean(mon.faint)), active, 1, ...stats.map(() => -1), ...statVector(mon.boosts, 6)])
        : token('foe-mon', fields, [...hp, Number(Boolean(mon.faint)), active, Number(Boolean(mon.statusKnown)),
          ...statVector(species.baseStats), ...statVector(mon.boosts, 6), Number(Boolean(mon.consumed))]));
      for (const move of mon.moves) state.push(moveToken(move, member));
      for (const effect of mon.effects) state.push(token(prefix + '-effect', [member, tagged('effect', effect)]));
    }
  }
  state.push(...historyWindow(publicView.history, 96));
  return { state, actions: [token('unobserved-action')] };
}

function historyWindow(history: Token[], limit: number) {
  return history.slice(-limit).map((entry, index, recent) => ({
    ...entry, num: entry.num.map((value, i) => i === 1 ? (recent.length - 1 - index) / limit : value),
  }));
}

export function eliteAuxClass(value: string) {
  return value ? 1 + (token('aux', [id(value)]).cat[1]! - 1) % 512 : 0;
}

export function eliteEncoder(priors: readonly SetPrior[], { modelOwnStats = false, historyLimit = 24 } = {}) {
  const bySpecies = new Map<string, SetPrior[]>();
  for (const set of priors) {
    const key = id(set.species);
    const rows = bySpecies.get(key) ?? [];
    rows.push(set);
    bySpecies.set(key, rows);
  }
  for (const rows of bySpecies.values()) rows.sort((a, b) => b.weight - a.weight);
  const compatible = (species: string, moves: Iterable<string>, ability?: string, item?: string) =>
    (bySpecies.get(id(species)) ?? []).filter(set => (!ability || id(set.ability) === id(ability)) &&
      (!item || id(set.item) === id(item)) &&
      [...moves].every(move => set.moves.some(candidate => id(candidate) === id(move))));
  return (battle: Battle, player: Player, protocols: readonly string[]) => {
    const own = battle[player];
    const foe = player === 'p1' ? 'p2' : 'p1';
    const view = observed(battle.log, player);
    const legacy = battle.format.id === 'gen9championsvgc2026regmd';
    const rules = legacy ? dex : battle.dex;
    const state = [token('position', [tagged('phase', own.requestState),
      legacy ? '' : tagged('format', battle.format.id)], [battle.turn / 30])];
    for (const [effect, started] of view.field) state.push(token('field', [effect], [(battle.turn - started) / 8]));
    const ownRefs = new Map<any, string>();
    for (const [i, mon] of own.pokemon.entries()) {
      const link = 'own-member:' + i;
      ownRefs.set(mon, link);
      const position = own.active.indexOf(mon);
      const types = mon.types as string[];
      const hp = mon.hp / mon.maxhp;
      const modeled = modelOwnStats ? compatible(mon.baseSpecies.name, mon.baseMoveSlots.map((move: { id: string }) => move.id),
        mon.baseAbility, mon.item || mon.lastItem) : [];
      const weight = modeled.reduce((sum, set) => sum + set.weight, 0);
      state.push(token('own-mon', [link, tagged('species', mon.species.name), tagged('ability', mon.ability),
        tagged('item', mon.item), tagged('type', types[0]), tagged('type', types[1]), tagged('status', mon.status)],
      [modelOwnStats ? Math.ceil(hp * 100) / 100 : hp, Number(mon.fainted), position + 1, mon.level / 100,
        ...(modelOwnStats ? stats.map(() => -1) : statVector({ ...mon.storedStats, hp: mon.maxhp })), ...statVector(mon.boosts, 6),
        (mon.boosts.accuracy ?? 0) / 6, (mon.boosts.evasion ?? 0) / 6]));
      const points = modelOwnStats ? stats.map(stat => weight > 0
        ? modeled.reduce((sum, set) => sum + (set.evs?.[stat] ?? 0) * set.weight, 0) / weight / 32 : -1)
        : statVector(mon.set.evs, 32);
      state.push(token('own-base', [link, modelOwnStats ? '' : tagged('nature', mon.set.nature), tagged('ability', mon.baseAbility)],
        [...statVector(mon.species.baseStats), ...points]));
      if (!legacy && mon.teraType) state.push(token('own-tera', [link, tagged('type', mon.teraType)], [Number(Boolean(mon.terastallized))]));
      for (const effect of Object.keys(mon.volatiles).sort()) state.push(token('own-effect', [link, tagged('effect', effect)]));
      if (mon.lastItem) state.push(token('own-used-item', [link, tagged('item', mon.lastItem)]));
      for (const [index, move] of mon.moveSlots.entries()) {
        state.push(moveToken(move.id, link, move.pp, move.maxpp, Boolean(own.activeRequest?.active?.[position]?.moves?.[index]?.disabled), 1, rules));
      }
    }

    const remaining = [...view.preview];
    const visible = [...view.mons.values()].map(mon => {
      const index = remaining.findIndex(species => id(rules.species.get(species).baseSpecies) === id(mon.base));
      if (index >= 0) remaining.splice(index, 1);
      return mon;
    });
    const foes = [...visible, ...remaining.map((species): Seen => ({
      key: '', species, base: species, moves: new Set(), boosts: {}, effects: new Set(),
    }))];
    for (const [index, mon] of foes.entries()) {
      const link = 'foe-member:' + index;
      const species = rules.species.get(mon.species);
      const active = mon.key ? ['a', 'b'].findIndex(slot => view.slots.get(foe + slot) === mon.key) + 1 : 0;
      const types = mon.types ?? species.types;
      state.push(token('foe-mon', [link, tagged('species', mon.species), tagged('ability', mon.ability), tagged('item', mon.item),
        tagged('type', types[0]), tagged('type', types[1]), tagged('status', mon.status)],
      [...mon.hp ?? [-1, -1], Number(mon.faint ?? false), active, Number(mon.statusKnown ?? false),
        ...statVector(species.baseStats), ...statVector(mon.boosts, 6), Number(mon.consumed ?? false)]));
      for (const effect of [...mon.effects].sort()) state.push(token('foe-effect', [link, tagged('effect', effect)]));
      for (const move of mon.moves) state.push(moveToken(move, link, undefined, undefined, false, 1, rules));
      // Weights here represent catalog assumptions, with residual/unknown mass.
      // Keep hypotheses separate and do not read simulated opponent sets.
      const changedForm = id(mon.base) !== id(mon.species);
      const matches = compatible(changedForm ? mon.base : mon.species, mon.moves,
        changedForm ? undefined : mon.ability, mon.item);
      const total = matches.reduce((sum, set) => sum + set.weight, 0);
      let residual = 1;
      for (const [rank, set] of matches.slice(0, 2).entries()) {
        const weight = 0.9 * set.weight / total;
        residual -= weight;
        const hypothesis = link + ':set:' + rank;
        state.push(token('foe-hypothesis', [link, hypothesis, tagged('ability', set.ability), tagged('item', set.item),
          tagged('nature', set.nature)], [weight, ...statVector(set.evs, 32)]));
        for (const move of set.moves) state.push(moveToken(move, hypothesis, undefined, undefined, false, weight, rules));
      }
      state.push(token('foe-unknown-set', [link], [residual]));
    }
    state.push(...historyWindow(view.history, historyLimit));

    const actions = protocols.map(protocol => {
      if (protocol.startsWith('team ')) {
        return token('preview-action', [...protocol.slice(5)].map(digit => 'own-member:' + (Number(digit) - 1)));
      }
      const fields = protocol.split(', ').flatMap((choice, slot) => {
        const [kind, index, target] = choice.split(' ');
        if (kind === 'move') {
          return [tagged('move', own.active[slot]?.moveSlots[Number(index) - 1]?.id),
            /^-?\d+$/.test(target ?? '') ? 'target:' + target : '',
            choice.endsWith(' mega') ? 'mega' : choice.endsWith(' terastallize') ? 'terastallize' : ''];
        }
        if (kind === 'switch') return [ownRefs.get(own.pokemon[Number(index) - 1]) ?? '', 'switch', ''];
        return [kind ?? '', '', ''];
      });
      return token('joint-action', fields);
    });
    return { state, actions };
  };
}
