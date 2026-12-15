// This function runs only in the explicitly selected tab. Keep it self-contained
// so Chromium can execute it in the page's main world without adding a listener.
export function readStandardClient(allowedCommands, official, statusOnly = false, submission = null, playback = null) {
  if (official ? location.origin !== official.origin :
    location.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(location.hostname)) return null;
  const unavailable = (reason, scope) => official || statusOnly
    ? { unavailable: reason, ...(statusOnly ? scope : {}) } : null;
  const isBattle = room => /^battle-[a-z0-9-]+$/.test(room?.id ?? '');
  const modern = globalThis.PS?.room;
  const app = globalThis.app;
  const sideRoom = app?.curSideRoom;
  const classic = isBattle(sideRoom) && (!isBattle(app?.curRoom) || location.pathname === '/' + sideRoom.id)
    ? sideRoom : app?.curRoom;
  const room = modern ?? classic;
  if (!isBattle(room)) return unavailable('room');
  const connected = modern ? globalThis.PS.connection?.connected === true : app?.socket?.readyState === 1;
  if (official && !new RegExp('^battle-' + official.formatId + '-[0-9]+(?:-[a-z0-9]+pw)?$').test(room.id)) return unavailable('format');
  const request = room.request;
  const side = modern ? room.side?.id : room.side;
  const scope = ['p1', 'p2'].includes(side) ? { room: room.id, side } : undefined;
  const battle = room.battle;
  const queue = battle?.stepQueue;
  if (statusOnly && scope && request?.side?.id === side && Number.isSafeInteger(request.rqid)) {
    scope.requestId = request.rqid;
    if (Array.isArray(queue) && queue.length <= 15_000) {
      scope.choiceErrorAt = queue.findLastIndex(line => typeof line === 'string' &&
        /^\|error\|\[(?:Invalid|Unavailable) choice\]/.test(line));
    }
  }
  if (!connected || (modern && room.connected !== true)) return unavailable('disconnected', scope);
  const normalize = value => typeof value === 'string' ? value.toLowerCase().replace(/[^a-z0-9]/g, '') : '';
  const hasLog = Array.isArray(queue) && queue.length <= 15_000;
  if (official && statusOnly && scope && hasLog) {
    const prefix = '|showteam|' + (side === 'p1' ? 'p2' : 'p1') + '|';
    const sheets = new Set();
    for (const line of queue) {
      if (typeof line !== 'string') continue;
      if (line.startsWith('|turn|')) break;
      if (line.startsWith(prefix) && line.length <= 16_000 && !/[\r\n]/.test(line)) sheets.add(line);
    }
    scope.sheetLines = [...sheets];
  }
  const ratedMarker = hasLog && queue.findLast(line => typeof line === 'string' && /^\|rated(?:\||$)/.test(line));
  const tournament = hasLog && queue.some(line => typeof line === 'string' &&
    /^(?:\|tournament(?:\||$)|\|rated\|.*tournament)/i.test(line));
  const ladder = typeof ratedMarker === 'string' && /^\|rated(?:\|(?:Rated battle)?)?$/i.test(ratedMarker);
  const isMatchingBotAccount = () => {
    if (!official?.botAccount || !scope) return false;
    const ownPlayer = queue.findLast(line =>
      typeof line === 'string' && line.startsWith('|player|' + side + '|'))?.split('|')[3];
    const account = normalize(modern ? globalThis.PS.user?.userid : app?.user?.get?.('userid'));
    return account === official.botAccount && account === normalize(ownPlayer);
  };
  const unrated = !ratedMarker && (battle?.rated === false ||
    !battle?.rated && hasLog && queue.includes('|gametype|doubles'));
  const autoplayEligible = Boolean(official && hasLog && !tournament &&
    (unrated || ladder && isMatchingBotAccount()));
  if (statusOnly && scope) scope.autoplayEligible = autoplayEligible;
  const botRoom = autoplayEligible && scope && playback?.room === room.id && playback.side === side;
  if (statusOnly && botRoom && playback.skip && !battle.ended && battle.currentStep < queue.length &&
      battle.seeking !== Infinity && typeof battle.seekTurn === 'function') battle.seekTurn(Infinity);
  if (statusOnly && botRoom && playback.structured) {
    const finish = queue.findLast(line => typeof line === 'string' && /^\|(?:win\||tie(?:\||$))/.test(line));
    if (finish) {
      const forfeited = queue.some(line => typeof line === 'string' && /^(?:\|-message\||\|message\|).*\b(?:forfeited|lost due to inactivity|disconnected and did not reconnect)\b/i.test(line));
      const names = ['p1', 'p2'].map(player =>
        queue.findLast(line => typeof line === 'string' && line.startsWith('|player|' + player + '|'))?.split('|')[3]);
      const winner = names.indexOf(finish.split('|')[2]);
      const outcome = forfeited ? undefined : finish.startsWith('|tie') ? 0.5 :
        names.every(Boolean) && names[0] !== names[1] && winner >= 0 ? Number((winner === 0 ? 'p1' : 'p2') === side) : undefined;
      return unavailable('ended', { ...scope, outcome });
    }
  }
  if (battle?.ended) return unavailable('ended', scope);
  if (!['p1', 'p2'].includes(side) || request?.side?.id !== side || request.wait ||
      !Number.isSafeInteger(request.rqid) || request.rqid < 0 || !Array.isArray(request.side.pokemon)) {
    const ots = official && Array.isArray(queue) && queue.length <= 15_000 &&
      queue.findLast(line => typeof line === 'string' && /^\|uhtml(?:change)?\|otsrequest\|/.test(line));
    return unavailable(ots?.startsWith?.('|uhtml|') ? 'ots' : 'request',
      request?.side?.id && request.side.id !== side ? undefined : scope);
  }

  // A recommendation is a complete decision. Leave partially entered or
  // already submitted decisions to the standard client's controls.
  const choices = modern ? room.choices : room.choice;
  if (choices?.waiting || choices?.serializedChoice || choices?.current?.move ||
      choices?.choices?.some(choice => choice && choice !== 'pass') ||
      (!modern && (choices?.done > 0 || ['movetarget', 'switchposition', 'switch2'].includes(choices?.type)))) {
    return unavailable('choice', scope);
  }

  if (!Array.isArray(queue) || !Number.isSafeInteger(battle.currentStep) || queue.length > 15_000) return unavailable('log', scope);
  const phase = request.teamPreview === true ? 'teampreview' :
    request.forceSwitch?.includes(true) ? 'switch' : request.active?.length === 2 ? 'move' : null;

  // A background tab can stop animating while it continues receiving the log and own request.
  if (!botRoom && battle.currentStep < queue.length && !(official && phase === 'teampreview' &&
      queue.slice(battle.currentStep).every(line => typeof line === 'string' &&
        /^\|uhtml(?:change)?\|otsrequest\|/.test(line)))) return unavailable('catchup', scope);
  const chosen = request.maxChosenTeamSize ?? request.maxTeamSize ?? request.chosenTeamSize;
  if (official && phase === 'teampreview' && (request.side.pokemon.length !== 6 ||
      (chosen !== undefined && chosen !== 4))) return unavailable('team-size', scope);
  if (official && phase === 'move' && request.active.some(mon => mon && (
    !Array.isArray(mon.moves) || !mon.moves.length || mon.moves.some(move => !move.disabled &&
      !/^(?:adjacentAlly|adjacentAllyOrSelf|adjacentFoe|all|allAdjacent|allAdjacentFoes|allies|allySide|allyTeam|any|foeSide|normal|randomNormal|scripted|self)$/.test(move.target))
  ))) return unavailable('targets', scope);
  if (statusOnly) {
    if (!phase) return unavailable('request', scope);
    const turn = Number(queue.findLast(line => typeof line === 'string' && line.startsWith('|turn|'))?.slice(6) ?? 0);
    return { ...scope, turn, phase, autoplayEligible };
  }

  const pick = (value, names) => Object.fromEntries(names.filter(name => ['string', 'number', 'boolean'].includes(typeof value?.[name]))
    .map(name => [name, value[name]]));
  const pokemon = request.side.pokemon.map(mon => ({
    ...pick(mon, ['ident', 'details', 'condition', 'active', 'baseAbility', 'item', 'ability', 'commanding', 'reviving']),
    ...(Array.isArray(mon.moves) ? { moves: mon.moves.filter(move => typeof move === 'string') } : {}),
    ...(mon.stats ? { stats: pick(mon.stats, ['atk', 'def', 'spa', 'spd', 'spe']) } : {}),
  }));
  if (pokemon.some(mon => !mon.ident?.startsWith(side + ': '))) return null;
  const own = { ...pick(request, ['rqid', 'teamPreview', 'maxTeamSize']), side: { id: side, pokemon } };
  if (phase === 'teampreview' && Number.isSafeInteger(chosen)) own.maxTeamSize = chosen;
  if (Array.isArray(request.forceSwitch)) own.forceSwitch = request.forceSwitch.map(flag => flag === true);
  if (Array.isArray(request.active)) own.active = request.active.map(mon => mon && ({
    ...pick(mon, ['trapped', 'maybeTrapped', 'maybeDisabled', 'canMegaEvo']),
    moves: Array.isArray(mon.moves) ? mon.moves.map(move => pick(move, ['id', 'move', 'pp', 'maxpp', 'target', 'disabled'])) : [],
  }));

  const allowed = new Set(allowedCommands);
  const visible = [];
  const hp = (ident, value) => {
    const match = /^(\d+)\/(\d+)(?: ([a-z]+))?$/.exec(value);
    if (!match || !new RegExp('^' + side + '[ab]?: ').test(ident) || [100, 48].includes(Number(match[2]))) return value;
    const current = Number(match[1]), maximum = Number(match[2]);
    if (!maximum || current > maximum) return value;
    const percentage = Math.max(1, Math.floor(current * 100 / maximum));
    const color = percentage === 20 ? (current * 5 > maximum ? 'y' : 'r') :
      percentage === 50 ? (current * 2 > maximum ? 'g' : 'y') : '';
    return percentage + '/100' + color + (match[3] ? ' ' + match[3] : '');
  };
  for (let index = 0; index < queue.length; index++) {
    let line = queue[index];
    if (typeof line !== 'string' || line.length > 16_000) return null;
    if (line.startsWith('|split|')) {
      if (!/^\|split\|p[12]$/.test(line) || index + 2 >= queue.length) return null;
      line = queue[index + 2];
      index += 2;
      if (typeof line !== 'string' || (line && !/^\|(?:switch|drag|replace|-damage|-heal|-sethp)\|/.test(line))) return null;
    }
    if (!line.startsWith('|')) continue;
    const fields = line.split('|');
    const command = fields[1];
    if (!allowed.has(command) || (command === 'showteam' && (!official || fields[2] === side))) continue;
    if (official && command === 'tier' && official.tiers.includes(fields[2])) fields[2] = official.tiers[0];
    const healthFields = ['switch', 'drag', 'replace'].includes(command) ? [[2, 4]] :
      ['-damage', '-heal', '-sethp'].includes(command) ? [[2, 3]] : [];
    if (command === '-sethp' && /^p[12][ab]?: /.test(fields[4])) healthFields.push([4, 5]);
    for (const [actor, index] of healthFields) {
      fields[index] = hp(fields[actor], fields[index]);
      if (!/^(0|\d+\/(?:100|48)[gyr]?)(?: [a-z]+)?$/.test(fields[index])) return null;
    }
    visible.push(fields.join('|'));
  }
  const turn = Number(visible.findLast(line => line.startsWith('|turn|'))?.slice(6) ?? 0);
  const view = { room: room.id, side, turn, lines: visible, request: own };
  // Chromium may reorder object keys at the extension boundary.
  if (!submission) return official ? { ...view, snapshot: JSON.stringify(view) } : view;
  // Compare and submit in the same page task so a new request cannot arrive between them.
  if (!autoplayEligible || JSON.stringify(view) !== submission.snapshot ||
      typeof submission.protocol !== 'string') return null;
  const protocol = submission.protocol;
  if (phase === 'teampreview') {
    const order = /^team ([1-6]{4})$/.exec(protocol)?.[1];
    if (!order || new Set(order).size !== 4) return null;
  } else {
    const actions = protocol.split(', ');
    const bench = new Set();
    let megas = 0;
    if (actions.length !== 2 || !actions.every((action, slot) => {
      const current = own.active?.[slot];
      const replacement = phase === 'switch' && own.forceSwitch?.[slot];
      if (action === 'pass') return phase === 'switch' ? !replacement ||
        own.side.pokemon.filter(mon => !mon.active && !mon.condition?.endsWith(' fnt')).length <
          own.forceSwitch.filter(Boolean).length : phase === 'move' && !current;
      const change = /^switch ([1-6])$/.exec(action);
      if (change) {
        const index = Number(change[1]) - 1;
        const mon = own.side.pokemon[index];
        if (!mon || mon.active || !mon.condition || mon.condition.endsWith(' fnt') || bench.has(index) ||
            !(replacement || phase === 'move' && current && !current.trapped)) return false;
        bench.add(index);
        return true;
      }
      const move = /^move ([1-9]\d*)(?: (-?[12]))?( mega)?$/.exec(action);
      const option = move && current?.moves[Number(move[1]) - 1];
      return Boolean(phase === 'move' && option && !option.disabled && (option.pp ?? 1) > 0 &&
        (!move[3] || current.canMegaEvo && ++megas === 1));
    })) return null;
  }
  const logThrough = queue.length;
  // The text-command parser can consume a complete move pair locally, for
  // example when it has already inserted its own pass for a fainted slot.
  if (modern && typeof room.sendDirect === 'function' && choices) {
    room.sendDirect('/choose ' + protocol + '|' + request.rqid);
    choices.serializedChoice = protocol;
    room.updateChoiceNotification?.();
    room.update?.(null);
  } else if (!modern && typeof room.endTurn === 'function' && typeof room.sendDecision === 'function') {
    room.choice = phase === 'teampreview' ? { teamPreview: [...protocol.slice(5)].map(Number) } :
      { choices: protocol.split(', ') };
    room.endTurn();
  } else return null;
  return { submitted: true, logThrough };
}
