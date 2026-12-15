import { readStandardClient } from './standard-client.mjs';
import { captureAddress, officialCapture, officialFormatId, officialPlayOrigin, officialTiers, origin,
  publicCommands, version, wireObservation } from './protocol.mjs';

export class MotorUnavailable extends Error {}

export async function activeCapture(tabs, kind = 'saved') {
  const [before] = await tabs.query({ active: true, currentWindow: true });
  const binding = captureAddress(before?.url, kind);
  const message = { type: 'read-local-capture', kind, query: new URL(before.url).search };
  const response = await tabs.sendMessage(before.id, message);
  const input = JSON.parse(response?.text ?? 'null');
  if (response?.url !== before.url || input?.source?.tab !== (typeof binding === 'string' ? binding : binding.tab) ||
      (typeof binding !== 'string' && input?.source?.room !== binding.room)) throw new Error('Fel lokal flik, rum eller stängt beslut');
  const verify = async () => {
    const [after] = await tabs.query({ active: true, currentWindow: true });
    if (after?.id !== before.id || after?.url !== before.url) throw new Error('Fliken ändrades under analysen');
    const current = await tabs.sendMessage(after.id, message);
    if (current?.url !== response.url || current?.text !== response.text) throw new Error('Beslutspunkten ändrades under analysen');
  };
  await verify();
  return { input, verify };
}

export async function requestAdvice(input, fetcher = fetch) {
  if (input?.source?.capture === officialCapture) throw new Error('Officiella matcher har skrivskyddad lägeskontroll');
  return postObservation('/recommend', input, fetcher);
}

export function requestInspection(input, fetcher = fetch) {
  return postObservation('/inspect', input, fetcher);
}

export async function requestTrainingAdvice(input, confirmed, fetcher = fetch, savedTeam, siteTeams, updates) {
  if (confirmed !== true || input?.source?.capture !== officialCapture) {
    throw new Error('Bekräfta träning med införstådd motståndare från en officiell matchflik.');
  }
  const report = await postObservation('/training', input, fetcher, true, savedTeam, siteTeams, updates);
  if (report.observedPolicyAvailable === 'yes' && updates?.neural && !updates.structuredSession && !report.analysisOnly && !report.recommendation &&
      ['unmatched', 'incomplete'].includes(report.status) && input.cutoff.turn > 0) {
    return postObservation('/training', input, fetcher, true, savedTeam, siteTeams, { ...updates, observedOnly: true });
  }
  return report;
}

async function postObservation(path, input, fetcher, trainingConfirmed, savedTeam, siteTeams, updates) {
  const expected = { room: input?.source?.room, tab: input?.source?.tab, capture: input?.source?.capture,
    side: input?.side, turn: input?.cutoff?.turn, through: input?.cutoff?.through, requestId: input?.own?.requestId };
  const observation = wireObservation(input, expected);
  const evaluation = updates?.observedOnly ? 'observed-policy' : updates?.structuredSession ? 'structured' : updates?.neural ? 'neural' : undefined;
  const body = JSON.stringify({ expected, observation, trainingConfirmed, savedTeam, siteTeams, evaluation,
    policy: updates?.policy || undefined, recordTraining: updates?.recordTraining,
    session: updates?.structuredSession });
  let response;
  try {
    response = await fetcher(origin + path, {
      method: 'POST', headers: { 'Content-Type': 'application/json',
        ...(updates ? { Accept: 'application/x-ndjson' } : {}) }, credentials: 'omit', redirect: 'error', body,
    });
  } catch (cause) {
    const commands = {
      '/inspect': 'bun run server.ts --inspect-only',
      '/training': 'bun run server.ts',
      '/recommend': 'bun run server.ts --model "sökväg till modellfilen"',
    };
    throw new MotorUnavailable(`Ingen kontakt med den lokala motorn på ${origin}. Kontrollera att den körs i champions-showdown-local med ${commands[path]}.`, { cause });
  }
  if (path === '/training' && response.status === 503) throw new MotorUnavailable('Den lokala motorn är tillfälligt otillgänglig.');
  if (response.ok && updates && response.headers.get('Content-Type')?.startsWith('application/x-ndjson')) {
    return readTrainingUpdates(response, updates);
  }
  if (response.ok && updates?.finalOnly) throw new Error('Automatspel kräver en analysström med slutsvar.');
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? 'Lokal analys misslyckades');
  if (evaluation && result.recommendation && !Number.isSafeInteger(result.neuralGeneration)) {
    throw new Error('Analysen saknar värdenät. Starta om den uppdaterade lokala motorn.');
  }
  return result;
}

async function readTrainingUpdates(response, { activity, progress, status, neural }) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let finalReport;
  try {
    while (true) {
      const { done, value } = await reader.read().catch(cause => {
        throw new MotorUnavailable('Anslutningen till den lokala motorn bröts.', { cause });
      });
      if (done) {
        if (finalReport) return finalReport;
        throw new MotorUnavailable('Analysströmmen avslutades före slutsvaret.');
      }
      buffer += value;
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const event = JSON.parse(buffer.slice(0, end));
        buffer = buffer.slice(end + 1);
        activity?.();
        if (event.type === 'error') throw new Error(event.error);
        if (neural && event.report?.recommendation && !Number.isSafeInteger(event.report.neuralGeneration)) {
          throw new Error('Analysen saknar värdenät. Starta om den uppdaterade lokala motorn.');
        }
        if (event.type === 'status') status?.(event.status);
        if (event.type === 'done') finalReport = event.report;
        if (event.type === 'progress') await progress?.(event.report);
      }
      if (buffer.length > 1024 * 1024) throw new Error('Analysströmmen innehåller en för stor rad.');
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export async function saveTrainingMatch(record, fetcher = fetch) {
  const response = await fetcher(origin + '/match-result', { method: 'POST', credentials: 'omit', redirect: 'error',
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(record) });
  if (!response.ok) throw new Error('Matchen kunde inte sparas för träning.');
}

const officialClient = { origin: officialPlayOrigin, formatId: officialFormatId, tiers: officialTiers };

export async function activeDecisionStatus(tabs, scripting, hosted, playback, botAccount) {
  const [tab] = await tabs.query({ active: true, currentWindow: true });
  if (!tab?.url || !(hosted ? new URL(tab.url).origin === officialPlayOrigin :
      /^http:\/\/(?:127\.0\.0\.1|localhost)(?::\d+)?\//.test(tab.url))) return null;
  const bot = hosted && playback?.tabId === tab.id ? playback : null;
  const [frame] = await scripting.executeScript({
    target: bot ? { tabId: tab.id, documentIds: [bot.documentId] } : { tabId: tab.id }, world: 'MAIN',
    func: readStandardClient, args: [[], hosted ? { ...officialClient, botAccount } : null, true, null, bot] });
  const [current] = await tabs.query({ active: true, currentWindow: true });
  if (current?.id !== tab.id || current.url !== tab.url || !frame?.documentId || !frame.result) return null;
  return { ...frame.result, tabId: tab.id, documentId: frame.documentId };
}

export function decisionKey(status) {
  if (!matchKey(status) || status.unavailable || !Number.isSafeInteger(status.requestId) ||
      !Number.isSafeInteger(status.turn)) return null;
  return JSON.stringify([status.tabId, status.documentId, status.room, status.side, status.turn, status.requestId, status.phase]);
}

export function matchKey(status) {
  if (!status?.documentId || !status.room || !status.side) return null;
  return JSON.stringify([status.tabId, status.documentId, status.room, status.side]);
}

export function autoplayReady(status) {
  return Boolean(matchKey(status) && status.autoplayEligible &&
    (!status.unavailable || ['ots', 'request', 'choice', 'catchup'].includes(status.unavailable)));
}

export async function activeStandardClient(tabs, scripting, hosted = false, playback, botAccount) {
  const [tab] = await tabs.query({ active: true, currentWindow: true });
  const eligible = url => {
    if (!url) return false;
    const address = new URL(url);
    if (hosted) return address.origin === officialPlayOrigin && !address.username && !address.password;
    return address.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(address.hostname);
  };
  if (hosted && (!tab?.id || !eligible(tab.url))) {
    if (tab?.url && new URL(tab.url).origin === 'https://replay.pokemonshowdown.com') {
      throw new Error('Det här är en replay. Välj Granska officiell replay.');
    }
    throw new Error('Välj en flik på play.pokemonshowdown.com');
  }
  if (!tab?.id || !eligible(tab.url)) throw new Error('Välj ett matchrum i den lokalt körda Showdown-klienten');
  const bot = hosted && playback?.tabId === tab.id ? playback : null;
  const official = hosted ? { ...officialClient, botAccount } : null;
  async function read() {
    const [current] = await tabs.query({ active: true, currentWindow: true });
    if (current?.id !== tab.id || !eligible(current.url) || current.url !== tab.url) {
      throw new Error('Showdown-fliken ändrades under analysen');
    }
    const [frame] = await scripting.executeScript({
      target: bot ? { tabId: tab.id, documentIds: [bot.documentId] } : { tabId: tab.id }, world: 'MAIN',
      func: readStandardClient, args: [publicCommands, official, false, null, bot] });
    const [after] = await tabs.query({ active: true, currentWindow: true });
    if (after?.id !== tab.id || after.url !== tab.url) throw new Error('Showdown-fliken ändrades under analysen');
    const view = frame?.result;
    if (view?.unavailable) {
      const reasons = {
        room: 'Öppna själva matchrummet i Showdown-fliken.',
        disconnected: 'Showdown-klienten är inte ansluten. Vänta tills anslutningen är tillbaka.',
        format: 'Det valda rummet är inte Champions VGC Reg M-D-dubblar. BSS och Random Battle stöds inte.',
        ended: 'Matchen är avslutad. Öppna dess replay och välj Granska officiell replay.',
        request: 'Showdown har ännu inget eget val för dig. Vänta tills lagval, drag eller byte visas.',
        choice: 'Du har börjat eller skickat ett val. Analysera innan första valet på nästa begäran.',
        catchup: 'Vänta tills matchanimationerna hunnit ikapp.',
        targets: 'Väntar tills dragens mål kan verifieras.',
        ots: 'Väntar på en egen lagvalsbegäran medan frågan om öppet lagblad visas.',
        'team-size': 'En egen komplett begäran om att välja fyra av sex Pokémon krävs.',
        log: 'Tillägget kunde inte läsa den synliga matchloggen.',
      };
      throw new Error(reasons[view.unavailable] ?? 'Inget öppet eget Showdown-val');
    }
    if (!view || !frame.documentId) throw new Error(hosted
      ? 'Inget öppet eget val i Champions Reg M-D-dubblar' : 'Inget öppet eget Showdown-val');
    const channel = hosted ? officialCapture : 'standard-client';
    const source = { room: view.room, tab: channel, capture: channel };
    const cutoff = { turn: view.turn, through: view.lines.length, requestId: view.request.rqid };
    const input = wireObservation({ version, source, cutoff, side: view.side, lines: view.lines,
      own: { source, side: view.side, ...cutoff, request: view.request } }, { ...source, side: view.side, ...cutoff });
    return { documentId: frame.documentId, input, snapshot: view.snapshot };
  }
  const opened = await read();
  const { input } = opened;
  const key = decisionKey({ tabId: tab.id, documentId: opened.documentId, room: input.source.room, side: input.side,
    turn: input.cutoff.turn, requestId: input.cutoff.requestId, phase: input.own.request.mode });
  const submit = hosted ? async (protocol, authorize) => {
    const [active] = await tabs.query({ active: true, currentWindow: true });
    if (active?.id !== tab.id || active.url !== tab.url || !authorize()) return false;
    const [frame] = await scripting.executeScript({ target: { tabId: tab.id, documentIds: [opened.documentId] }, world: 'MAIN',
      func: readStandardClient, args: [publicCommands, official, false, { snapshot: opened.snapshot, protocol }, bot] });
    return frame?.documentId === opened.documentId && frame.result?.submitted === true ? frame.result : null;
  } : undefined;
  return { input, key, tabId: tab.id, documentId: opened.documentId, submit, verify: async () => {
    const current = await read();
    if (current.documentId !== opened.documentId || JSON.stringify(current.input) !== JSON.stringify(opened.input)) {
      throw new Error('Showdown-beslutet ändrades under analysen');
    }
  } };
}
