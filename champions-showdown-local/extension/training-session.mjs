import { autoplayReady, decisionKey, matchKey, MotorUnavailable } from './transport.mjs';

export const trainingTimeoutMs = 30_000;

const stages = {
  ranking: 'Rankar drag med ligans nät',
  preparing: 'Läser matchläget',
  connecting: 'Ansluter till den lokala motorn',
  reconstructing: 'Återskapar matchläget',
  simulating: 'Simulerar dragpar',
  weighing: 'Väger möjliga Showdown-utfall',
  adjusting: 'Prövar alternativa motståndarset',
};
const count = new Intl.NumberFormat('sv-SE');

export function trainingStatusText(analysis, now = Date.now()) {
  const { status, since, updated, lastContact } = analysis;
  const seconds = ms => Math.ceil(Math.max(0, ms) / 1000);
  const title = stages[status.stage] ?? 'Analyserar lokalt';
  const elapsed = Math.floor(Math.max(0, now - since) / 1000);
  if (now - (lastContact ?? since) >= 8_000) {
    return { title: 'Väntar på svar från motorn', detail: elapsed + ' s har gått' };
  }
  const metrics = [];
  if (Number.isSafeInteger(status.depth)) metrics.push('Djup ' + status.depth);
  if (Number.isSafeInteger(status.total) && Number.isSafeInteger(status.completed)) {
    metrics.push(count.format(status.completed) + ' av ' + count.format(status.total) + ' simuleringar');
  }
  if (Number.isSafeInteger(status.attempts)) metrics.push(count.format(status.attempts) + ' prövade grenar');
  const remaining = status.etaMs - (now - updated);
  if (remaining > 0) metrics.push('Ca ' + seconds(remaining) + ' s till sökpasset är klart');
  else if (Number.isFinite(status.budgetRemainingMs)) {
    metrics.push('Tidsgräns om ca ' + seconds(status.budgetRemainingMs - (now - updated)) + ' s');
  } else metrics.push('Svarstid beräknas');
  metrics.push(elapsed + ' s har gått');
  return { title, detail: metrics.join(' · ') };
}

function knownTargets(protocol, input) {
  if (input.own.request.mode !== 'move') return true;
  const slots = new Set();
  for (const line of input.lines) {
    const [, event, actor, value] = line.split('|');
    const slot = /^(p[12][ab]): /.exec(actor)?.[1];
    if (!slot) continue;
    if (['switch', 'replace', 'drag'].includes(event)) slots.add(slot);
    if (event === 'faint') slots.delete(slot);
    if (event === 'swap' && /^[01]$/.test(value)) {
      const to = slot.slice(0, 2) + 'ab'[Number(value)];
      const fromOccupied = slots.has(slot);
      const toOccupied = slots.has(to);
      if (fromOccupied) slots.add(to); else slots.delete(to);
      if (toOccupied) slots.add(slot); else slots.delete(slot);
    }
  }
  const foe = input.side === 'p1' ? 'p2' : 'p1';
  return protocol.split(', ').every(action => {
    if (!action.startsWith('move ')) return true;
    const parsed = /^move \d+(?: (-?[12]))?(?: mega)?$/.exec(action);
    if (!parsed) return false;
    const [, loc] = parsed;
    if (!loc) return true;
    return slots.has((Number(loc) > 0 ? foe : input.side) + (Math.abs(Number(loc)) === 1 ? 'a' : 'b'));
  });
}

export function trainingSession({ read, requestAdvice, write, render, saveMatch }) {
  let session;
  const isRunning = () => Boolean(session?.visible && session.running);
  const update = () => render({ running: isRunning(),
    previous: session?.visible && session.last !== session.current ? session.last : undefined,
    analysis: session?.visible ? session.analysis : undefined });
  const retire = () => {
    if (!session) return;
    session.pending?.abort();
    session.pending = undefined;
    session.analysis = undefined;
    session.current = undefined;
    session.retry = undefined;
  };

  async function solve(state, marker, key) {
    const pending = new AbortController();
    let sent = false;
    state.pending = pending;
    const current = () => session === state && state.running && state.pending === pending && state.key === key;
    const since = Date.now();
    const analysis = { since, updated: since, status: { stage: 'preparing' }, lastContact: undefined };
    state.analysis = analysis;
    const setStatus = status => {
      if (!current() || pending.signal.aborted || !status?.stage) return;
      analysis.status = status;
      analysis.updated = Date.now();
      update();
    };
    let timeout;
    const resetTimeout = () => {
      clearTimeout(timeout);
      timeout = setTimeout(() => pending.abort(), trainingTimeoutMs);
    };
    const activity = () => {
      if (!current() || pending.signal.aborted) return;
      analysis.lastContact = Date.now();
      if (analysis.status.stage === 'connecting') setStatus({ stage: 'working' });
      resetTimeout();
    };
    resetTimeout();
    if (!state.retry) write(state.autoplay ? 'Väntar på slutresultatet från motorn.' : '');
    update();
    try {
      const capture = await read();
      if (!current() || capture.key !== key || pending.signal.aborted) return;
      const present = async (report, analysisOngoing) => {
        if (!current() || !report || (state.autoplay && analysisOngoing)) return;
        if (pending.signal.aborted) throw new Error('Tidsgräns');
        await capture.verify();
        if (!current()) return;
        if (pending.signal.aborted) throw new Error('Tidsgräns');
        if (report.cutoff?.requestId !== marker.requestId || report.cutoff?.turn !== marker.turn ||
          report.recommendation && (report.phase !== marker.phase || !knownTargets(report.recommendation.protocol, capture.input))) {
          throw new Error('Rådet matchar inte det aktuella valet och dess synliga mål.');
        }
        write({ ...report, analysisOngoing });
        if (report.recommendation) {
          const advice = write({ ...report, analysisOngoing: false }, true);
          state.last = state.current = { advice, verify: capture.verify, turn: marker.turn, phase: marker.phase };
          update();
        }
      };
      const report = await requestAdvice(capture, state.team, pending.signal, () => {
        if (!current() || pending.signal.aborted) return false;
        sent = true;
        setStatus({ stage: 'connecting' });
        return true;
      }, { activity, status: setStatus, finalOnly: state.autoplay, structuredSession: state.structuredSession, progress: advice => present(advice, true) });
      await present(report, false);
      if (current()) {
        if (sent) state.sentThrough = marker.requestId;
        if (state.autoplay && report?.status === 'complete' && report.recommendation?.protocol && report.analysisOnly !== true) {
          state.playedThrough = marker.requestId;
          const submitted = await capture.submit(report.recommendation.protocol, () => current() && !pending.signal.aborted);
          if (current() && submitted) {
            state.submission = { requestId: marker.requestId, logThrough: submitted.logThrough, advice: state.last.advice, token: report.trainingToken };
            write('Valet lämnat. Väntar på att Showdown går vidare.\n' + state.last.advice);
          }
          else if (current()) write('Valet skickades inte. Showdown-beslutet eller matchtypen kunde inte verifieras.');
        } else if (state.autoplay && report?.analysisOnly) {
          write('Experimentell sannolikhetsanalys är skrivskyddad.\n' + (state.current?.advice ?? report.reason ?? ''));
        } else if (state.autoplay) {
          write('Inget simulerat slutsvar. Automatspel väntar på nästa val.\n' +
            (state.current?.advice ?? report?.reason ?? ''));
        }
        state.retry = undefined;
      }
    } catch (error) {
      if (current()) {
        const retryable = !pending.signal.aborted && error instanceof MotorUnavailable;
        const message = retryable ? 'Väntar på den lokala motorn. Försöker igen automatiskt.'
          : pending.signal.aborted ? 'Motorn svarade inte i tid. Väntar på nästa beslut.' : error.message;
        write(state.current ? state.current.advice + '\n' + message : message);
        if (retryable) {
          const delay = Math.min((state.retry?.delay ?? 500) * 2, 8_000);
          state.retry = { delay, at: Date.now() + delay };
        } else {
          if (sent) state.sentThrough = marker.requestId;
          state.retry = undefined;
          state.blocked = key;
        }
      }
    } finally {
      clearTimeout(timeout);
      if (state.pending === pending) {
        state.pending = undefined;
        state.analysis = undefined;
      }
      update();
    }
  }

  async function observe(marker, message) {
    const state = session;
    if (!state) return;
    const scope = matchKey(marker);
    if (!scope || state.scope !== scope) {
      retire();
      if (marker?.tabId !== state.tabId) {
        state.visible = false;
        update();
        return;
      }
      session = undefined;
      write('Matchen eller spelarsidan ändrades.');
      update();
      return;
    }
    const returned = !state.visible;
    state.visible = true;
    if (returned) {
      write('Rådgivning återupptagen för samma match.');
      update();
    }
    const submitted = state.submission;
    if (submitted && marker.requestId > submitted.requestId) {
      if (state.structuredSession && submitted.token && !(marker.choiceErrorAt >= submitted.logThrough)) state.accepted.push(submitted.token);
      state.submission = undefined;
    }
    if (marker.unavailable === 'ended') {
      if (state.running && state.structuredSession && state.accepted.length && Number.isFinite(marker.outcome)) {
        const record = { session: state.structuredSession, room: state.playback.room, side: state.playback.side,
          outcome: marker.outcome, accepted: state.accepted };
        void saveMatch?.(record).catch(error => { if (session === state) write(error.message); });
      }
      state.running = false;
      retire();
      write(message);
      update();
    }
    if (state.running && state.autoplay && decisionKey(marker) && !marker.autoplayEligible) {
      state.running = false;
      retire();
      write('Automatspel pausat. Matchen måste vara orankad.');
    }
    if (!state.running) {
      update();
      return;
    }
    if (submitted && marker.requestId === submitted.requestId && (marker.choiceErrorAt >= submitted.logThrough ||
        (state.structuredSession && decisionKey(marker)))) {
      state.submission = undefined;
      state.running = false;
      retire();
      write('Showdown avvisade valet. Automatspel pausat.\n' + submitted.advice);
      update();
      return;
    }
    const key = decisionKey(marker);
    if (state.key !== key) {
      retire();
      state.key = key;
      state.blocked = undefined;

      const waiting = state.submission && ['choice', 'request', 'catchup'].includes(marker.unavailable);
      write(key ? 'Nytt beslut.' : waiting ?
        'Valet lämnat. Väntar på att Showdown går vidare.\n' + state.submission.advice : message);
      update();
    }
    if (!key) return;
    if (state.current) {
      try {
        await state.current.verify();
      } catch {
        if (session === state && state.key === key && state.current) {
          retire();
          write('Beslutet ändrades. Väntar på nästa verifierade begäran.');
          update();
        }
      }
      if (session !== state || state.key !== key || !state.running || !state.retry) return;
    }
    if (state.pending) return;
    if (state.retry && Date.now() < state.retry.at) return;
    if (marker.requestId > state.sentThrough && state.blocked !== key) void solve(state, marker, key);
  }

  return {
    get running() { return isRunning(); },
    get playback() { return isRunning() && session.autoplay ? session.playback : null; },
    owns(tabId) { return session?.tabId === tabId; },
    start(marker, team, autoplay = false, structured = false) {
      if (autoplay ? !autoplayReady(marker) || (isRunning() && session.autoplay) : !decisionKey(marker) || isRunning()) return;
      const scope = matchKey(marker);
      retire();
      if (session?.scope !== scope) session = { scope, tabId: marker.tabId, sentThrough: -1 };
      session.running = true;
      session.visible = true;
      session.key = decisionKey(marker);
      session.blocked = undefined;
      session.team = team;
      if (session.autoplay !== autoplay) session.sentThrough = session.playedThrough ?? -1;
      session.autoplay = autoplay;
      session.structuredSession = autoplay && structured ? crypto.randomUUID() : undefined;
      session.accepted = [];
      session.playback = { tabId: marker.tabId, documentId: marker.documentId, room: marker.room, side: marker.side,
        ...(session.structuredSession ? { structured: true } : {}) };
      write(autoplay ? 'Automatspel aktivt.' : 'Rådgivning aktiv. Väntar på ett verifierat beslut.');
      update();
      void observe(marker, '');
    },
    observe,
    pause(message) {
      if (!isRunning()) return;
      session.running = false;
      session.submission = undefined;
      retire();
      if (message) write(message);
      update();
    },
    suspend() {
      retire();
      if (session) session.visible = false;
      update();
    },
    clear() {
      retire();
      session = undefined;
      update();
    },
  };
}
