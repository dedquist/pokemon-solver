import { expect, test } from 'bun:test';
import { backgroundTraining } from '../training-stream';
import { decisionKey, requestTrainingAdvice } from '../extension/transport.mjs';
import { officialCapture } from '../extension/protocol.mjs';
import { trainingSession, trainingStatusText } from '../extension/training-session.mjs';
import { threeFixtures } from './fixtures';
import { modelBattle } from '../coach';
import { valueEncoder, valueSchema } from '../../champions-coach/src/value-net';

const { models, frames } = threeFixtures();
const frame = frames[1]!;
const source = { room: 'battle-gen9championsvgc2026regmd-123', tab: officialCapture, capture: officialCapture };
const observation = { ...frame.observation, source, own: { ...frame.observation.own, source } };
const expected = { ...frame.expected, ...source };

test('stream supplies an early legal advice and then finishes reconstruction after a soft budget expires', async () => {
  const seedless = { ...models[1]!, source, hypotheses: models[1]!.hypotheses.slice(0, 1)
    .map(({ history, seed, ...remaining }) => remaining) };
  const messages: string[] = [];
  let interim: unknown;
  const controller = new AbortController();
  const final = await requestTrainingAdvice(observation, true, async (_url, init) => {
    expect(new Headers(init.headers).get('Accept')).toBe('application/x-ndjson');
    return backgroundTraining({ model: seedless, observation, expected, adjustDamage: false, firstPassMs: 0 }, {}, controller.signal);
  }, undefined, undefined, {
    activity: () => messages.push('activity'),
    progress: report => { interim = report; messages.push('progress'); },
  });
  expect(interim).toMatchObject({ status: 'preliminary', phase: 'move', cutoff: observation.cutoff });
  expect(messages).toContain('progress');
  expect(final).toMatchObject({ status: 'complete', phase: 'move', cutoff: observation.cutoff });
  expect(final.recommendation.protocol).toMatch(/move /);
}, 20_000);

test('status shows real depth, an ETA, a separate budget, and a delayed connection', () => {
  const active = { since: 0, updated: 5000, lastContact: 5000,
    status: { stage: 'simulating', depth: 1, completed: 20, total: 40, etaMs: 5000 } };
  expect(trainingStatusText(active, 6000)).toEqual({ title: 'Simulerar dragpar',
    detail: 'Djup 1 · 20 av 40 simuleringar · Ca 4 s till sökpasset är klart · 6 s har gått' });
  expect(trainingStatusText(active, 10_000).detail).toContain('Svarstid beräknas');
  expect(trainingStatusText(active, 13_000).title).toBe('Väntar på svar från motorn');
  const weighing = { ...active, status: { stage: 'weighing', attempts: 43, budgetRemainingMs: 5000 } };
  expect(trainingStatusText(weighing, 6000).detail).toContain('43 prövade grenar · Tidsgräns om ca 4 s');
});

test('experimental worker streams an abstention and never falls back to a preliminary move', async () => {
  const model = { ...models[1]!, source };
  const features = valueEncoder([])(modelBattle(model, model.hypotheses[0]!), 'p1');
  const neural = { generation: 1, priors: [], value: { schema: valueSchema,
    hidden: [Array<number>(features.length + 1).fill(0)], output: [0, 0] } };
  const controller = new AbortController();
  const updates: unknown[] = [];
  const final = await requestTrainingAdvice(observation, true, async () =>
    backgroundTraining({ model, observation, expected, adjustDamage: false, neural,
      probability: true, probabilityBudgetMs: 65 }, {}, controller.signal),
    undefined, undefined, { neural: true, progress: report => updates.push(report) });
  expect(updates.length).toBeGreaterThan(0);
  expect(final).toMatchObject({ status: 'incomplete', cutoff: observation.cutoff, analysisOnly: true });
  expect(final.recommendation).toBeUndefined();
});

test('a certified experimental result is a read-only analysis even on the wire', async () => {
  const model = { ...models[2]!, source };
  const frame = frames[2]!;
  const outgoing = { ...frame.observation, source, own: { ...frame.observation.own, source } };
  const cutoff = { ...frame.expected, ...source };
  const features = valueEncoder([])(modelBattle(model, model.hypotheses[0]!), 'p1');
  const neural = { generation: 1, priors: [], value: { schema: valueSchema,
    hidden: [Array<number>(features.length + 1).fill(0)], output: [0, 0] } };
  const signal = new AbortController().signal;
  const statuses: unknown[] = [];
  const final = await requestTrainingAdvice(outgoing, true, async () =>
    backgroundTraining({ model, observation: outgoing, expected: cutoff, adjustDamage: false, neural,
      probability: true, probabilityBudgetMs: 15_000 }, {}, signal),
    undefined, undefined, { neural: true, finalOnly: true, status: status => statuses.push(status) });
  expect(statuses).toContainEqual(expect.objectContaining({ stage: 'reconstructing' }));
  expect(statuses).toContainEqual(expect.objectContaining({ stage: 'weighing', attempts: 0 }));
  expect(final).toMatchObject({ status: 'analysis', analysisOnly: true, phase: 'switch', cutoff: frame.observation.cutoff });
  expect(final.probability.certified.protocol).toBe(final.recommendation.protocol);
  expect(modelBattle(model, model.hypotheses[0]!).choose('p1', final.recommendation.protocol)).toBe(true);
  statuses.length = 0;
  const ordinary = await requestTrainingAdvice(outgoing, true, async () =>
    backgroundTraining({ model, observation: outgoing, expected: cutoff, adjustDamage: false, neural }, {}, signal),
    undefined, undefined, { neural: true, finalOnly: true, status: status => statuses.push(status) });
  expect(statuses).toContainEqual(expect.objectContaining({ stage: 'simulating', depth: 1, completed: 0,
    total: expect.any(Number) }));
  expect(ordinary.status).toBe('complete');
}, 20_000);

test('a late final result cannot overwrite the next decision after an early result', async () => {
  const marker = { room: source.room, side: 'p1', tabId: 7, documentId: 'fixture', turn: 1, requestId: 2, phase: 'move' };
  type Callback = { activity: () => void; status: (status: { stage: string }) => void; progress: (report: unknown) => Promise<void> };
  const reports = new Map<number, { signal: AbortSignal; updates: Callback; finish: (report: unknown) => void }>();
  const seen: string[] = [];
  let activeStage: string | undefined;
  let selected = marker;
  const session = trainingSession({
    read: async () => ({ key: decisionKey(selected), input: { ...observation, own: { request: { mode: 'move' } } },
      verify: async () => {} }),
    requestAdvice: (_capture, _team, signal, authorize, updates) => {
      if (!authorize()) return null;
      const requestId = selected.requestId;
      return new Promise(resolve => reports.set(requestId, { signal, updates, finish: resolve }));
    },
    write: (report, textOnly = false) => {
      const text = typeof report === 'string' ? report : report.recommendation.label;
      if (!textOnly) seen.push(text);
      return text;
    },
    render: ({ analysis }) => { activeStage = analysis?.status.stage; },
  });
  const report = (requestId: number, label: string) => ({ status: 'complete', phase: 'move', cutoff: { requestId, turn: 1 },
    recommendation: { protocol: 'move 2, move 4', label } });
  session.start(marker, '');
  await Bun.sleep(0);
  const previous = reports.get(2)!;
  previous.updates.status({ stage: 'simulating' });
  expect(activeStage).toBe('simulating');
  await previous.updates.progress(report(2, 'Tidigt råd'));
  expect(seen).toContain('Tidigt råd');
  selected = { ...marker, requestId: 3 };
  await session.observe(selected, '');
  expect(previous.signal.aborted).toBe(true);
  previous.updates.status({ stage: 'weighing' });
  expect(activeStage).not.toBe('weighing');
  previous.finish(report(2, 'För sent'));
  await Bun.sleep(0);
  reports.get(3)!.finish(report(3, 'Aktuellt råd'));
  await Bun.sleep(0);
  expect(seen).not.toContain('För sent');
  expect(seen.at(-1)).toBe('Aktuellt råd');
  expect(activeStage).toBeUndefined();
  session.clear();
});

test('disconnecting closes the progress stream immediately', async () => {
  const abort = new AbortController();
  const response = backgroundTraining({ model: { ...models[1]!, source }, observation, expected,
    adjustDamage: false, firstPassMs: 0 }, {}, abort.signal);
  const reader = response.body!.getReader();
  const started = await reader.read();
  expect(new TextDecoder().decode(started.value)).toContain('"working"');
  abort.abort();
  expect((await reader.read()).done).toBe(true);
});

test('automatic play only submits a final simulated decision and drops replaced responses', async () => {
  const marker = { room: source.room, side: 'p1', tabId: 7, documentId: 'fixture', turn: 1,
    requestId: 2, phase: 'move', autoplayEligible: true };
  const jobs = new Map<number, { progress: (report: unknown) => Promise<void>; finish: (report: unknown) => void }>();
  const commands: string[] = [];
  let selected = marker;
  const session = trainingSession({
    read: async () => {
      const key = decisionKey(selected);
      return { key, input: { ...observation, own: { request: { mode: 'move' } } }, verify: async () => {},
        submit: async (protocol: string, authorized: () => boolean) => {
          if (!authorized() || key !== decisionKey(selected)) return false;
          commands.push(protocol);
          return true;
        } };
    },
    requestAdvice: (_capture, _team, _signal, authorize, updates) => {
      if (!authorize()) return null;
      const id = selected.requestId;
      return new Promise(resolve => jobs.set(id, { progress: updates.progress, finish: resolve }));
    },
    write: () => '',
    render: () => {},
  });
  const result = (requestId: number, status: string) => ({ status, phase: 'move', cutoff: { requestId, turn: 1 },
    recommendation: { protocol: 'move 2, move 4' } });
  session.start({ ...marker, unavailable: 'ots' }, '', true);
  expect(session.running).toBe(true);
  expect(jobs.size).toBe(0);
  await session.observe(marker, '');
  await Bun.sleep(0);
  await jobs.get(2)!.progress(result(2, 'complete'));
  expect(commands).toEqual([]);

  selected = { ...marker, requestId: 3 };
  await session.observe(selected, '');
  jobs.get(2)!.finish(result(2, 'complete'));
  await Bun.sleep(0);
  const next = jobs.get(3)!;
  await next.progress(result(3, 'preliminary'));
  next.finish(result(3, 'preliminary'));
  await Bun.sleep(0);
  expect(commands).toEqual([]);

  selected = { ...marker, requestId: 4 };
  await session.observe(selected, '');
  await Bun.sleep(0);
  jobs.get(4)!.finish({ ...result(4, 'complete'), analysisOnly: true });
  await Bun.sleep(0);
  expect(commands).toEqual([]);

  selected = { ...marker, requestId: 5 };
  await session.observe(selected, '');
  await Bun.sleep(0);
  jobs.get(5)!.finish(result(5, 'complete'));
  await Bun.sleep(0);
  await session.observe(selected, '');
  expect(commands).toEqual(['move 2, move 4']);
  session.clear();
});

test('structured autoplay keeps independent matches and archives only choices followed by a new request', async () => {
  const saved: { room: string; accepted: string[]; outcome: number; session: string }[] = [];
  const subjects = [7, 8].map(tabId => {
    let marker = { room: 'battle-fixture-' + tabId, side: 'p1', tabId, documentId: 'fixture-' + tabId,
      turn: 1, requestId: 2, phase: 'move', autoplayEligible: true };
    const session = trainingSession({
      read: async () => ({ key: decisionKey(marker), input: { ...observation, own: { request: { mode: 'move' } } },
        verify: async () => {}, submit: async () => ({ logThrough: 90 }) }),
      requestAdvice: async (_capture, _team, _signal, authorize, updates) => {
        if (!authorize()) return null;
        expect(updates.structuredSession).toMatch(/^[a-f0-9-]{36}$/);
        return { status: 'complete', phase: 'move', cutoff: { requestId: marker.requestId, turn: 1 },
          recommendation: { protocol: 'move 2, move 4' }, trainingToken: 'token-' + tabId + '-' + marker.requestId };
      },
      saveMatch: async record => { saved.push(record); },
      write: () => '', render: () => {},
    });
    session.start(marker, '', true, true);
    return { async advance() { marker = { ...marker, requestId: 3 }; await session.observe(marker, ''); },
      finish() { return session.observe({ ...marker, unavailable: 'ended', outcome: tabId === 7 ? 1 : 0 }, ''); },
      close() { session.clear(); } };
  });
  await Bun.sleep(0);
  await Promise.all(subjects.map(subject => subject.advance()));
  await Bun.sleep(0);
  await Promise.all(subjects.map(subject => subject.finish()));
  expect(saved.map(record => [record.room, record.outcome, record.accepted])).toEqual([
    ['battle-fixture-7', 1, ['token-7-2']], ['battle-fixture-8', 0, ['token-8-2']],
  ]);
  expect(new Set(saved.map(record => record.session)).size).toBe(2);
  subjects.forEach(subject => subject.close());
});
