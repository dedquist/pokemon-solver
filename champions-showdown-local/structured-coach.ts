import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Scorer } from '../champions-coach/tools/elite-league';
import type { Position } from '../champions-coach/tools/elite-match-worker';
import { eliteSchema } from '../champions-coach/src/elite-observation';
import type { PortableCheckpoint } from './coach';
import { pathToFileURL } from 'node:url';
import { externalChoice } from './external-choice';
import type { PolicyModel } from './model-catalog';
import type { Job } from './structured-worker';

type Cutoff = { requestId: number; turn: number; through: number };
type Prepared = { observedPolicy?: boolean; phase: string; compatible?: number; cutoff: Cutoff; choices: { id: string; protocol: string }[];
  rows: { weight: number; position: Position }[]; checkpoint?: PortableCheckpoint };
type Decision = { cutoff: Cutoff; position: Position; selected: number };
type Match = { generation?: number; expires: number; decisions: Map<string, Decision>; checkpoint?: PortableCheckpoint; model?: Job['model'] };
const ttl = 3 * 60 * 60 * 1000;

export function chooseStructured(logits: number[][], weights: number[]): number {
  if (!logits.length || !logits[0]?.length || logits.length !== weights.length ||
      logits.some(row => row.length !== logits[0]!.length || row.some(value => !Number.isFinite(value))) ||
      weights.some(weight => !Number.isFinite(weight) || weight <= 0)) throw new Error('Invalid policy scores');
  const scores = logits[0]!.map(() => 0);
  logits.forEach((row, i) => {
    const peak = Math.max(...row);
    const exp = row.map(value => Math.exp(value - peak));
    const sum = exp.reduce((a, b) => a + b, 0);
    exp.forEach((value, j) => { scores[j]! += weights[i]! * value / sum; });
  });
  return scores.indexOf(Math.max(...scores));
}

function prepare(job: Job, signal: AbortSignal) {
  return new Promise<Prepared | { failure: { status: string; reason?: string; cutoff?: Cutoff } }>((resolve, reject) => {
    signal.throwIfAborted();
    const worker = new Worker(new URL('./structured-worker.ts', import.meta.url).href);
    const clean = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', abort);
      worker.terminate();
    };
    const abort = () => { clean(); reject(new Error('Match analysis cancelled')); };
    const timer = setTimeout(() => {
      clean();
      reject(new Error('Reconstruction timed out'));
    }, 16_000);
    signal.addEventListener('abort', abort, { once: true });
    worker.onmessage = ({ data }) => { clean(); resolve(data); };
    worker.onerror = abort;
    worker.postMessage(job);
  });
}

export function structuredCoach(run: string, python: string) {
  const matches = new Map<string, Match>();
  const scorers = new Map<string, { scorer: Scorer; key: string; users: number }>();
  let active = 0;
  const collect = (body: { session?: string; room?: string; side?: string; accepted?: string[]; outcome?: number }) => {
    const key = JSON.stringify([body.session, body.room, body.side]);
    const match = matches.get(key);
    if (!match || match.expires < Date.now() ||
        (body.outcome !== 0 && body.outcome !== 0.5 && body.outcome !== 1) ||
        !Array.isArray(body.accepted) || !body.accepted.length || body.accepted.length > 150) return false;
    const accepted = [...new Set(body.accepted)];
    const decisions = accepted.map(token => match.decisions.get(token));
    if (decisions.some(row => !row) || new Set(decisions.map(row => row!.cutoff.requestId)).size !== decisions.length) return false;
    const directory = join(run, 'priority-matches');
    mkdirSync(directory, { recursive: true });
    const output = join(directory, crypto.randomUUID() + '.json');
    writeFileSync(output + '.partial', JSON.stringify({ schema: eliteSchema, generation: match.generation, rows:
      decisions.map(row => ({ ...row!.position, selected: row!.selected, y: body.outcome })) }) + '\n', { flag: 'wx' });
    renameSync(output + '.partial', output);
    matches.delete(key);
    return true;
  };
  return {
    collect,
    async close() { await Promise.all([...scorers.values()].map(({ scorer }) => scorer.close())); },
    advise(job: Job, source: Record<string, string>, session: unknown, signal: AbortSignal, policy: PolicyModel, record = true) {
      if (typeof session !== 'string' || !/^[0-9a-f-]{36}$/.test(session)) throw new Error('A match session is required');
      if (active >= 4) return new Response(null, { status: 503 });
      const now = Date.now();
      for (const [key, match] of matches) if (match.expires <= now) matches.delete(key);
      const key = JSON.stringify([session, job.model.source.room, job.model.side]);
      const match = matches.get(key) ?? { expires: now + ttl, decisions: new Map<string, Decision>() };
      if (!matches.has(key) && matches.size >= 24) return new Response(null, { status: 503 });
      const revision = JSON.stringify([policy.path, policy.stamp]);
      let engine = scorers.get(policy.id);
      if (engine?.key !== revision) {
        if (engine?.users) return new Response(null, { status: 503 });
        void engine?.scorer.close().catch(() => {});
        engine = { key: revision, users: 0, scorer: new Scorer(python, policy.path, 'cpu', '1',
          policy.script ? pathToFileURL(policy.script).href : undefined) };
        scorers.set(policy.id, engine);
      }
      const inference = engine.scorer;
      engine.users++;
      matches.set(key, match);
      match.expires = now + ttl;
      active++;
      const abort = new AbortController();
      const cancel = () => abort.abort();
      signal.addEventListener('abort', cancel, { once: true });
      if (signal.aborted) cancel();
      const encoder = new TextEncoder();
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          const write = (value: object) => { if (!abort.signal.aborted) controller.enqueue(encoder.encode(JSON.stringify(value) + '\n')); };
          write({ type: 'status', status: { stage: 'reconstructing' } });
          const pulse = setInterval(() => write({ type: 'working' }), 4_000);
          void (async () => {
            try {
              if (policy.external) {
                const report = await externalChoice(job, inference, policy.external, abort.signal);
                write({ type: 'done', report: { ...source, ...report, policyLabel: policy.label, neuralGeneration: policy.generation } });
                return;
              }
              const result = await prepare({ ...job, cached: match.model === job.model ? match.checkpoint : undefined }, abort.signal)
                .catch(error => {
                  if (abort.signal.aborted || job.observedOnly || error.message !== 'Reconstruction timed out') throw error;
                  return prepare({ ...job, observedOnly: true }, abort.signal);
                });
              if ('failure' in result) {
                write({ type: 'done', report: { ...source, ...result.failure } });
                return;
              }
              write({ type: 'status', status: { stage: 'ranking', depth: 0 } });
              const logits = await Promise.all(result.rows.map(row => inference.score(row.position)));
              abort.signal.throwIfAborted();
              const selected = chooseStructured(logits, result.rows.map(row => row.weight));
              const token = crypto.randomUUID();
              if (match.decisions.size >= 300) match.decisions.delete(match.decisions.keys().next().value!);
              const collectable = record && policy.id === 'league' && !result.observedPolicy &&
                (match.generation === undefined || match.generation === policy.generation);
              if (collectable) match.generation = policy.generation;
              if (collectable) match.decisions.set(token, { cutoff: result.cutoff, position: result.rows[0]!.position, selected });
              if (result.checkpoint && (match.model !== job.model || !match.checkpoint ||
                  match.checkpoint.requestId < result.checkpoint.requestId)) {
                match.model = job.model;
                match.checkpoint = result.checkpoint;
              }
              const recommendation = result.choices[selected]!;
              const names = recommendation.protocol.startsWith('team ')
                ? [...recommendation.protocol.slice(5)].map(digit => job.model.own[Number(digit) - 1]!.species) : null;
              write({ type: 'done', report: { ...source, status: 'complete', phase: result.phase,
                cutoff: result.cutoff, compatible: result.compatible ?? 1,
                recommendation: { ...recommendation, label: recommendation.id,
                  ...(names ? { leads: names.slice(0, 2), reserves: names.slice(2) } : {}) },
                neuralGeneration: policy.generation, policyLabel: policy.label, structuredPolicy: true, observedPolicy: result.observedPolicy, trainingToken: collectable ? token : undefined } });
            } catch {
              if (scorers.get(policy.id) === engine) scorers.delete(policy.id);
              void inference.close().catch(() => {});
              write({ type: 'error', error: policy.label + ' kunde inte ranka matchläget.' });
            } finally {
              clearInterval(pulse);
              signal.removeEventListener('abort', cancel);
              engine.users--;
              active--;
              try { controller.close(); } catch { /* The client disconnected. */ }
            }
          })();
        },
        cancel,
      });
      return new Response(body, { headers: { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-store' } });
    },
  };
}
