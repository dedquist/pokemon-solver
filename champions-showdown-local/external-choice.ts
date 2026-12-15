import { eliteEncoder, externalBcInput } from '../champions-coach/src/elite-observation';
import type { Scorer } from '../champions-coach/tools/elite-league';
import type { Position } from '../champions-coach/tools/elite-match-worker';
import { start } from './coach';
import { ownRequest, readObservation } from './extension/protocol.mjs';
import { observedPolicy } from './observed-policy';
import type { Job } from './structured-worker';

export async function externalChoice(job: Job, scorer: Scorer, engine: 'openvgc' | 'nolelle', signal: AbortSignal) {
  const state = readObservation(job.observation, job.expected);
  const request = state.request;
  const wait = (reason: string) => ({ status: 'incomplete', reason, cutoff: state.cutoff });
  const encode = eliteEncoder([]);
  let bc: ReturnType<typeof externalBcInput> | undefined;
  const result = observedPolicy(job.model, state, (battle, side, protocols) => {
    if (engine === 'nolelle') bc = externalBcInput(battle, side, [...protocols]);
    return encode(battle, side, protocols);
  });
  if (!request || !result) return wait('Väntar på en komplett egen begäran och verifierbara mål.');
  let protocol: string;
  if (engine === 'nolelle') {
    const logits = await scorer.score({ bc } as unknown as Position);
    if (logits.length !== result.choices.length || logits.some(value => !Number.isFinite(value))) throw new Error('Invalid BC scores');
    protocol = result.choices[logits.indexOf(Math.max(...logits))]!.protocol;
  } else {
    const uid = crypto.randomUUID();
    const log = state.events;
    const live = { ...request, teamPreview: request.mode === 'teampreview' };
    let preview;
    let continuation = log;
    if (!live.teamPreview) {
      const { own, side } = job.model;
      const battle = start(own, own, side, [1, 2, 3, 4]);
      const initial = ownRequest(battle[side].activeRequest, side);
      const roster = initial.side.pokemon;
      const order = request.side.pokemon.map(mon => {
        const species = battle.dex.species.get(mon.details.split(',')[0]);
        const index = roster.findIndex(candidate => candidate.details.split(',')[0] === species.name ||
          candidate.details.split(',')[0] === species.baseSpecies);
        if (index >= 0) roster[index]!.ident = mon.ident;
        return index + 1;
      });
      if (new Set(order).size !== 4 || order.includes(0)) return wait('openVGCengine kunde inte koppla begäran till lagvalet.');
      const startIndex = log.indexOf('|start');
      if (startIndex < 0) return wait('openVGCengine väntar på matchens synliga öppning.');
      continuation = log.slice(startIndex);
      preview = { uid, side, log: log.slice(0, startIndex), request: { ...initial, teamPreview: true },
        forced: 'team ' + order.join('') };
    }
    const logits = await scorer.score({ openvgc: { uid, side: state.side, log: continuation, request: live }, preview } as unknown as Position);
    protocol = String.fromCharCode(...logits);
  }
  signal.throwIfAborted();
  const choice = result.choices.find(row => row.protocol === protocol);
  if (!choice) return wait('Den valda modellen kunde inte lämna ett val som stämmer med Showdowns aktuella begäran.');
  return { status: 'complete', phase: result.phase, cutoff: result.cutoff, structuredPolicy: true, observedPolicy: true,
    recommendation: { ...choice, label: choice.id } };
}
