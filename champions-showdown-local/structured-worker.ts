import { eliteEncoder } from '../champions-coach/src/elite-observation';
import type { SmogonSet } from '../champions-coach/src/smogon-priors';
import { recommend, restoreCheckpoint, saveCheckpoint, type Model, type PortableCheckpoint } from './coach';
import { observedPolicy } from './observed-policy';
import { readObservation } from './extension/protocol.mjs';
import { neutralChoices } from './neural-advice';
import { structuredPreviewRows } from './structured-preview';

export type Job = { model: Model; observation: unknown; expected: Parameters<typeof recommend>[2]; priors: SmogonSet[];
  observedSpecies?: string[]; observedOnly?: boolean; cached?: PortableCheckpoint };
const worker = self as unknown as { onmessage: (event: MessageEvent<Job>) => void; postMessage: (data: unknown) => void };
const id = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');

worker.onmessage = ({ data: { model, observation, expected, priors, observedSpecies, observedOnly, cached } }) => {
  try {
    const observed = new Set(observedSpecies);
    const adjusted = new Map<string, Parameters<typeof eliteEncoder>[0][number]>();
    for (const hypothesis of model.hypotheses) {
      for (const set of hypothesis.opponent) {
        if (!observed.has(id(set.species))) continue;
        const key = JSON.stringify(set);
        const previous = adjusted.get(key);
        if (previous) previous.weight += hypothesis.weight;
        else adjusted.set(key, { ...set, ability: set.ability ?? '', item: set.item ?? '',
          nature: set.nature ?? '', weight: hypothesis.weight });
      }
    }
    const encode = eliteEncoder([...priors.filter(set => !observed.has(id(set.species))), ...adjusted.values()]);
    const state = readObservation(observation, expected);
    if (observedOnly) {
      worker.postMessage(observedPolicy(model, state, encode) ?? { failure: { status: 'incomplete', cutoff: state.cutoff, reason: 'Väntar på en komplett egen begäran och verifierbara mål.' } });
      return;
    }
    const checkpoint = restoreCheckpoint(model, cached);
    let prepared;
    const failure = recommend(model, observation, expected, checkpoint, {
      reconstructionMs: 5_000, allowPartialReconstruction: true,
      prepare(candidates) {
        const choices = candidates.map(({ battle }) =>
          new Map(neutralChoices(battle, model.side).map(choice => [choice.protocol, choice])));
        const legal = [...choices[0]!.values()].filter(choice => choice.protocol &&
          choices.every(menu => menu.has(choice.protocol)));
        const protocols = legal.map(choice => choice.protocol);
        if (!protocols.length) return;
        const phase = candidates[0]!.battle[model.side].requestState;
        prepared = { phase, choices: legal, compatible: candidates.length, rows: phase === 'teampreview'
          ? candidates.flatMap(({ battle, hypothesis }) => structuredPreviewRows(battle, model.side, protocols, encode, hypothesis.weight))
          : candidates.map(({ battle, hypothesis }) => ({ position: encode(battle, model.side, protocols), weight: hypothesis.weight })) };
      },
    });
    worker.postMessage(prepared ? { ...prepared, cutoff: failure.cutoff, checkpoint: saveCheckpoint(checkpoint) } : observedPolicy(model, state, encode) ?? { failure });
  } catch (error) {
    worker.postMessage({ failure: { status: 'unmatched', reason: error instanceof Error ? error.message : String(error) } });
  }
};
