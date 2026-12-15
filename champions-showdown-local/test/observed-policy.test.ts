import { expect,test } from 'bun:test';
import { threeFixtures, fixturesModel, snapshot } from './fixtures';
import { readObservation, opponentSheetStatus, officialCapture } from '../extension/protocol.mjs';
import { eliteEncoder } from '../../champions-coach/src/elite-observation';
import { modelBattle, start, type Scenario } from '../coach';
import { observedPolicy } from '../observed-policy';

test('policy can rank move and replacement requests despite an unreproduced damage event', () => {
  const { models, frames } = threeFixtures();
  for (const i of [0,1,2]) {
    const frame = frames[i]!, model = models[i]!;
    const obs = structuredClone(frame.observation);
    const index = obs.lines.findIndex(x => x.startsWith('|turn|'));
    obs.lines.splice(Math.max(0,index), 0, i === 0 ? '' : '|-damage|p2a: Synthetic|37/100');
    const expected = { ...frame.expected, through: ++obs.cutoff.through };
    obs.own.through++;
    const state = readObservation(obs, expected);
    const result = observedPolicy(model, state, eliteEncoder([]));
    expect(result?.observedPolicy).toBe(true);
    expect(result!.rows[0]!.position.actions.length).toBe(result!.choices.length);
    const truth = modelBattle(model, model.hypotheses[0]! as Scenario);
    for (const choice of result!.choices) {
      expect(truth.p1.choose(choice.protocol)).toBe(true);
      expect(truth.p1.isChoiceDone()).toBe(true);
      truth.p1.clearChoice();
    }
    expect(() => readObservation(obs, { ...expected, requestId: expected.requestId + 1 })).toThrow();
  }
});

test('indicator follows the opponent sheet emitted by Showdown and ignores a prompt or own sheet', () => {
  const model = { ...fixturesModel, source: { ...fixturesModel.source, capture: officialCapture } };
  const b = start(model.own, model.hypotheses[0]!.opponent, model.side, [1,2,3,4]);
  const status = () => opponentSheetStatus(snapshot(b, model, 1).observation.lines, model.side);
  b.log.push('|uhtml|otsrequest|Prompt');
  expect(status()).toContain('ännu inte');
  b.showOpenTeamSheets();
  expect(status()).toContain('6 Pokémon');
  b.log = b.log.filter(line => !line.startsWith('|showteam|p2|'));
  expect(status()).toContain('ännu inte');
  expect(opponentSheetStatus(undefined)).toBe('');
});
