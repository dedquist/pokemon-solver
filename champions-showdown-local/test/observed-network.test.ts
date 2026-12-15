import { expect,test } from 'bun:test';
import { applyStep, start } from '../coach';
import { unmatchedDamageFixture } from './observed-network-fixture';
import { officialCapture, officialFormatId, origin } from '../extension/protocol.mjs';
import { requestTrainingAdvice } from '../extension/transport.mjs';
import { fixturesModel, snapshot } from './fixtures';

test.skipIf(!Bun.env.CHAMPIONS_STRUCTURED_RUN)('real league scorer recovers from unmatched damage over loopback with an opponent sheet', async () => {
  const proc = Bun.spawn([Bun.argv[0]!, 'run','server.ts','--official-training','--port','0'], {stdout:'pipe'});
  try {
    const reader = proc.stdout.getReader();
    const local = new TextDecoder().decode((await reader.read()).value).match(/http:\/\/127\.0\.0\.1:\d+/)![0];
    reader.releaseLock();
    const transport = (url: string, init?: RequestInit) => fetch(url.replace(origin,local),init);
    let originalLeads: string[] | undefined;
    for (const offset of [0, 1]) {
      const own = fixturesModel.own.slice(offset).concat(fixturesModel.own.slice(0, offset));
      const model = { ...fixturesModel, own, source: { tab: officialCapture, capture: officialCapture,
        room: 'battle-' + officialFormatId + '-' + (201 + offset) } };
      const preview = start(own, model.hypotheses[0]!.opponent, model.side, [1, 2, 3, 4]);
      preview.showOpenTeamSheets();
      const result = await requestTrainingAdvice(snapshot(preview, model, 1).observation, true, transport,
        undefined, [], { observedOnly: true, neural: true });
      expect(result).toMatchObject({ status: 'complete', phase: 'teampreview', observedPolicy: true,
        ownTeamSource: 'showdown-request' });
      expect(result.recommendation.leads).toHaveLength(2);
      if (originalLeads) expect(result.recommendation.leads).toEqual(originalLeads);
      originalLeads = result.recommendation.leads;
      applyStep(preview, { p1: result.recommendation.protocol, p2: 'team 1234' });
      const continued = await requestTrainingAdvice(snapshot(preview, model, 2).observation, true, transport,
        undefined, [], { structuredSession: crypto.randomUUID(), neural: true });
      expect(continued).toMatchObject({ status: 'complete', phase: 'move', ownTeamSource: 'showdown-request' });
      expect(preview.p1.choose(continued.recommendation.protocol)).toBe(true);
    }
    const { battle, team, capture } = unmatchedDamageFixture();
    const obs = capture(3);
    const session = crypto.randomUUID();
    const report = await requestTrainingAdvice(obs,true,transport,team,[],{structuredSession:session, neural:true});
    expect(report).toMatchObject({status:'complete',structuredPolicy:true,observedPolicy:true,hypothesisSource:'open-team-sheet'});
    expect(report.trainingToken).toBeUndefined();
    expect(battle.p1.choose(report.recommendation.protocol)).toBe(true);
    expect(battle.p1.isChoiceDone()).toBe(true);
    battle.p1.clearChoice();
    const ordinary = await requestTrainingAdvice(obs,true,transport,team,[],{neural:true});
    expect(ordinary).toMatchObject({status:'complete',structuredPolicy:true,observedPolicy:true});
    expect(battle.p1.choose(ordinary.recommendation.protocol)).toBe(true);
    battle.p1.clearChoice();
    const step: { p1: string; p2?: string } = { p1: report.recommendation.protocol };
    if (battle.p2.requestState) step.p2 = 'default';
    applyStep(battle, step);
    expect(battle.p1.requestState).toBeTruthy();
    const next = capture(4);
    const later = await requestTrainingAdvice(next,true,transport,team,[],{structuredSession:session,neural:true});
    expect(later).toMatchObject({ status: 'complete', observedPolicy: true, cutoff: { requestId: 4 } });
    expect(battle.p1.choose(later.recommendation.protocol)).toBe(true);
    expect(battle.p1.isChoiceDone()).toBe(true);
  } finally { proc.kill(); await proc.exited; }
},40000);
