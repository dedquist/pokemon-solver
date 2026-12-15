import { expect,test } from 'bun:test';
import { applyStep, modelBattle, start, type Scenario } from '../coach';
import { fixturesModel, snapshot, threeFixtures } from './fixtures';
import { officialCapture, officialFormatId, origin } from '../extension/protocol.mjs';
import { requestTrainingAdvice } from '../extension/transport.mjs';
import { Teams } from '../../champions-coach/node_modules/pokemon-showdown/dist/sim/teams.js';

test.skipIf(!Bun.env.CHAMPIONS_STRUCTURED_RUN)('each installed policy chooses legal preview, move and forced switch via the local API', async () => {
  const proc = Bun.spawn([Bun.argv[0]!, 'run','server.ts','--official-training','--port','0'], {stdout:'pipe'});
  try {
    const reader = proc.stdout.getReader();
    const local = new TextDecoder().decode((await reader.read()).value).match(/http:\/\/127\.0\.0\.1:\d+/)![0];
    reader.releaseLock();
    const transport = (url: string, init?: RequestInit) => fetch(url.replace(origin,local),init);
    const catalog = await (await transport(origin + '/models')).json();
    expect(catalog.map(row => row.id)).toEqual(expect.arrayContaining(['league', 'cts', 'openvgc', 'nolelle']));
    expect(catalog.find(row => row.id === 'cts').generation).toBeGreaterThanOrEqual(3092);
    const { models } = threeFixtures();
    if (catalog.some(row => row.id === 'value')) {
      const model = { ...fixturesModel, source: { tab: officialCapture, capture: officialCapture,
        room: 'battle-' + officialFormatId + '-609' } };
      const battle = start(model.own, model.hypotheses[0]!.opponent, model.side, [1,2,3,4]);
      const report = await requestTrainingAdvice(snapshot(battle, model, 1).observation, true, transport,
        Teams.pack(battle.p1.team), [], { policy: 'value', neural: true });
      expect(report).toMatchObject({ status: 'complete', phase: 'teampreview' });
      expect(battle.p1.choose(report.recommendation.protocol)).toBe(true);
    }
    for (const [index, policy] of ['league','cts','openvgc','nolelle'].entries()) {
      const source = {tab:officialCapture,capture:officialCapture,room:'battle-'+officialFormatId+'-'+(610+index)};
      const model = { ...fixturesModel, source };
      const battle = start(model.own,model.hypotheses[0]!.opponent,model.side,[1,2,3,4]);
      const team = Teams.pack(battle.p1.team);
      const advise = (truth: typeof battle, requestId: number) =>
        requestTrainingAdvice(snapshot(truth, model, requestId).observation,true,transport,team,[],{policy, neural:true});
      const preview = await advise(battle,1);
      expect(preview).toMatchObject({status:'complete',phase:'teampreview'});
      applyStep(battle,{p1:preview.recommendation.protocol,p2:'team 1234'});
      const move = await advise(battle,2);
      expect(move).toMatchObject({status:'complete',phase:'move'});
      expect(battle.p1.choose(move.recommendation.protocol)).toBe(true);
      const replacementModel = models[2]!;
      const replacement = modelBattle(replacementModel,replacementModel.hypotheses[0]! as Scenario);
      const switching = await advise(replacement,3);
      expect(switching).toMatchObject({status:'complete',phase:'switch'});
      expect(replacement.p1.choose(switching.recommendation.protocol)).toBe(true);
    }
  } finally { proc.kill(); await proc.exited; }
},90000);
