import { Teams } from '../../champions-coach/node_modules/pokemon-showdown/dist/sim/teams.js';
import { applyStep, start } from '../coach';
import { officialCapture, officialFormatId } from '../extension/protocol.mjs';
import { fixturesModel, snapshot } from './fixtures';

export function unmatchedDamageFixture() {
  const model = { ...fixturesModel, source: { tab: officialCapture, capture: officialCapture,
    room: 'battle-' + officialFormatId + '-123' } };
  const battle = start(model.own, model.hypotheses[0]!.opponent, model.side, [1, 2, 3, 4]);
  const team = Teams.pack(battle.p1.team);
  battle.showOpenTeamSheets();
  applyStep(battle, { p1: 'team 1234', p2: 'team 1234' });
  applyStep(battle, { p1: 'default', p2: 'default' });
  const first = snapshot(battle, model, 3).observation;
  const index = first.lines.findIndex(line => line.startsWith('|-damage|') && !line.includes('0 fnt'));
  if (index < 0) throw new Error('The synthetic opening did not produce damage');
  const damage = first.lines[index]!.split('|');
  damage[3] = damage[3] === '1/100' ? '99/100' : '1/100';
  const capture = (requestId: number) => {
    const observation = snapshot(battle, model, requestId).observation;
    observation.lines[index] = damage.join('|');
    return observation;
  };
  return { battle, team, capture };
}

if (import.meta.main) {
  const { battle, team, capture } = unmatchedDamageFixture();
  const choice = Bun.argv[2];
  if (choice) {
    applyStep(battle, { p1: choice, ...(battle.p2.requestState ? { p2: 'default' } : {}) });
  }
  console.log(JSON.stringify({ team, observation: capture(choice ? 4 : 3) }));
}
