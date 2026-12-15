import { resolve } from 'node:path';
import { revision, recommend, type Model, type ObservationCheckpoint, type PortableCheckpoint } from './coach';
import { openLocalRoom } from './local-room';
import { version, officialCapture, officialFormatId, readObservation, wireObservation } from './extension/protocol.mjs';
import { importTrainingTeam, MissingOpponentHypotheses, opponentMoveEvidence, readOpponentSheet, teamFromRequest, teamFromSite, trainingCatalog, trainingModel } from './training-profile';
import { preliminaryMoves } from './preliminary';
import { flagValue, resolveServerArgs } from './server-settings';
import { damageHypotheses } from './damage-hypotheses';
import { logDecision } from './decision-log';
import { backgroundTraining } from './training-stream';
import { loadNeuralAdvice } from './neural-advice';
import { modelCatalog } from './model-catalog';
import { autoCoach } from './cts-auto';
import { structuredCoach } from './structured-coach';
import { loadObservedSets } from '../champions-coach/src/observed-sets';
import { loadSmogonPriors } from '../champions-coach/src/smogon-priors';

const hostname = '127.0.0.1';
const args = await resolveServerArgs(Bun.argv.slice(2));
if (!args) process.exit(0);
const inspectOnly = args.includes('--inspect-only');
const officialTraining = args.includes('--official-training');
const probabilityAnalysis = Bun.env.CHAMPIONS_PROBABILITY_ANALYSIS === '1';
const value = (flag: string) => flagValue(args, flag);
const modelPath = value('--model');
const teamPath = value('--team');
const catalogPath = value('--opponents');
const portValue = value('--port');
const port = portValue === undefined ? 48731 : Number(portValue);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error('Ogiltig lokal port');
if (inspectOnly ? modelPath || teamPath || catalogPath || officialTraining ||
    args.length !== (portValue === undefined ? 1 : 3) : (!modelPath && !officialTraining) ||
    ((teamPath || catalogPath) && (!officialTraining || modelPath))) {
  throw new Error('Usage: bun run server.ts --inspect-only | --official-training [--team team.txt] [--opponents catalog.json] | --model model.json [--official-training] [--capture observation.json] [--local-room]');
}
const model = modelPath ? await Bun.file(modelPath).json() as Model : null;
const own = teamPath ? importTrainingTeam(await Bun.file(teamPath).text()) : null;
const smogon = officialTraining && !model && (!catalogPath || Bun.env.CHAMPIONS_STRUCTURED_RUN) ? await loadSmogonPriors() : undefined;
const observed = officialTraining && !model && !catalogPath && !smogon ? await loadObservedSets() : undefined;
const catalog = officialTraining && !model ?
  trainingCatalog(catalogPath ? await Bun.file(catalogPath).json() : smogon, observed?.opponentSets) : null;
const catalogSource = catalogPath ? 'local-set-catalog' : smogon ?
  (smogon.dataSource.sourceFormat === smogon.dataSource.targetFormat ? 'smogon-marginals' : 'smogon-regmc-proxy') :
  observed ? 'pokepaste-frequencies' : 'bundled-assumptions';
const valueCheckpoint = Bun.file(new URL('../champions-coach/runs/value-league/checkpoint.json', import.meta.url));
let neuralAdvice: { stamp: number; result: ReturnType<typeof loadNeuralAdvice> } | undefined;
async function currentValueModel() {
  const stat = await valueCheckpoint.stat().catch(() => undefined);
  if (!stat) return;
  if (neuralAdvice?.stamp !== stat.mtimeMs) {
    neuralAdvice = { stamp: stat.mtimeMs, result: loadNeuralAdvice() };
  }
  return neuralAdvice.result.catch(() => undefined);
}
const structured = Bun.env.CHAMPIONS_STRUCTURED_RUN && officialTraining
  ? structuredCoach(Bun.env.CHAMPIONS_STRUCTURED_RUN, Bun.env.CHAMPIONS_STRUCTURED_PYTHON ?? 'python') : undefined;
type VerifiedTeams = {
  verifiedSiteTeam?: { room: string; side: Model['side']; preview: string; match: Exclude<ReturnType<typeof teamFromSite>, string | null> };
  requestTeam?: { roster: string; team: NonNullable<ReturnType<typeof teamFromRequest>> };
};
const availableModels = () => modelCatalog(Bun.env.CHAMPIONS_STRUCTURED_RUN, Bun.env.CHAMPIONS_MODEL_ROOT);
const automatic = Bun.env.CHAMPIONS_USE_PLAYER==='1' && officialTraining && !model && !teamPath && !catalogPath
  ? autoCoach(resolve(import.meta.dir,'../champions-coach/runs/elite-gpu/portable'),Bun.env.CHAMPIONS_STRUCTURED_PYTHON??'python')
  : structured && !model && !teamPath && !catalogPath
  ? autoCoach(Bun.env.CHAMPIONS_STRUCTURED_RUN!, Bun.env.CHAMPIONS_STRUCTURED_PYTHON ?? 'python') : undefined;
type MatchContext = { observedSession?: string; currentTrainingModel?: Model; adaptedTrainingModel?: Model; currentPreview?: string; currentTeam?: string;
  probabilityCheckpoint?: { model: Model; state: PortableCheckpoint }; checkpoint: ObservationCheckpoint };
const contexts = new Map<string, MatchContext>();
const verifiedTeams = new Map<string, VerifiedTeams>();
const checkpoint: ObservationCheckpoint = {};
const capturePath = value('--capture');
const saved = capturePath ? await Bun.file(capturePath).json() : null;
const capture = saved && model ? wireObservation(saved, { ...model.source, side: model.side, ...saved.cutoff,
  requestId: saved.own?.requestId }) : null;
const room = model && args.includes('--local-room') ? await openLocalRoom(model) : null;
const reply = (data: unknown, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
const officialRoom = new RegExp('^battle-' + officialFormatId + '-[0-9]+(?:-[a-z0-9]+pw)?$');

const server = Bun.serve({ hostname, port, maxRequestBodySize: 2 * 1024 * 1024, async fetch(request, running) {
  const url = new URL(request.url);
  if (url.hostname !== hostname || Number(url.port || 80) !== running.port) return new Response(null, { status: 403 });
  if (request.method === 'GET' && url.pathname === '/capture' && capture && url.searchParams.get('tab') === model?.source.tab) {
    const data = JSON.stringify(capture).replace(/</g, '\\u003c');
    return new Response('<!doctype html><html lang="sv"><meta charset="utf-8"><title>Lokal Showdown-inspelning</title>' +
      '<h1>Lokal Showdown-inspelning</h1><p>Öppna tillägget för att analysera den här sparade beslutspunkten.</p>' +
      '<script id="showdown-observation" type="application/json">' + data + '</script></html>', {
      headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store',
        'Content-Security-Policy': "default-src 'none'; frame-ancestors 'none'" },
    });
  }
  if (request.method === 'GET' && room && model && url.searchParams.get('tab') === model.source.tab &&
      url.searchParams.get('room') === model.source.room) {
    if (url.pathname === '/battle-coach/state') {
      const observation = room.read();
      return observation ? reply(observation) : reply({ error: 'Inget öppet lokalt beslut' }, 409);
    }
    if (url.pathname === '/battle-coach') {
      return new Response('<!doctype html><html lang="sv"><meta charset="utf-8"><title>Lokalt Showdown-rum</title>' +
        '<h1>Lokalt Showdown-rum</h1><p>Öppna tillägget och välj Analys av lokalt matchrum.</p></html>', {
        headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store',
          'Content-Security-Policy': "default-src 'none'; frame-ancestors 'none'" },
      });
    }
  }
  if (request.method === 'GET' && url.pathname === '/models') {
    const pick = automatic?.current();
    const valueModel = officialTraining ? await currentValueModel() : undefined;
    const policies=structured && smogon ? availableModels() : [];
    const ratings=automatic?.models(policies)??[];
    const top=ratings.find(a=>a.id==='rank-'+pick?.name);
    return reply([
      ...(pick ? [{...top,id:'auto',label:'Auto · '+pick.name+' + P2',generation:0}] : []),
      ...ratings,
      ...(valueModel ? [{ id: 'value', label: 'Värdenät med sökning', generation: valueModel.generation }] : []),
      ...policies.filter(p=>!ratings.some(r=>r.id===p.id)).map(({ id, label, generation }) => ({ id, label, generation })),
    ]);
  }
  if (request.method !== 'POST' || !['/recommend', '/inspect', '/training', '/match-result'].includes(url.pathname)) return new Response(null, { status: 404 });
  const origin = request.headers.get('Origin');
  if ((origin && !/^chrome-extension:\/\/[a-p]{32}$/.test(origin)) ||
      !request.headers.get('Content-Type')?.startsWith('application/json')) return reply({ error: 'Endast lokal tilläggsklient' }, 403);
  try {
    const body = await request.json();
    if (url.pathname === '/match-result') {
      return structured?.collect(body) ? reply({ saved: true }) : reply({ error: 'Ingen verifierad match att spara' }, 409);
    }
    const official = body.expected?.capture === officialCapture || body.observation?.source?.capture === officialCapture;
    if (url.pathname === '/inspect' || url.pathname === '/training') {
      if (url.pathname === '/training' && !officialTraining) {
        return reply({ error: 'Starta motorn med --official-training för träningsråd.' }, 409);
      }
      if (url.pathname === '/training' && body.trainingConfirmed !== true) {
        return reply({ error: 'Bekräfta träning med införstådd motståndare i popupen.' }, 403);
      }
      const state = readObservation(body.observation, body.expected);
      if (!official || state.source.capture !== officialCapture || state.source.tab !== officialCapture ||
          !officialRoom.test(state.source.room) ||
          !state.request) return reply({ error: 'En verifierad egen begäran i officiella Reg M-D-dubblar krävs' }, 400);
      if (url.pathname === '/inspect') return reply({ status: 'inspected', phase: state.request.mode, cutoff: state.cutoff,
        room: state.source.room, side: state.side, visibleEvents: state.events.length,
        opponentSheet: readOpponentSheet(state)?.map(({ species, item, ability, moves, nature }) =>
          ({ species, item, ability, moves, nature })) ?? null });
      const ranked=typeof body.policy==='string' && body.policy.startsWith('rank-');
      if (automatic && ((!body.policy && !body.recordTraining) || body.policy==='auto'||ranked) && body.evaluation!=='legacy' &&
          request.headers.get('Accept')==='application/x-ndjson') {
        const report=await automatic.advise(state,request.signal,ranked?body.policy:undefined);
        if(report)return new Response(JSON.stringify({type:'done',report})+'\n',
          {headers:{'Content-Type':'application/x-ndjson','Cache-Control':'no-store'}});
        if(Bun.env.CHAMPIONS_USE_PLAYER==='1')return reply({error:'Spelmodellen kunde inte laddas. Kontrollera serverfönstret.'},503);
        if(body.policy==='auto')body.policy='league';
      }
      const policies = structured ? availableModels() : [];
      let selectedPolicy = policies.find(policy => policy.id === (body.policy ?? 'league'));
      if (body.policy && body.policy !== 'value' && !selectedPolicy) return reply({ error: 'Den valda modellen är inte tillgänglig.' }, 409);
      const explicitPolicy = Boolean(body.policy && body.policy !== 'value');
      const structuredMode = explicitPolicy || body.evaluation === 'structured' || body.evaluation === 'observed-policy';
      if ((selectedPolicy?.external === 'nolelle'||['T3','D1','R1'].includes(selectedPolicy?.id??'')) && state.request.mode === 'teampreview') {
        const preview = policies.find(policy => policy.id === 'cts');
        if (preview) selectedPolicy = { ...preview, label: 'CTS PPO · lagval för '+selectedPolicy?.label };
        else return reply({ error: 'Nolelle BC behöver CTS PPO för lagval.' }, 409);
      }
      if (structuredMode && (!structured || !smogon || !selectedPolicy)) return reply({ error: 'Den strukturerade ligan är inte tillgänglig.' }, 409);
      const contextKey = JSON.stringify([state.source.room, state.side, [body.policy, body.session]]);
      const session = contexts.get(contextKey) ?? { checkpoint: {} };
      contexts.delete(contextKey);
      contexts.set(contextKey, session);
      if (contexts.size > 32) contexts.delete(contexts.keys().next().value!);
      const probability = !structuredMode && probabilityAnalysis && body.evaluation !== 'legacy';
      if (probability && request.headers.get('Accept') !== 'application/x-ndjson') {
        return reply({ error: 'Sannolikhetsanalysen kräver strömmande NDJSON.' }, 406);
      }
      const useNeural = !structuredMode && body.evaluation !== 'legacy';
      const neural = useNeural ? await currentValueModel() : undefined;
      if (useNeural && !neural) return reply({ error: 'Det lokala värdenätet saknas eller matchar inte träningsunderlaget.' }, 409);
      const importedTeam = typeof body.savedTeam === 'string' && body.savedTeam.length <= 16_000 ? body.savedTeam : undefined;
      if (model && (model.own?.length !== 6 || !model.hypotheses?.length)) {
        return reply({ error: 'Fyll i egna sex exakta set och minst en komplett motståndarhypotes i training-model.json.' }, 409);
      }
      if (model && (model.source?.room !== state.source.room || model.source.tab !== officialCapture ||
          model.source.capture !== officialCapture || model.side !== state.side)) {
        return reply({ error: 'Ange rummet och spelarsidan från Läs officiellt matchläge i träningsmodellen. Sätt tab och capture till official-client.' }, 409);
      }
      const roster = state.events.filter(line => line.startsWith('|poke|' + state.side + '|')).join('\n');
      const sitePacks = Array.isArray(body.siteTeams) && body.siteTeams.length <= 24
        ? body.siteTeams.filter((pack): pack is string => typeof pack === 'string' && pack.length <= 16_000) : [];
      const teamKey = JSON.stringify([state.source.room, state.side]);
      const teams = verifiedTeams.get(teamKey) ?? {};
      verifiedTeams.delete(teamKey);
      verifiedTeams.set(teamKey, teams);
      if (verifiedTeams.size > 32) verifiedTeams.delete(verifiedTeams.keys().next().value!);
      const known = teams.verifiedSiteTeam;
      const sameBattle = known && state.source.room === known.room && state.side === known.side && roster === known.preview;
      const site = !model && !importedTeam ? sameBattle && state.request.mode !== 'teampreview'
        ? known.match : teamFromSite(sitePacks, state) : null;
      if (site && site !== 'ambiguous') {
        teams.verifiedSiteTeam = { room: state.source.room, side: state.side, preview: roster, match: site };
      }
      const siteTeam = site && site !== 'ambiguous' ? site : undefined;
      const requestTeam = !model && !importedTeam && !siteTeam && !own
        ? state.request.mode === 'teampreview' ? teamFromRequest(state)
          : teams.requestTeam?.roster === roster ? teams.requestTeam.team : null
        : null;
      if (state.request.mode === 'teampreview') {
        teams.requestTeam = requestTeam ? { roster, team: requestTeam } : undefined;
      }
      const selectedTeam = importedTeam ? importTrainingTeam(importedTeam) : siteTeam?.team ?? own ?? requestTeam;
      if (!model && !selectedTeam) {
        return reply({ error: state.request.mode === 'teampreview'
          ? 'Showdown-begäran räcker inte för att bygga sex giltiga set. Kontrollera att drag, stats, föremål och abilities finns i din lagförhandsvisning, eller välj ett sparat Teambuilder-lag.'
          : 'Showdown visar bara de fyra valda Pokémon efter lagval. Starta analysen vid lagval eller välj ett matchande Teambuilder-lag.' }, 409);
      }
      const selectedKey = importedTeam ?? siteTeam?.packed ?? (requestTeam ? JSON.stringify(requestTeam) : undefined);
      const teamSource = siteTeam ? { ownTeamSource: 'showdown-teambuilder' }
        : requestTeam ? { ownTeamSource: 'showdown-request' } : {};
      const logGap = (status: string, event?: { kind: string; turn: number }) => {
        logDecision(state.source.room, {
          event: event?.kind ?? 'reconstruction', turn: event?.turn ?? state.cutoff.turn, phase: state.request!.mode,
          reason: event ? 'unsupported-event' : status === 'incomplete' ? 'simulation-budget' : 'simulation-unmatched',
        });
      };
      const observedMoves = !model && !state.opponentSheet ? opponentMoveEvidence(state) : new Map();
      if (!model && catalog) {
        const preview = state.events.filter(line => line.startsWith('|poke|')).join('\n') + '\n' +
          (state.opponentSheet ?? '') + '\n' + JSON.stringify([...observedMoves]);
        if (session.currentTrainingModel?.source.room !== state.source.room || session.currentTrainingModel.side !== state.side ||
            session.currentPreview !== preview || session.currentTeam !== selectedKey) {
          try {
            const revised = trainingModel(selectedTeam!, catalog, state, observedMoves);
            if (JSON.stringify(session.currentTrainingModel) !== JSON.stringify(revised)) {
              session.currentTrainingModel = revised;
              session.adaptedTrainingModel = undefined;
            }
          } catch (error) {
            if (error instanceof MissingOpponentHypotheses && selectedTeam && structured && smogon && selectedPolicy &&
                !probability && (structuredMode || neural) && request.headers.get('Accept') === 'application/x-ndjson') {
              const observedModel: Model = { version, revision, provenance: 'model-hypotheses', source: state.source,
                side: state.side, own: selectedTeam, hypotheses: [] };
              return structured.advise({ model: observedModel, observation: body.observation, expected: body.expected,
                priors: smogon.opponentSets, observedOnly: true }, teamSource, body.session ?? (session.observedSession ??= crypto.randomUUID()), request.signal, selectedPolicy!, body.recordTraining !== false);
            }
            if (!structuredMode && !neural && error instanceof MissingOpponentHypotheses && selectedTeam) {
              const preliminary = preliminaryMoves(selectedTeam, state, error.message);
              if (preliminary) return reply({ ...preliminary, ...teamSource });
            }
            throw error;
          }
          session.currentPreview = preview;
          session.currentTeam = selectedKey;
        }
      }
      const observedSource = observedMoves.size ? 'observed-moves' : catalogSource;
      if (request.headers.get('Accept') === 'application/x-ndjson') {
        const source = {
          ...(structured && smogon ? { observedPolicyAvailable: 'yes' } : {}), ...teamSource,
          hypothesisSource: model ? 'configured-model' : state.opponentSheet ? 'open-team-sheet' :
            observedSource,
        };
        const candidate = model ?? session.adaptedTrainingModel ?? session.currentTrainingModel!;
        if (structuredMode) return structured!.advise({ model: candidate, observation: body.observation,
          expected: body.expected, priors: smogon!.opponentSets, observedSpecies: state.opponentSheet ? candidate.hypotheses[0]!.opponent.map(set => set.species.toLowerCase().replace(/[^a-z0-9]/g, '')) : [...observedMoves.keys()], observedOnly: body.evaluation === 'observed-policy' },
        source, body.session ?? (session.observedSession ??= crypto.randomUUID()), request.signal, selectedPolicy!, body.recordTraining !== false);
        const cached = probability && session.probabilityCheckpoint?.model === candidate ? session.probabilityCheckpoint.state : undefined;
        return backgroundTraining({ model: candidate, observation: body.observation, expected: body.expected,
          adjustDamage: !model, neural, probability, cached }, source, request.signal, report => {
          if (report.status !== 'complete' && report.status !== 'analysis') {
            logGap(report.status, 'unknownEvent' in report ? report.unknownEvent : undefined);
          }
        }, state => {
          if ((model ?? session.adaptedTrainingModel ?? session.currentTrainingModel) === candidate &&
              (session.probabilityCheckpoint?.model !== candidate || session.probabilityCheckpoint.state.requestId < state.requestId)) {
            session.probabilityCheckpoint = { model: candidate, state };
          }
        });
      }
      if (structuredMode) return reply({ error: 'Det strukturerade nätet kräver NDJSON.' }, 406);
      const analyze = (candidate: Model, adapt = false) => {
        try {
          return recommend(candidate, body.observation, body.expected, session.checkpoint,
            neural ? { neural, reconstructionMs: 15_000, searchMs: 30_000, allowPartialReconstruction: false } :
              adapt ? { reconstructionMs: 4_000, allowPartialReconstruction: true } : undefined);
        } catch {
          return { status: 'unmatched' as const, reason: 'Simuleringen kunde inte läsa den här positionen', cutoff: state.cutoff };
        }
      };
      let updated = !model && Boolean(session.adaptedTrainingModel);
      let result = analyze(model ?? session.adaptedTrainingModel ?? session.currentTrainingModel!, updated);
      if (!model && session.currentTrainingModel && state.request.mode !== 'teampreview' && result.status === 'unmatched') {
        const alternative = damageHypotheses(session.adaptedTrainingModel ?? session.currentTrainingModel, state);
        if (alternative) {
          const retried = analyze(alternative, true);
          if (retried.status === 'complete') {
            session.adaptedTrainingModel = alternative;
            result = retried;
            updated = true;
          }
        }
      }
      const fallbackTeam = model?.own ?? selectedTeam;
      if (result.status === 'unmatched' || result.status === 'incomplete') {
        const event = 'unknownEvent' in result ? result.unknownEvent : undefined;
        logGap(result.status, event);
        const preliminary = !neural && fallbackTeam && preliminaryMoves(fallbackTeam, state, result.reason ?? 'Inget simulerat råd');
        if (preliminary) return reply({ ...preliminary, ...teamSource, unknownEvent: event });
      }
      const reason = !neural && result.status === 'unmatched' ? result.reason +
        '. Inget preliminärt val kunde verifieras för den här begäran.' : undefined;
      return reply({ ...result, ...(reason ? { reason } : {}),
        ...teamSource,
        hypothesisSource: model ? 'configured-model' : updated ? 'damage-adjusted' : state.opponentSheet ? 'open-team-sheet' :
          observedSource });
    }
    if (official) return reply({ error: 'Officiella matcher har skrivskyddad lägeskontroll' }, 403);
    if (!model) return reply({ error: 'Starta den lokala motorn med en modell för spelråd' }, 409);
    return reply(recommend(model, body.observation, body.expected, checkpoint));
  } catch (error) {
    return reply({ error: error instanceof Error ? error.message : String(error) }, 400);
  }
}});
for (const signal of ['SIGINT', 'SIGTERM'] as const) {
  process.once(signal, async () => {
    await server.stop(true);
    automatic?.stop();
    await structured?.close();
    await room?.close();
  });
}
console.log('Local coach listening at http://' + hostname + ':' + server.port);
