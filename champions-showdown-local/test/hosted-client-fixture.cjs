const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');

async function verifyHostedFixture(browser, snapshot, preview, team, coachOrigin, coach) {
  const id = 'gen9championsvgc2026regmd-123';
  const room = 'battle-' + id;
  const official = 'https://play.pokemonshowdown.com/' + room;
  const replay = 'https://replay.pokemonshowdown.com/' + id;
  const previewRoom = 'battle-gen9championsvgc2026regmd-456';
  const opening = 'https://play.pokemonshowdown.com/' + previewRoom;
  const teambuilder = 'https://play.pokemonshowdown.com/teambuilder';
  const mock = (id, capture) => {
    const fixture = { id, connected: true, side: { id: capture.side }, choices: { choices: [] },
      request: { ...capture.own.request, rqid: 19, opponent: 'PRIVATE_SET' },
      battle: { stepQueue: capture.lines, currentStep: capture.lines.length, ended: false, rated: false } };
    const list = team && id !== previewRoom ? [{ format: 'gen9championsvgc2026regmd', packedTeam: team }] : [];
    return '<script>globalThis.PS = ' + JSON.stringify({
      connection: { connected: true }, room: fixture, teams: { list },
    }).replace(/</g, '\\u003c') + ';</script>';
  };
  let requestedReplay = 0;
  await browser.route(/^https?:/, async route => {
    const url = route.request().url();
    if (new URL(url).origin === coachOrigin) return route.continue();
    if (team && url === teambuilder) {
      const list = [{ name: 'Syntetiskt lag', format: 'gen9championsvgc2026regmd', packedTeam: team },
        { name: 'Annat format', format: 'gen9ou', packedTeam: team }];
      return route.fulfill({ contentType: 'text/html', body: '<script>globalThis.PS = ' +
        JSON.stringify({ room: { id: 'teambuilder' }, teams: { list } }).replace(/</g, '\\u003c') + ';</script>' });
    }
    if (url === official || (preview && url === opening)) return route.fulfill({
      contentType: 'text/html', body: url === official ? mock(room, snapshot) : mock(previewRoom, preview),
    });
    if (url === 'https://play.pokemonshowdown.com.example.test/') return route.fulfill({ body: 'Unsupported' });
    if (url === replay) return route.fulfill({ contentType: 'text/html', body: '<h1>Replay fixture</h1>' });
    if (url === replay + '.log') {
      requestedReplay++;
      assert.equal(route.request().method(), 'GET');
      assert.equal((await route.request().allHeaders()).cookie, undefined);
      return route.fulfill({ contentType: 'text/plain', headers: { 'Access-Control-Allow-Origin': '*' },
        body: [...snapshot.lines, '|c|MY_ACCOUNT|MY_CHAT', '|win|MY_ACCOUNT'].join('\n') });
    }
    return route.abort('blockedbyclient');
  });
  const popup = browser.pages()[0];
  await popup.goto('chrome://extensions/');
  const item = popup.locator('extensions-item').filter({ hasText: 'Champions Coach Local' });
  await item.waitFor();
  const extensionOrigin = 'chrome-extension://' + await item.getAttribute('id');
  const isCoach = worker => worker.url() === extensionOrigin + '/background.js';
  const worker = browser.serviceWorkers().find(isCoach) ?? await browser.waitForEvent('serviceworker', isCoach);
  const rules = await worker.evaluate(async () => {
    const deadline = Date.now() + 5_000;
    while (true) {
      const installed = await new Promise(resolve => chrome.declarativeContent.onPageChanged.getRules(resolve));
      if (installed.length || Date.now() >= deadline) return installed;
      await new Promise(resolve => setTimeout(resolve, 50));
    }
  });
  assert.deepEqual(rules.flatMap(rule => rule.conditions.map(condition => condition.pageUrl.hostEquals)).sort(),
    ['127.0.0.1', 'localhost', 'play.pokemonshowdown.com', 'replay.pokemonshowdown.com']);
  await popup.goto(extensionOrigin + '/popup.html');
  await popup.evaluate(() => {
    const fetcher = globalThis.fetch;
    globalThis.fixtureReports = [];
    globalThis.fetch = async (...args) => {
      const response = await fetcher(...args);
      if (response.headers.get('Content-Type')?.includes('application/x-ndjson')) {
        response.clone().text().then(text => {
          const end = text.trim().split('\n').map(line => JSON.parse(line)).find(event => event.type === 'done');
          if (end) globalThis.fixtureReports.push(end.report);
        }).catch(() => {});
      }
      return response;
    };
  });
  const openDocument = await popup.evaluate(() => globalThis.performance.timeOrigin);
  let trainingRequests = 0;
  popup.on('request', request => { if (request.url() === coachOrigin + '/training') trainingRequests++; });
  const page = await browser.newPage();
  const contextAction = async label => {
    await popup.waitForFunction(label => document.querySelector('#context-action').textContent === label, label);
    await popup.locator('#context-action').evaluate(button => button.click());
  };
  if (team) {
    await page.goto(teambuilder);
    await page.bringToFront();
    await contextAction('Spara Teambuilder-lag');
    await popup.waitForFunction(() => document.querySelector('#result').textContent.startsWith('1 lag har sparats'));
    await popup.evaluate(() => chrome.storage.local.clear());
  }
  await page.goto(official);
  await page.bringToFront();
  await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 1');
  await popup.waitForFunction(() => !document.querySelector('#own-roster').hidden);
  assert.equal(trainingRequests, 0);
  assert.match(await popup.locator('#opponent-sheet').innerText(), team ? /mottaget · 6 Pokémon/ : /ännu inte mottagits/);
  const inspected = popup.waitForRequest(request => request.url() === coachOrigin + '/inspect');
  await contextAction('Läs matchläge');
  const input = (await inspected).postDataJSON();
  assert.equal(input.observation.source.room, room);
  assert.ok(!JSON.stringify(input).includes('PRIVATE_SET'));
  await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('Dragval'));
  if (team) assert.match(await popup.locator('#result').textContent(), /Motståndarens öppna lagblad/);
  assert.ok(!(await popup.locator('#result').textContent()).includes('Rekommendation'));
  await page.evaluate(() => {
    const button = document.createElement('button');
    button.id = 'next-decision';
    button.textContent = 'Nästa val';
    button.onclick = () => {
      const { battle, request } = globalThis.PS.room;
      request.rqid++;
      battle.stepQueue.push('|turn|2');
      battle.currentStep = battle.stepQueue.length;
    };
    document.body.append(button);
  });
  await page.locator('#next-decision').click();
  await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('inaktuell'));
  await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 2');
  assert.equal(await popup.evaluate(() => globalThis.performance.timeOrigin), openDocument);
  assert.equal(trainingRequests, 0);
  const unconfirmed = await fetch(coachOrigin + '/training', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(input),
  });
  assert.equal(unconfirmed.status, preview ? 403 : 409);
  if (preview) {
    const state = () => popup.locator('#decision-status').textContent();
    const clickSolve = () => popup.locator('#solve').evaluate(button => button.click());
    const botButton = popup.locator('#autoplay');
    const nextResponse = () => popup.waitForResponse(response => response.url() === coachOrigin + '/training');
    const advice = async (begin = clickSolve) => {
      const index = await popup.evaluate(() => globalThis.fixtureReports.length);
      const response = nextResponse();
      await begin();
      const received = await response;
      if (received.headers()['content-type']?.includes('application/x-ndjson')) {
        await popup.waitForFunction(index => globalThis.fixtureReports.length > index, index);
        return popup.evaluate(index => globalThis.fixtureReports[index], index);
      }
      return received.json();
    };
    const current = () => popup.waitForFunction(() => document.querySelector('#result').textContent.startsWith('Rekommendation'));
    const previous = () => popup.waitForFunction(() =>
      !document.querySelector('#previous').hidden && document.querySelector('#previous-title').textContent.includes('inaktuellt'));
    const mutate = fn => page.evaluate(fn);
    await page.goto(opening);
    await page.bringToFront();
    await page.evaluate(() => {
      const { room } = PS;
      delete room.battle.rated;
      room.previewRequest = room.request;
      room.request = null;
      room.battle.stepQueue.push('|uhtml|otsrequest|Fiktiv fråga om öppet lagblad');
    });
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('öppet lagblad'));
    assert.ok(await popup.locator('#solve').isDisabled());
    assert.ok(await botButton.isEnabled());
    await botButton.evaluate(button => button.click());
    await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('Automatspel aktivt'));
    await clickSolve();
    const indicator = popup.locator('#opponent-sheet');
    assert.match(await indicator.textContent(), /ännu inte mottagits/);
    const opponentSheet = snapshot.lines.find(line => line.startsWith('|showteam|p2|'));
    assert.ok(opponentSheet);
    await page.evaluate(sheet => PS.room.battle.stepQueue.push(
      sheet.replace('|p2|', '|p1|'), '|uhtmlchange|otsrequest|'), opponentSheet);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('Väntar på ett eget val'));
    assert.match(await indicator.textContent(), /ännu inte mottagits/);
    await page.evaluate(sheet => PS.room.battle.stepQueue.push(sheet), opponentSheet);
    await popup.waitForFunction(() => document.querySelector('#opponent-sheet').textContent.includes('mottaget · 6 Pokémon'), null,
      { timeout: 5000 });
    await page.evaluate(() => {
      const { room } = PS;
      room.id = 'battle-gen9championsvgc2026regmd-987';
      room.battle.stepQueue.splice(-2);
    });
    await popup.waitForFunction(() => document.querySelector('#opponent-sheet').textContent.includes('ännu inte mottagits'));
    await page.evaluate(() => {
      const { room } = PS;
      room.id = 'battle-gen9championsvgc2026regmd-456';
      room.battle.stepQueue.pop();
    });
    await page.evaluate(() => {
      const { room } = PS;
      room.battle.stepQueue.push('|uhtmlchange|otsrequest|');
      room.request = room.previewRequest;
    });
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Lagval · tur 0');
    assert.equal(await popup.locator('#skip-animations').count(), 1);
    await coach.stop();
    const unavailable = popup.waitForEvent('requestfailed', request => request.url() === coachOrigin + '/training');
    await clickSolve();
    await unavailable;
    await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('Väntar på den lokala motorn'));
    assert.equal(await popup.locator('#solve').textContent(), 'Pausa');
    const first = await advice(coach.start);
    assert.equal(first.status, 'complete', first.reason ?? first.error);
    assert.equal(first.phase, 'teampreview');
    assert.equal(first.ownTeamSource, 'showdown-request');
    assert.match(await popup.locator('#own-roster-stats').textContent(), /HP \d+\/\d+.*Atk \d+.*Spe \d+/);
    assert.match(first.recommendation.protocol, /^team [1-6]{4}$/);
    await current();
    assert.match(await popup.locator('#result').textContent(), /Eget lag från Showdown/);
    await page.evaluate(() => {
      globalThis.previewCommands = [];
      PS.room.sendDirect = command => previewCommands.push(command);
    });
    assert.ok(await botButton.isEnabled());
    await botButton.evaluate(button => button.click());
    await page.waitForFunction(() => globalThis.previewCommands.length === 1);
    assert.match(await page.evaluate(() => previewCommands[0]), /^\/choose team [1-6]{4}\|19$/);
    await clickSolve();

    await page.goto(official);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 1' &&
      document.querySelector('#solve').textContent === 'Lös');
    const running = popup.waitForFunction(() => document.querySelector('#result').textContent.includes('Analysen fortsätter i bakgrunden.'));
    const output = await advice();
    await running;
    assert.equal(output.status, 'complete', output.reason ?? output.error);
    assert.equal(output.phase, 'move');
    assert.equal(output.modelBasis, 'observed-opening');
    assert.equal(output.hypothesisSource, 'open-team-sheet');
    assert.equal(output.ownTeamSource, 'showdown-teambuilder');
    assert.equal(output.recommendation.protocol.split(', ').length, 2);
    assert.ok(Number.isSafeInteger(output.neuralGeneration));
    assert.ok(Number.isFinite(output.recommendation.value));
    assert.equal(output.recommendation.lottery, undefined);
    assert.ok(output.coverage.ownPairs > 0);
    assert.ok(output.coverage.replyPairsPerScenario[0] >= 2);
    assert.ok(output.coverage.samplesPerBranch >= 2);
    await current();
    assert.ok((await popup.locator('#result').textContent()).includes(output.recommendation.label));
    assert.match(await popup.locator('#result').textContent(), /Värdenät generation .*förväntat nätvärde/);

    await mutate(() => { PS.room.choices.current = { move: 1 }; });
    await previous();
    assert.match(await popup.locator('#previous-title').textContent(), /tur 1.*Dragval/);
    assert.match(await state(), /Val påbörjat/);
    assert.ok(trainingRequests >= 3);

    const mocked = [];
    await browser.route(coachOrigin + '/training', async route => {
      const { observation } = route.request().postDataJSON();
      const { request } = observation.own;
      const rqid = observation.cutoff.requestId;
      mocked.push(rqid);
      if (rqid === 27 || rqid === 29) return route.abort('connectionrefused');
      if (rqid === 31) return route.fulfill({ status: 409, json: { error: 'Fiktivt lag saknas' } });
      if (rqid === 22 || rqid === 24) {
        await new Promise(resolve => setTimeout(resolve, 13_000));
      }
      const protocol = rqid === 25 ? 'move 1 2, move 1 1' : request.mode === 'switch' ? 'switch 3, pass' : 'move 1 1, move 1 1';
      await route.fulfill({ json: { status: 'complete', neuralGeneration: 1, cutoff: observation.cutoff, phase: request.mode,
        recommendation: { protocol, value: 0, label: 'Fiktivt råd ' + rqid }, compatible: 1 } }).catch(() => {});
    });
    const next = (kind, rqid, turn, holdAnimation = false) => page.evaluate(({ kind, rqid, turn, holdAnimation }) => {
      const { battle, request } = PS.room;
      PS.room.choices = { choices: [] };
      request.rqid = rqid;
      request.forceSwitch = kind === 'switch' ? [true, false] : undefined;
      if (kind === 'unknown') request.active[0].moves[0].target = 'unknown';
      else if (request.active[0].moves[0].target === 'unknown') request.active[0].moves[0].target = 'normal';
      if (turn) {
        battle.stepQueue.push('|turn|' + turn);
        if (!holdAnimation) battle.currentStep = battle.stepQueue.length;
      }
    }, { kind, rqid, turn, holdAnimation });
    const waitForResult = async text => {
      try {
        await popup.waitForFunction(text => document.querySelector('#result').textContent.includes(text), text, { timeout: 12_000 });
      } catch (error) {
        throw new Error(`Expected "${text}", saw "${await popup.locator('#result').textContent()}". Requests: ${mocked.join(', ')}.`, { cause: error });
      }
    };

    await next('move', 20, 2);
    await waitForResult('Fiktivt råd 20');
    await next('switch', 21);
    await waitForResult('Fiktivt råd 21');
    assert.equal(await state(), 'Tvingat byte · tur 2');
    const delayed = popup.waitForRequest(request => request.url() === coachOrigin + '/training');
    await next('move', 22, 3);
    await delayed;
    await previous();
    assert.match(await popup.locator('#previous-title').textContent(), /tur 2.*Tvingat byte/);
    await next('move', 23, 4);
    await waitForResult('Fiktivt råd 23');
    assert.doesNotMatch(await popup.locator('#result').textContent(), /Fiktivt råd 22/);

    await next('move', 24, 5);
    await waitForResult('Motorn svarade inte i tid');
    await previous();
    assert.match(await popup.locator('#previous-result').textContent(), /Fiktivt råd 23/);

    await next('unknown', 25, 6);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('mål kan verifieras'));
    assert.deepEqual(mocked, [20, 21, 22, 23, 24]);
    await mutate(() => {
      const { battle } = PS.room;
      battle.stepQueue.splice(battle.stepQueue.length - 1, 0, '|faint|p2b: Fiktivt mål');
      battle.currentStep = battle.stepQueue.length;
    });
    await next('move', 25);
    await waitForResult('synliga mål');
    assert.doesNotMatch(await popup.locator('#result').textContent(), /Fiktivt råd 25/);
    await clickSolve();
    await next('move', 26, 7);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 7');
    assert.deepEqual(mocked, [20, 21, 22, 23, 24, 25]);
    await clickSolve();
    await waitForResult('Fiktivt råd 26');

    await next('move', 27, 8);
    await waitForResult('Väntar på den lokala motorn');
    await previous();
    assert.match(await popup.locator('#previous-result').textContent(), /Fiktivt råd 26/);
    await next('move', 28, 9);
    await waitForResult('Fiktivt råd 28');
    await next('move', 29, 10);
    await waitForResult('Väntar på den lokala motorn');
    await clickSolve();
    await next('move', 30, 11);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 11');
    await new Promise(resolve => setTimeout(resolve, 1_400));
    assert.deepEqual(mocked, [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
    await clickSolve();
    await waitForResult('Fiktivt råd 30');
    await next('move', 31, 12);
    await waitForResult('Fiktivt lag saknas');
    await new Promise(resolve => setTimeout(resolve, 1_400));
    assert.equal(mocked.filter(id => id === 31).length, 1);

    const seen = trainingRequests;
    const another = await browser.newPage();
    await another.goto(official);
    await another.bringToFront();
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 1' &&
      document.querySelector('#solve').textContent === 'Lös' && document.querySelector('#previous').hidden);
    assert.equal(trainingRequests, seen);
    await another.goto('https://play.pokemonshowdown.com.example.test/');
    await another.bringToFront();
    await popup.waitForFunction(() => document.querySelector('#training').hidden &&
      document.querySelector('#context-action').hidden && document.querySelector('#previous').hidden &&
      document.querySelector('#from-file').hidden);
    const actionEnabled = await worker.evaluate(async () => {
      const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
      return chrome.action.isEnabled(active.id);
    });
    assert.equal(actionEnabled, false);
    assert.equal(trainingRequests, seen);
    await another.close();
    await page.bringToFront();
    await previous();
    assert.equal(trainingRequests, seen);
    await mutate(() => { PS.room.id = 'battle-gen9championsvgc2026regmd-987'; PS.room.request.rqid++; });
    await waitForResult('Matchen eller spelarsidan ändrades');
    assert.equal(await popup.locator('#previous').isHidden(), true);
    assert.equal(trainingRequests, seen);
    await page.goto(official);
    await page.bringToFront();
    await mutate(() => {
      globalThis.sentChoices = [];
      PS.room.sendDirect = command => sentChoices.push(command);
      globalThis.skips = 0;
      PS.room.battle.seekTurn = end => {
        if (end !== Infinity) throw new Error('Expected native skip-to-end');
        skips++;
        PS.room.battle.currentStep = PS.room.battle.stepQueue.length;
      };
    });
    await popup.evaluate(() => {
      globalThis.restoreFetch = globalThis.fetch;
      globalThis.streams = new Map();
      globalThis.fetch = async (_url, init) => {
        const { observation } = JSON.parse(init.body);
        const id = observation.cutoff.requestId;
        return new Response(new ReadableStream({
          start(controller) {
            streams.set(id, (type, status) => {
              const event = { type, report: { status, neuralGeneration: 1, cutoff: observation.cutoff, phase: observation.own.request.mode,
                recommendation: { protocol: 'move 1 1, move 1 1', value: 0, label: 'Bot fixture ' + id } } };
              controller.enqueue(new TextEncoder().encode(JSON.stringify(event) + '\n'));
              if (type === 'done') controller.close();
            });
          },
        }), { headers: { 'Content-Type': 'application/x-ndjson' } });
      };
    });
    const commands = () => mutate(() => globalThis.sentChoices);
    const waitForStream = id => popup.waitForFunction(id => globalThis.streams.has(id), id);
    const updateBot = (id, type, status) => popup.evaluate(
      ([id, type, status]) => streams.get(id)(type, status), [id, type, status]);
    await popup.waitForFunction(() => !document.querySelector('#autoplay').disabled);
    await botButton.evaluate(button => button.click());
    await waitForStream(19);
    await updateBot(19, 'progress', 'preliminary');
    await updateBot(19, 'progress', 'complete');
    await waitForResult('slutresultatet');
    assert.deepEqual(await commands(), []);
    await updateBot(19, 'done', 'complete');
    await waitForResult('Valet lämnat. Väntar');
    assert.deepEqual(await commands(), ['/choose move 1 1, move 1 1|19']);
    await next('move', 20, 2, true);
    await waitForStream(20);
    assert.equal(await mutate(() => globalThis.skips), 0);
    await updateBot(20, 'done', 'preliminary');
    await waitForResult('Inget simulerat slutsvar');
    await popup.locator('#skip-animations').evaluate(box => { box.checked = true; });
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.endsWith('tur 2'));
    await page.waitForFunction(() => globalThis.skips === 1);
    assert.equal((await commands()).length, 1);
    await next('move', 21, 3);
    await waitForStream(21);
    await updateBot(21, 'done', 'complete');
    await waitForResult('Valet lämnat. Väntar');
    await mutate(() => {
      const room = PS.room;
      room.choices = { choices: [] };
      room.battle.stepQueue.push('|error|[Invalid choice] Fixture refusal');
      room.battle.currentStep = room.battle.stepQueue.length;
    });
    await waitForResult('Showdown avvisade valet');
    assert.equal((await commands()).length, 2);

    await next('move', 22, 4);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.endsWith('tur 4') &&
      !document.querySelector('#autoplay').disabled);
    await botButton.evaluate(button => button.click());
    await waitForStream(22);
    await mutate(() => { PS.room.battle.ended = true; });
    await updateBot(22, 'done', 'complete');
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.includes('avslutad'));
    assert.equal((await commands()).length, 2);
    await mutate(() => { PS.room.battle.ended = false; PS.room.battle.rated = 'Tournament battle'; });
    await next('move', 23, 5);
    await popup.waitForFunction(() => document.querySelector('#decision-status').textContent.endsWith('tur 5'));
    assert.ok(await botButton.isDisabled());
    await popup.evaluate(() => { globalThis.fetch = globalThis.restoreFetch; });
    console.log(JSON.stringify({ hostedAutoplayFixture: true, waitsForDone: true, skipsPreliminary: true,
      noCommandAfterEnd: true, rejectionShown: true, tournamentBlocked: true, optionalAnimationSkip: true }));

    console.log(JSON.stringify({ officialTrainingFixture: true, preview: first.recommendation.protocol,
      recommendation: output.recommendation.protocol, automaticRequests: mocked, staleAndTimeout: true,
      unknownTargets: true, pause: true, unsupportedHost: true, engineStartedAfterSolve: true }));

    if (process.env.CHAMPIONS_STRUCTURED_RUN) {
      await browser.unroute(coachOrigin + '/training');
      const fixture = choice => JSON.parse(execFileSync('bun', ['run', 'test/observed-network-fixture.ts',
        ...(choice ? [choice] : [])], { encoding: 'utf8', windowsHide: true }));
      const loadRequest = ({ observation, team }) => page.evaluate(({ observation, team }) => {
        const { room, teams } = PS;
        room.request = { ...observation.own.request, rqid: observation.cutoff.requestId };
        room.choices = { choices: [] };
        room.battle.stepQueue = observation.lines;
        room.battle.currentStep = observation.lines.length;
        teams.list = [{ format: 'gen9championsvgc2026regmd', packedTeam: team }];
      }, { observation, team });
      const observedReport = async requestId => {
        const result = await popup.waitForFunction(requestId => fixtureReports.find(report =>
          report.observedPolicy && report.cutoff.requestId === requestId), requestId, { timeout: 15_000 }).catch(async error => {
          throw new Error('No observed-policy result for request ' + requestId + ': ' +
            await popup.locator('#result').textContent(), { cause: error });
        });
        const report = await result.jsonValue();
        assert.equal(report.status, 'complete');
        assert.equal(report.trainingToken, undefined);
        return report.recommendation.protocol;
      };
      for (const bot of [false, true]) {
        await page.goto(official);
        await page.bringToFront();
        await page.evaluate(() => {
          globalThis.sentChoices = [];
          PS.room.sendDirect = command => sentChoices.push(command);
        });
        await popup.evaluate(() => {
          fixtureReports.length = 0;
          document.querySelector('#structured-bot').checked = true;
        });
        const opening = fixture();
        await loadRequest(opening);
        await popup.waitForFunction(() => document.querySelector('#decision-status').textContent === 'Dragval · tur 2' &&
          !document.querySelector('#autoplay').disabled);
        await (bot ? botButton.evaluate(button => button.click()) : clickSolve());
        const firstChoice = await observedReport(3);
        const checkAdvice = () => popup.waitForFunction(() =>
          document.querySelector('#result').textContent.includes('Liganätets uppskattning'));
        await checkAdvice();
        if (bot) await page.waitForFunction(choice => sentChoices[0] === '/choose ' + choice + '|3', firstChoice);
        await loadRequest(fixture(firstChoice));
        const nextChoice = await observedReport(4);
        await checkAdvice();
        if (bot) await page.waitForFunction(choice => sentChoices[1] === '/choose ' + choice + '|4', nextChoice);
        else assert.deepEqual(await commands(), []);
      }
      console.log(JSON.stringify({ hostedObservedPolicy: true, solvesAndAutoplays: true, nextRequest: true }));
    }
  }

  await page.goto(replay);
  await page.bringToFront();
  await contextAction('Granska replay');
  await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('Avslutad Reg M-D-dubbel'));
  assert.equal(requestedReplay, 1);
  const text = await popup.locator('#result').textContent();
  assert.doesNotMatch(text, /MY_ACCOUNT|MY_CHAT|Rekommendation/);
  await page.goto(official);
  await popup.waitForFunction(() => document.querySelector('#result').textContent.includes('inaktuell'));
  console.log(JSON.stringify({ hostedFixture: true, persistentDecisionStatus: true, startsOnExplicitRequest: true,
    inspectionReachedMotor: true, unconfirmedAdviceBlocked: true,
    staleDecisionCleared: true, replayLoaded: true, staleReplayCleared: true }));
}

module.exports = { verifyHostedFixture };
