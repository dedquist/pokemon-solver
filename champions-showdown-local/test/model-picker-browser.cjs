const assert = require('node:assert/strict');
const { cp, mkdtemp, readFile, writeFile, rm } = require('node:fs/promises');
const { join } = require('node:path');
const { tmpdir } = require('node:os');
const { chromium } = require(process.env.CHAMPIONS_PLAYWRIGHT_MODULE || 'playwright');

async function main() {
  const temp = await mkdtemp(join(tmpdir(), 'champions-model-panel-'));
  let browser;
  try {
    const extension = join(temp, 'extension');
    await cp(join(__dirname, '../extension'), extension, { recursive: true });
    const manifestFile = join(extension, 'manifest.json');
    const manifest = JSON.parse(await readFile(manifestFile, 'utf8'));
    manifest.host_permissions.push('https://play.pokemonshowdown.com/*');
    manifest.permissions.push('tabs');
    await writeFile(manifestFile, JSON.stringify(manifest));
    browser = await chromium.launchPersistentContext(join(temp, 'profile'), { channel: 'chromium',
      chromiumSandbox: true, headless: true, args: ['--disable-extensions-except=' + extension, '--load-extension=' + extension] });
    const panel = browser.pages()[0];
    await panel.goto('chrome://extensions/');
    const item = panel.locator('extensions-item').filter({ hasText: 'Champions Coach Local' });
    await item.waitFor();
    await panel.goto('chrome-extension://' + await item.getAttribute('id') + '/popup.html');
    const fixture = JSON.parse(await readFile(join(__dirname, '../fixtures/preview-capture.json'), 'utf8'));
    const room = 'battle-gen9championsvgc2026regmd-783';
    const match = 'https://play.pokemonshowdown.com/' + room;
    const client = { connection: { connected: true }, room: { id: room, connected: true, side: { id: 'p1' }, choices: { choices: [] },
      request: { ...fixture.own.request, rqid: 1 }, battle: { stepQueue: fixture.lines, currentStep: fixture.lines.length, rated: false } } };
    await browser.route(/^https?:/, route => {
      const url = route.request().url();
      if (url.startsWith('http://127.0.0.1:48731/')) return route.continue();
      if (url === match) return route.fulfill({ contentType: 'text/html',
        body: '<script>globalThis.PS = ' + JSON.stringify(client).replace(/</g, '\\u003c') + ';</script>' });
      return route.abort();
    });
    const tab = await browser.newPage();
    await tab.goto(match);
    await tab.bringToFront();
    const select = panel.locator('#policy-model');
    await select.locator('option[value=openvgc]').waitFor({ state: 'attached' });
    const options = await select.locator('option').allTextContents();
    if (options.some(o => o.startsWith('#1 '))) {
      assert.equal(await select.inputValue(), 'auto');
      assert.match(options[0], /Elo/);
      assert.match(await panel.locator('#model-rating').textContent(), /95 % KI/);
      const ratings = options.filter(o => o.startsWith('#')).map(o => Number(o.match(/(\d+) Elo$/)[1]));
      assert.deepEqual(ratings, [...ratings].sort((a,b) => b-a));
      console.log(ratings.length, 'ranked policies', options.slice(0,3));
    }
    await select.evaluate(field => {
      field.value = 'openvgc';
      field.dispatchEvent(new Event('change'));
    });
    await tab.bringToFront();
    await panel.waitForFunction(() => !document.querySelector('#solve').disabled);
    await panel.waitForFunction(async () => (await chrome.storage.local.get('selectedPolicyModel')).selectedPolicyModel === 'openvgc');
    const sent = panel.waitForRequest(req => req.url().endsWith('/training'));
    await panel.locator('#solve').evaluate(button => button.click());
    try { assert.equal((await sent).postDataJSON().policy, 'openvgc'); }
    catch (error) { throw new Error(await panel.locator('#result').textContent(), { cause: error }); }
    await panel.waitForFunction(() => document.querySelector('#result').textContent.includes('openVGCengine (CTS) · '));
    assert.equal(await select.isDisabled(), true);
    console.log('Selected openVGCengine persisted and produced a visible recommendation through the local server.');
  } finally {
    await browser?.close();
    await rm(temp, { recursive: true, force: true, maxRetries: 5 });
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
