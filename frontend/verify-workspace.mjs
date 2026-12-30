import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const saved = JSON.parse(readFileSync('../outputs/system_integration/phase5/validation.json', 'utf8'))

export async function verifyWorkspace(page, proxy) {
  const button = name => page.getByRole('button', { name, exact:true })
  const link = name => page.getByRole('link', { name, exact:true })
  const label = name => page.getByLabel(name, {exact:true})
  const visible = selector => page.locator(selector).first().waitFor()
  const frame = () => visible('.replay-clock time')
  const response = () => page.waitForResponse(r => r.url() === proxy + '/api/forecast' && r.ok())
  const sensor = page.locator('.spotlight select')
  const widths = [1440,1280,768,360]
  async function layout(route) {
    await page.evaluate(() => document.fonts.ready)
    for (const width of widths) {
      await page.setViewportSize({width, height:width === 360 ? 800 : 960})
      await page.waitForTimeout(300)
      const audit = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - innerWidth,
        h1: document.querySelectorAll('h1').length,
        main: document.querySelectorAll('main').length,
        unlabelled: [...document.querySelectorAll('main button, main input, main select')]
          .filter(el => el.offsetWidth && !el.getAttribute('aria-label') && !el.labels?.length &&
            !el.textContent.trim() && !el.getAttribute('aria-labelledby')).map(el => el.outerHTML.slice(0,100)),
      }))
      assert.deepEqual(audit, {overflow:0,h1:1,main:1,unlabelled:[]}, route + ' at ' + width)
      if (process.argv.includes('--capture-replay') && process.argv.includes('--basemap') &&
          ['overview','study','research'].includes(route) && [360,1440].includes(width)) {
        await page.screenshot({path:join(tmpdir(),'traffic-' + route + '-' + width + '.png'), fullPage:true})
      }
    }
    await page.setViewportSize({width:1440,height:960})
  }

  await page.emulateMedia({reducedMotion:'reduce'})
  await page.evaluate(() => sessionStorage.removeItem('traffic.workspace.v1'))
  const initial = response()
  await page.goto(proxy)
  const data = await (await initial).json()
  await frame()
  await visible('.geo-point')
  await page.waitForFunction(() => document.querySelector('.tour video')?.currentTime > 1 &&
    document.querySelector('.tour video')?.readyState >= 2)
  if (process.argv.includes('--basemap')) {
    await page.locator('.atlas[data-status=ready],.atlas[data-status=tiles-unavailable]').waitFor({timeout:50000})
    console.log('Overview map',await page.locator('.atlas').getAttribute('data-status'))
  }
  const observed = data.sensors.filter(s => s.observed_mph !== null)
  const metrics = await page.locator('.summary dd').allTextContents()
  assert.equal(parseInt(metrics[0]), observed.length)
  assert.equal(parseFloat(metrics[1]), +(observed.reduce((n,s) => n+s.observed_mph,0)/observed.length).toFixed(1))
  assert.equal(parseInt(metrics[2]), data.sensors.filter(s => s.speeds[0].severity === 'High').length)
  assert.equal(parseInt(metrics[3]), data.sensors.filter(s => s.raw_warning.warning_status === 'early_warning').length)
  await layout('overview')
  await page.setViewportSize({width:360,height:800})
  await button('Open navigation').press('Enter')
  await page.getByRole('dialog',{name:'Navigation'}).waitFor()
  await page.keyboard.press('Escape')
  assert.ok(await button('Open navigation').evaluate(el => el === document.activeElement))
  await page.setViewportSize({width:1440,height:960})
  await link('Skip navigation').press('Enter')
  assert.equal(await page.evaluate(() => document.activeElement.id),'main')
  assert.equal(await page.locator('.segments i').evaluate(el => getComputedStyle(el).transitionDuration),'0s')
  await sensor.selectOption('15')
  await label('5m').press('ArrowRight')
  await button('Next frame').click()
  await visible('time[datetime="2012-05-23T08:10:00"]')
  await link('View forecast →').click()
  await visible('button.lead-grid')
  assert.equal(await page.locator('.sensor-focus select').inputValue(),'15')
  assert.match(await page.locator('.map-lead').textContent(), /\+10 min/)
  await page.reload()
  await visible('time[datetime="2012-05-23T08:10:00"]')
  assert.equal(await page.locator('.sensor-focus select').inputValue(),'15')
  assert.match(await page.locator('.map-lead').textContent(), /\+10 min/)
  console.log('PASS overview KPI parity, selected sensor, horizon and timestamp restoration, keyboard and reduced motion')

  await link('Research Analytics').click()
  await visible('.scenario')
  await layout('research')
  await link('Placement & failures').click()
  await visible('.saved-lab')
  await layout('study')
  await label('Result scenario').selectOption('dropout')
  await label('Schedule seed').selectOption('44')
  await label('Schedule placement').selectOption('random')
  const run = saved.runs.find(r => r.scenario === 'dropout' && r.seed === 44 && r.algorithm === 'random')
  const mask = i => run.online_bits.slice(i,i+12).map(bits => [...bits].map(b => b === '1'))
  const result = response()
  await button('Replay this run →').click()
  const applied = await result
  assert.deepEqual(applied.request().postDataJSON(), {window_index:0,availability:mask(0)})
  await frame()
  assert.equal(await sensor.inputValue(),'15')
  assert.equal(await label('Replay timeline').getAttribute('max'), '23')
  await button('Next frame').click()
  await visible('time[datetime="2012-05-23T08:10:00"]')
  const refresh = response()
  await page.reload()
  const second = await refresh
  assert.deepEqual(second.request().postDataJSON(), {window_index:1,availability:mask(1)})
  await frame()
  const rows = (await second.json()).sensors
  assert.deepEqual(rows.map(r => r.availability !== 'hidden'),mask(1).at(-1))
  const failed = rows.findIndex(r => run.selected_ids.includes(r.sensor_id) && r.availability === 'hidden')
  assert.ok(failed >= 0)
  await sensor.selectOption(String(failed))
  await page.locator('.spotlight').getByText('Simulated failure').waitFor()
  await link('View warnings →').click()
  await visible('.warning-list')
  assert.equal(await page.locator('.sensor-focus select').inputValue(),String(failed))
  await page.locator('.plan-strip').getByText(/Random dropout · Seed 44/).waitFor()
  const file = page.waitForEvent('download')
  await button('JSON').click()
  assert.deepEqual(JSON.parse(readFileSync(await (await file).path(),'utf8')).sensors,rows)
  await button('Clear schedule').click()
  await frame()
  await page.locator('.plan-strip').getByText(/Seeded random/).waitFor()
  assert.equal(await label('Replay timeline').getAttribute('max'),'3410')
  console.log('PASS archived validation results, exact temporal masks, simulated failures, warnings, exports and schedule reset')

  await page.route('**/api/forecast', r => r.abort())
  await link('Overview').click()
  await page.getByText(/Forecasts unavailable/).waitFor()
  assert.ok(await sensor.isVisible())
  await page.unroute('**/api/forecast')
  await link('Retry in forecasts').click()
  await frame()
  await page.evaluate(() => sessionStorage.setItem('traffic.workspace.v1','{"sensor":-1}'))
  await page.reload()
  await frame()
  assert.equal(await page.locator('.sensor-focus select').inputValue(),'0')
  console.log('PASS unavailable inference with replay, recovery and invalid session reset')
  for (const [name, ready] of [
    ['Traffic Forecasting', '.sensor-focus'], ['Early Warning Centre', '.warning-list'],
    ['Camera Placement', '.plan-editor'], ['Robustness Lab', '.lab-config'],
    ['System Information', 'main table'], ['Traffic Monitoring', '.video-metrics'],
  ]) {
    await link(name).click()
    await visible(ready)
    await layout(name)
  }
  console.log('PASS all eight routes at 1440/1280/768/360, headings, landmarks and visible control labels')
}
