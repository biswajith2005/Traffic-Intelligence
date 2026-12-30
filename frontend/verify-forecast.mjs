import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export async function verifyForecast(page, proxy) {
  const button = name => page.getByRole('button', { name, exact: true })
  const seek = index => page.getByLabel('Replay timeline').evaluate((el, n) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, n)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  }, index)
  async function layout(width, name) {
    await page.setViewportSize({ width, height: width === 360 ? 800 : 960 })
    await page.waitForTimeout(320)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('.forecast-grid, .sensor-focus, .forecast-details, .replay-controls')].every(
        node => node.scrollWidth <= node.clientWidth)), name + ' overflow at ' + width)
    if (process.argv.includes('--capture-replay')) {
      await page.screenshot({ path: join(tmpdir(), 'traffic-' + name + '-' + width + '.png'), fullPage: true })
    }
  }
  await page.setViewportSize({ width: 1440, height: 960 })
  const asked = page.waitForResponse(r => r.url() === proxy + '/api/forecast' && r.ok())
  await page.goto(proxy + '/forecasting')
  const data = await (await asked).json()
  const first = data.sensors[0]
  const leads = page.locator('button.lead-grid')
  await leads.first().waitFor()
  assert.equal(await leads.count(), 6)
  for (const [i, step] of first.speeds.entries()) {
    assert.ok((await leads.nth(i).textContent()).includes(step.mph.toFixed(2)))
    await leads.nth(i).click()
    await page.locator('.map-lead').filter({ hasText: '+' + step.horizon_minutes + ' min' }).waitFor()
  }
  assert.ok((await page.locator('.decision').textContent()).includes(first.raw_warning.warning_score.toFixed(5)))
  assert.ok((await page.locator('.forecast-details').textContent()).includes(
    (first.calibrated.conditional_onset_probability * 100).toFixed(2) + '%'))
  await page.locator('.geo-point').first().waitFor()
  if (process.argv.includes('--basemap')) {
    await page.locator('.atlas[data-status=ready],.atlas[data-status=tiles-unavailable]').waitFor({ timeout: 50000 })
    console.log('Forecast map', await page.locator('.atlas').getAttribute('data-status'))
  }
  await layout(1440, 'forecast')
  await button('Browse sensors').click()
  await page.locator('.sensor-list button').filter({ hasText: first.sensor_id }).click()
  await page.locator('.inspector').getByText(first.speeds[5].mph.toFixed(2) + ' mph').waitFor()
  await button('Close inspection').click()
  const missing = data.sensors.findIndex(s => s.availability === 'missing')
  assert.ok(missing >= 0)
  await page.locator('.sensor-focus select').selectOption(String(missing))
  await page.locator('.decision').getByText(/Raw joint score/).waitFor()
  await page.getByText(/Current state uncertain/).waitFor()
  await page.locator('.sensor-focus select').selectOption('0')
  await button('Fit network').click()
  for (const format of ['json', 'csv']) {
    const download = page.waitForEvent('download')
    await button(format.toUpperCase()).click()
    const file = await download
    assert.equal(file.suggestedFilename(), 'metr-la-validation-0.' + format)
    const body = readFileSync(await file.path(), 'utf8')
    if (format === 'json') assert.deepEqual(JSON.parse(body), data)
    else assert.equal(body.trim().split(/\r?\n/).length, 1243)
  }
  await layout(360, 'forecast')
  await button('Next frame').click()
  await page.locator('time[datetime="2012-05-23T08:10:00"]').waitFor()
  await page.setViewportSize({ width: 1280, height: 960 })
  await page.getByRole('link', { name: 'Early Warning Centre' }).click()
  await page.locator('time[datetime="2012-05-23T08:10:00"]').waitFor()
  const rows = page.locator('.warning-list tbody tr')
  await rows.first().waitFor()
  assert.equal(await rows.count(), 207)
  await page.getByLabel('Filter decisions').selectOption('early_warning')
  assert.ok(await rows.count() > 0)
  await rows.first().getByRole('button').click()
  await page.locator('.decision h3').getByText('Early warning').waitFor()
  assert.ok(await page.locator('.forecast-details').getByText(/\d+\.\d min/).count() > 0)
  await layout(1280, 'warnings')
  await layout(360, 'warnings')
  await page.getByLabel('Filter decisions').selectOption('already_severe')
  await rows.first().getByRole('button').click()
  await page.locator('.decision h3').getByText('Already severe').waitFor()
  await seek(2630)
  await page.locator('.outage').waitFor()
  await page.getByLabel('Filter decisions').selectOption('insufficient_data')
  assert.equal(await rows.count(), 207)
  await page.locator('.decision h3').getByText('Insufficient data').waitFor()
  await page.setViewportSize({ width: 1440, height: 960 })
  await page.getByRole('link', { name: 'Traffic Forecasting' }).click()
  await page.locator('.map-lead').filter({ hasText: 'Historical Average' }).waitFor()
  await button('Reset replay').click()
  await page.locator('time[datetime="2012-05-23T08:05:00"]').waitFor()
  console.log('PASS all six leads, map, raw/calibrated fields, downloads, route continuity, warning filter, outage and responsive layouts')
}
