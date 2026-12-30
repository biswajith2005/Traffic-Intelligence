import assert from 'node:assert/strict'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export async function verifyPlacement(page, proxy) {
  const button = name => page.getByRole('button', { name, exact:true })
  const link = name => page.getByRole('link', { name, exact:true })
  const apply = button('Apply & forecast')
  const budget = page.getByLabel('Budget in simulated units')
  const plan = (amount, algo) => page.waitForResponse(r => {
    if (!r.url().endsWith('/placement/optimize') || !r.ok()) return false
    const spec = r.request().postDataJSON()
    return spec.budget === amount && spec.algorithm === algo
  }).then(r => r.json())
  const forecast = () => page.waitForResponse(r => r.url() === proxy + '/api/forecast' && r.ok()).then(r => r.json())
  await link('Camera Placement').click()
  await page.locator('.geo-point').first().waitFor()
  const slider = page.getByLabel('Camera budget')
  await slider.press('End')
  await page.getByText('207 selected', { exact:true }).waitFor()
  await slider.press('Home')
  await page.getByText('0 selected', { exact:true }).waitFor()
  await budget.fill('-1')
  assert.ok(await apply.isDisabled())
  await budget.fill('5275')
  await page.getByText('52 selected', { exact:true }).waitFor()
  await page.getByLabel('Selection algorithm').selectOption('uniform')
  await page.locator('.plan-bars [data-active=true]').filter({hasText:'Uniform spatial'}).waitFor()
  const random = plan(5275, 'random')
  await page.getByLabel('Selection algorithm').selectOption('random')
  const result = await random
  await page.locator('.plan-bars [data-active=true]').filter({hasText:'Seeded random'}).waitFor()
  assert.equal(result.selected_ids.length, 52)
  assert.equal(await slider.inputValue(), '5275')
  const mapIds = () => page.locator('.geo-point').evaluateAll(points =>
    points.flatMap(point => point.dataset.ids.split(',')).sort())
  assert.equal(new Set(await mapIds()).size, 207)
  await button('Map layers').click()
  await page.getByLabel('Unselected', {exact:true}).uncheck()
  assert.deepEqual(await mapIds(), [...result.selected_ids].sort())
  await page.getByLabel('Unselected', {exact:true}).check()
  await button('Close layers').click()
  await button('Browse sensors').click()
  assert.equal(await page.locator('.sensor-list').getByText('Selected', {exact:true}).count(), 52)
  assert.equal(await page.locator('.sensor-list').getByText('Unselected', {exact:true}).count(), 155)
  await page.locator('.sensor-list button').filter({hasText:result.selected_ids[0]}).click()
  await page.locator('.inspector').getByText('Selected', {exact:true}).waitFor()
  await button('Close inspection').click()
  for (const width of [1440, 1280, 768, 360]) {
    await page.setViewportSize({ width, height:width === 360 ? 800 : 960 })
    await page.waitForTimeout(350)
    await button('Fit network').click()
    await page.waitForTimeout(650)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('.placement-page, .plan-editor, .plan-bars, .plan-comparison')].every(
        node => node.scrollWidth <= node.clientWidth)), 'Placement overflow at ' + width)
    if (process.argv.includes('--capture-replay')) {
      await page.screenshot({path:join(tmpdir(), 'traffic-placement-' + width + '.png'), fullPage:true})
    }
  }
  const applied = forecast()
  await apply.click()
  const data = await applied
  assert.deepEqual(data.placement, result.spec)
  assert.deepEqual(data.sensors.map(s => s.availability !== 'hidden'), result.availability)
  await page.locator('.plan-strip').getByText(/52 \/ 207 selected/).waitFor()
  const exported = page.waitForResponse(r => r.url().endsWith('/api/forecast/export/json') && r.ok())
  await button('JSON').click()
  assert.deepEqual((await exported).request().postDataJSON().placement, result.spec)
  await page.setViewportSize({width:1440, height:960})
  await button('Next frame').click()
  await page.locator('time[datetime="2012-05-23T08:10:00"]').waitFor()
  await link('Historical replay').click()
  await page.locator('.replay .plan-strip').waitFor()
  await link('Early Warning Centre').click()
  await page.locator('.warning-list').waitFor()
  await page.locator('.plan-strip').getByText(/Seeded random/).waitFor()
  await page.locator('time[datetime="2012-05-23T08:10:00"]').waitFor()
  await link('Edit placement').click()
  await budget.fill('0')
  await page.getByText('0 selected', { exact:true }).waitFor()
  await apply.click()
  await page.locator('.outage').waitFor()
  await link('Edit placement').click()
  await button('Clear plan and restore all inputs').click()
  await page.locator('button.lead-grid').first().waitFor()
  assert.equal(await page.locator('.plan-strip, .outage').count(), 0)
  console.log('PASS placement budgets, algorithms, map, 4 viewport widths, masked forecasts, replay, warnings and clear')
}
