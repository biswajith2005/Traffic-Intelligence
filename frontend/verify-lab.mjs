import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export async function verifyLab(page) {
  const button = name => page.getByRole('button', { name, exact:true })
  const lab = page.getByRole('link', {name:'Robustness Lab'})
  await lab.click()
  await page.getByLabel('Seeds', {exact:true}).fill('42, 42')
  assert.ok(await button('Run experiment').isDisabled())
  await page.getByLabel('Seeds', {exact:true}).fill('42, 43')
  await page.getByLabel(/Origins ·/).fill('4')
  await page.getByLabel(/Start index/).fill('0')
  await page.getByLabel('100% outage').check()
  await page.getByLabel('Intermittent').check()
  await button('Run experiment').click()
  await page.locator('.lab-results').waitFor({timeout:90000})
  const controls = name => page.getByLabel(name,{exact:true})
  assert.equal(await controls('Result scenario').inputValue(),'fixed50')
  await controls('Result scenario').selectOption('fixed100')
  await controls('Location group').selectOption('hidden')
  await page.getByText(/0 online · 52 failed/).waitFor()
  await page.getByText(/4 Historical Average windows/).waitFor()
  await controls('Location group').selectOption('visible')
  assert.equal(await page.locator('.lab-bars code').first().textContent(), '—')
  await controls('Result scenario').selectOption('intermittent')
  await controls('Result seed').selectOption('43')
  await controls('Schedule placement').selectOption('random')
  await controls('Schedule step').press('End')
  await page.getByText(/Origin 4 ·/).waitFor()
  for (const kind of ['json','csv']) {
    const event = page.waitForEvent('download')
    await button(kind.toUpperCase()).click()
    const content = readFileSync(await (await event).path(), 'utf8')
    if (kind === 'json') {
      const report = JSON.parse(content)
      assert.equal(report.runs.length, 24)
      assert.equal(report.runs[0].online_bits.length, 15)
      assert.equal(report.runs[0].online_bits[0].length, 207)
    } else assert.equal(content.trim().split('\n').length, 73)
  }
  await page.getByRole('link', {name:'Camera Placement'}).click()
  await page.locator('.plan-editor').waitFor()
  await lab.click()
  await page.locator('.lab-results').waitFor()
  assert.equal(await controls('Seeds').inputValue(), '42, 43')
  assert.equal(await page.getByLabel(/Origins ·/).inputValue(), '4')
  for (const width of [1440,1280,768,360]) {
    await page.setViewportSize({width, height:930})
    await page.waitForTimeout(300)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'Lab overflow at ' + width)
    if (process.argv.includes('--capture-replay')) {
      await page.screenshot({path:join(tmpdir(),'traffic-lab-' + width + '.png')})
    }
  }
  await page.setViewportSize({width:1440,height:960})
  await controls('Result scenario').selectOption('fixed100')
  await button('Replay this run →').click()
  await page.getByText(/No visible history/).waitFor()
  await page.reload()
  await page.getByText(/No visible history/).waitFor()
  assert.equal(await page.getByLabel('Replay timeline').getAttribute('max'), '3')
  assert.match(await page.locator('.summary dd').last().textContent(),/—/)
  await lab.click()
  await page.locator('.lab-results').waitFor()
  assert.equal(await controls('Result scenario').inputValue(),'fixed100')
  console.log('PASS robustness controls, outage, schedules, exports, job restoration and four widths')
}
