import assert from 'node:assert/strict'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export async function verifyReplay(page, proxy) {
  const button = name => page.getByRole('button', { name, exact: true })
  const timeline = page.getByRole('slider', { name: 'Replay timeline' })
  const time = page.locator('.replay-clock time')
  const frameUrl = proxy + '/api/replay/frame'
  const at = async stamp => page.locator('.replay-clock time[datetime="' + stamp + '"]').waitFor()
  const seek = index => timeline.evaluate((element, value) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(element, value)
    element.dispatchEvent(new Event('input', { bubbles: true }))
  }, index)
  const first = '2012-05-23T08:05:00'
  const second = '2012-05-23T08:10:00'
  await page.emulateMedia({ reducedMotion: 'reduce' })
  const response = page.waitForResponse(r => r.url() === frameUrl && r.ok())
  await page.getByRole('link', { name: 'Historical replay' }).click()
  const frame = await (await response).json()
  await at(first)
  assert.equal(frame.speeds_mph.at(-1)[0], 61.125)
  assert.equal(await page.locator('.summary,.comparison,.scenario').count(), 0)
  assert.equal(await timeline.getAttribute('max'), '3410')
  assert.ok(await button('Previous frame').isDisabled())
  await page.getByText('202 observed', { exact: true }).waitFor()
  await page.locator('.geo-point').first().waitFor()
  if (process.argv.includes('--basemap')) {
    await page.locator('.atlas[data-status=ready],.atlas[data-status=tiles-unavailable]').waitFor({ timeout: 50000 })
    console.log('Basemap', await page.locator('.atlas').getAttribute('data-status'))
  }
  if (process.argv.includes('--capture-replay')) {
    await page.screenshot({ path: join(tmpdir(), 'traffic-replay-overview.png') })
  }
  const canvas = await page.locator('.map-host canvas').elementHandle()
  await button('Browse sensors').click()
  await page.getByRole('searchbox', { name: 'Find sensor ID' }).fill('773869')
  await page.locator('.sensor-list button').first().click()
  const value = page.locator('.inspector [data-observed]')
  assert.equal(await value.textContent(), '61.13 mph')
  await button('Next frame').click()
  await at(second)
  assert.equal(await value.textContent(), '65.89 mph')
  await button('Previous frame').click()
  await at(first)
  await page.getByLabel('Playback speed').selectOption('4')
  await button('Play replay').click()
  await page.waitForFunction(() => document.querySelector('.replay-clock time').dateTime > '2012-05-23T08:05:00')
  await button('Pause replay').click()
  const paused = await time.textContent()
  await page.waitForTimeout(550)
  assert.equal(await time.textContent(), paused)
  await seek(2630)
  await at('2012-06-01T11:15:00')
  await page.getByText('207 unavailable', { exact: true }).waitFor()
  assert.equal(await value.textContent(), 'Unavailable')
  assert.ok(await canvas.evaluate(el => el === document.querySelector('.map-host canvas')))
  await button('Reset replay').click()
  await at(first)
  assert.equal(await page.getByLabel('Playback speed').inputValue(), '1')
  for (const width of [1440, 1280, 768, 360]) {
    await page.setViewportSize({ width, height: width === 360 ? 800 : 900 })
    await page.waitForTimeout(200)
    const marker = await page.locator('.geo-point[data-selected=true]').boundingBox()
    const inspector = await page.locator('.inspector').boundingBox()
    assert.ok(marker.y + marker.height < inspector.y || marker.x > inspector.x + inspector.width,
      'Selected marker covered at ' + width)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('.replay-controls, .atlas-top, .inspector')].every(el =>
        el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)), 'Overflow at ' + width)
    if (process.argv.includes('--capture-replay')) {
      await page.screenshot({ path: join(tmpdir(), 'traffic-replay-' + width + '.png') })
    }
  }
  await button('Fullscreen map').click()
  await timeline.press('End')
  await at('2012-06-04T04:15:00')
  assert.ok(await button('Next frame').isDisabled())
  assert.ok(await button('Play replay').isDisabled())
  await button('Exit fullscreen').click()
  await button('Reset replay').click()
  await at(first)
  console.log('PASS replay clock, controls, missing data, inspector, fullscreen and 1440/1280/768/360 layouts')

  await page.route(frameUrl, route => route.abort(), { times: 1 })
  await button('Next frame').click()
  await page.getByRole('alert').waitFor()
  assert.equal(await time.getAttribute('datetime'), first)
  await button('Try again').click()
  await at(second)
  await page.route(frameUrl, async route => {
    const pending = await route.fetch()
    await page.waitForTimeout(500)
    await route.fulfill({ response: pending }).catch(() => {})
  }, { times: 1 })
  const request = page.waitForRequest(frameUrl)
  await button('Next frame').click()
  await request
  await button('Reset replay').click()
  await at(first)
  await page.waitForTimeout(650)
  assert.equal(await time.getAttribute('datetime'), first)
  await page.getByRole('link', { name: 'Saved metrics' }).click()
  await page.locator('.summary').waitFor()
  assert.equal(await timeline.count(), 0)
  console.log('PASS replay retry, stale response cancellation and research separation')
}
