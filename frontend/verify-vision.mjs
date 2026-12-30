import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export async function verifyVision(page) {
  const label = name => page.getByLabel(name,{exact:true})
  const player = page.locator('.video-matte video')
  const button = name => page.getByRole('button',{name,exact:true})
  const playback = async () => {
    await page.waitForFunction(() => document.querySelector('.video-matte video')?.readyState >= 2)
    await player.evaluate(async video => {
      video.muted = true
      await video.play()
    })
    await page.waitForTimeout(350)
    assert.ok(await player.evaluate(video => {
      video.pause()
      return video.currentTime > 0 && !video.error
    }))
  }
  async function layout(width) {
    await page.setViewportSize({width,height:width === 360 ? 800 : 960})
    await page.waitForTimeout(350)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('.monitor, .video-player, .video-editor, .video-metrics')].every(
        node => node.scrollWidth <= node.clientWidth + 1)), 'Video overflow at ' + width)
    if (process.argv.includes('--capture-replay')) {
      await page.screenshot({path:join(tmpdir(),'traffic-vision-' + width + '.png'),fullPage:true})
    }
  }
  await page.getByRole('link',{name:'Traffic Monitoring'}).click()
  await page.locator('.video-metrics').waitFor()
  const source = page.getByRole('combobox',{name:'Video source'})
  await source.waitFor()
  assert.equal(await source.locator('option').count(),8)
  assert.equal(await source.locator('option:disabled').count(),1)
  await playback()
  await page.locator('.video-totals').getByText('56',{exact:true}).waitFor()
  await button('60–88.49 s').click()
  await page.locator('.video-totals').getByText('57',{exact:true}).waitFor()
  await button('0–60 s').click()
  await player.evaluate(video => { video.currentTime = 40 })
  await page.waitForFunction(() => document.querySelector('video')?.currentTime === 40)
  for (const width of [1440,1280,768,360]) await layout(width)
  await source.selectOption('Road_02')
  await page.getByText('No recorded window').waitFor()
  await playback()
  await label('Region of interest').selectOption('rectangle')
  await label('left %').fill('94')
  assert.ok(await button('Process clip').isDisabled())
  await label('left %').fill('5')
  await page.locator('.roi-preview').waitFor()
  await label('Frame count').fill('45')
  if (process.argv.includes('--process-video')) {
    await button('Process clip').click()
    await page.locator('.video-editor progress').waitFor()
    const output = page.locator('.view-output')
    await output.waitFor({timeout:180000})
    await output.click()
    await page.getByRole('heading', { name:'Processed clip', exact:true }).waitFor()
    await playback()
    for (const name of ['Frame CSV','Summary JSON','MP4']) {
      const download = page.waitForEvent('download')
      await page.getByRole('link',{name,exact:true}).click()
      const content = readFileSync(await (await download).path())
      if (name === 'MP4') assert.equal(content.toString('ascii',4,8),'ftyp')
      if (name === 'Summary JSON') {
        const report = JSON.parse(content.toString())
        assert.equal(report.observation.camera_id,'Road_02')
        assert.equal(report.observation.queue_observations,null)
        assert.equal(report.request.roi.left,5)
      }
      if (name === 'Frame CSV') assert.equal(content.toString().trim().split('\n').length,46)
    }
    await button('Back to source').click()
    console.log('PASS video processing, progress, annotated playback, custom ROI and all downloads')
  }
  await page.setViewportSize({ width:1440, height:960 })
  console.log('PASS registered video sources, playback, original records, ROI validation and four viewport widths')
}
