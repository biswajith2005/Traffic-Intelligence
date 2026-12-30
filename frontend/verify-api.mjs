import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'
import { verifyWorkspace } from './verify-workspace.mjs'
import { verifyReplay } from './verify-replay.mjs'
import { verifyForecast } from './verify-forecast.mjs'
import { verifyPlacement } from './verify-placement.mjs'
import { verifyLab } from './verify-lab.mjs'
import { verifyVision } from './verify-vision.mjs'

const backend = 'http://127.0.0.1:8000'
const proxy = 'http://127.0.0.1:5173'
const { locations } = JSON.parse(readFileSync('src/data/validation.json'))
const python = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python'
const api = spawn(python, ['-B', '-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1',
  '--port', '8000'], { cwd: '..', windowsHide: true, stdio: 'inherit' })
let vite, browser
try {
  for (let i = 0; i < 240; i++) {
    assert.equal(api.exitCode, null, 'Uvicorn exited during startup')
    const response = await fetch(backend + '/api/health').catch(() => null)
    if (response?.ok) break
    await delay(150)
  }
  vite = await createServer({ server: { host: '127.0.0.1', port: 5173, strictPort: true } })
  await vite.listen()
  for (const path of ['/api/health', '/api/system', '/api/sensors', '/api/replay/metadata']) {
    const [direct, forwarded] = await Promise.all([backend, proxy].map(async base => {
      const response = await fetch(base + path)
      assert.equal(response.status, 200)
      return response.json()
    }))
    assert.deepEqual(forwarded, direct)
    if (path === '/api/sensors') {
      assert.equal(direct.count, 207)
      assert.deepEqual(direct.sensors, locations.map(({ id, lat, lon }, index) =>
        ({ index, sensor_id: id, latitude: lat, longitude: lon })))
    }
    console.log('PASS direct and proxied', path)
  }
  assert.equal(api.exitCode, null)
  browser = await chromium.launch({ channel: 'chrome', headless: true })
  const page = await browser.newPage()
  page.setDefaultTimeout(15000)
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  if (!process.argv.includes('--basemap')) {
    await page.route('https://tiles.openfreemap.org/**', route => route.fulfill({ json: {} }))
  }
  await page.goto(proxy + '/system')
  await page.getByRole('cell', { name: 'Ready', exact: true }).waitFor()
  await page.getByRole('cell', { name: '207', exact: true }).waitFor()
  const requested = page.waitForResponse(r => r.url() === proxy + '/api/sensors' && r.ok())
  await page.goto(proxy + '/analytics')
  await requested
  await page.getByText(/Sensor coordinates from API/).waitFor()
  await page.getByRole('button', { name: 'Browse sensors' }).click()
  await page.locator('.sensor-list button').first().waitFor()
  assert.equal(await page.locator('.sensor-list button').count(), 207)
  assert.equal(await page.getByText(/Using bundled sensor coordinates/).count(), 0)
  console.log('PASS React system information and sensor directory')
  if (!process.argv.includes('--workspace-only')) {
    if (!process.argv.includes('--vision-only')) {
      await verifyReplay(page, proxy)
      await verifyForecast(page, proxy)
      await verifyPlacement(page, proxy)
      await verifyLab(page)
    }
    await verifyVision(page)
  }
  if (!process.argv.includes('--vision-only')) await verifyWorkspace(page, proxy)
  await page.goto(proxy + '/analytics')
  await page.route('**/api/sensors', route => route.fulfill({ json: { dataset: 'METR-LA', count: 0, sensors: [] } }))
  await page.reload()
  await page.getByText(/Using bundled sensor coordinates/).waitFor()
  await page.route('**/api/health', route => route.abort())
  await page.goto(proxy + '/system')
  await page.getByRole('alert').waitFor()
  await page.unroute('**/api/health')
  await page.getByRole('button', { name: 'Try again' }).click()
  await page.getByRole('cell', { name: 'Ready', exact: true }).waitFor()
  assert.deepEqual(errors, [])
  console.log('PASS invalid catalog fallback and API failure recovery')
} finally {
  api.kill()
  await browser?.close()
  await vite?.close()
}
