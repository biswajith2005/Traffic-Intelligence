import { useEffect, useRef, useState } from 'react'
import { History, Layers, Menu, PanelLeftClose, PanelLeftOpen, X } from 'lucide-react'
import { motion } from 'framer-motion'
import { Link, matchPath, NavLink, Outlet, useLocation, useNavigate } from 'react-router'
import { brand, groups, pages } from '../../data/navigation'
import { IconButton } from '../ui/Controls'
import { SearchField, Tooltip } from '../ui/Overlays'
import { useSession } from '../../hooks/workspace'

const preference = 'traffic.sidebar.compact'
const gallery = import.meta.env.DEV ? { title: 'Design system', path: '/design-system', icon: Layers } : null

function Navigation({ compact, close }: { compact?: boolean; close?: () => void }) {
  function link({ path, title, icon: Icon }: Pick<typeof pages[number], 'path' | 'title' | 'icon'>) {
    const item = <NavLink to={path} key={path} end aria-label={title} onClick={close}>
      {({ isActive }) => <>
        {isActive && <motion.i className="selection" layoutId={close ? 'mobile' : 'desktop'}
          transition={{ duration: .24, ease: 'easeOut' }} />}
        <Icon size={19} aria-hidden /><span>{title}</span>
      </>}
    </NavLink>
    return compact ? <Tooltip key={path} text={title}>{item}</Tooltip> : item
  }
  return <nav aria-label="Workspace">
    {groups.map(group => <div key={group.name} role="group" aria-label={group.name}>
      <div className="eyebrow">{group.name}</div>{group.links.map(link)}
    </div>)}
    {gallery && <div className="dev-link">{link(gallery)}</div>}
  </nav>
}

function Brand() {
  return <div className="brand">
    <svg viewBox="0 0 32 32" width="32" height="32" fill="none" aria-hidden>
      <path d="M3 26V17Q3 4 16 4H29M10 29V18Q10 11 17 11H27M17 29V22Q17 18 21 18H29"
        stroke="currentColor" strokeWidth="4.5" />
    </svg><span>{brand}</span>
  </div>
}

export function AppShell() {
  const replayPosition = useSession()
  const [compact, setCompact] = useState(() => {
    try { return localStorage.getItem(preference) === '1' } catch { return false }
  })
  const drawer = useRef<HTMLDialogElement>(null)
  const { pathname, search } = useLocation()
  const about = useRef<HTMLDialogElement>(null)
  const navigate = useNavigate()
  const routes = gallery ? [...pages, gallery] : pages
  const current = routes.find(page => matchPath(page.path, pathname))
  const group = groups.find(g => g.links.some(p => p.path === current?.path))
  const title = current?.title ?? 'Page not found'
  useEffect(() => {
    document.title = title + ' | ' + brand
    drawer.current?.close()
    about.current?.close()
    window.scrollTo(0, 0)
    if (document.activeElement !== document.body) document.getElementById('main')?.focus({ preventScroll: true })
  }, [title, search])
  useEffect(() => {
    const desktop = matchMedia('(min-width: 64rem)')
    const close = () => drawer.current?.close()
    desktop.addEventListener('change', close)
    return () => desktop.removeEventListener('change', close)
  }, [])
  return <div className={'shell' + (compact ? ' compact' : '')}>
    <a className="skip" href="#main">Skip navigation</a>
    <aside>
      <Brand />
      <Navigation compact={compact} />
      <button className="collapse-btn" aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'}
        aria-expanded={!compact} onClick={() => {
          setCompact(!compact)
          try { localStorage.setItem(preference, compact ? '0' : '1') } catch { /* Session only */ }
        }}>
        {compact ? <PanelLeftOpen /> : <PanelLeftClose />}<span>Collapse sidebar</span>
      </button>
    </aside>
    <dialog ref={about} className="about" aria-label="About this snapshot">
      <div className="row spread"><h2>Validation snapshot</h2>
        <IconButton label="Close details" onClick={() => about.current?.close()}><X /></IconButton>
      </div>
      <p>These saved METR-LA results compare two GRU models with masked attention against the Historical Average baseline. Only the dropout model trained with simulated outages.</p>
      <p>Choose a fixed outage preset to hide sensor histories. The percentage on the dial reflects the exact site count. Visible sites may still have missing readings. All models use the same valid validation targets.</p>
      <p>The map plots METR-LA traffic sensors on OpenFreeMap. Sites are simulated camera candidates. Camera installations are unverified. Configured availability does not establish that a reading exists.</p>
      <p>The chart shows speed error in mph. Lower is better. Select a forecast horizon to inspect the comparison. When every input is missing both models use Historical Average.</p>
      <p>The placement study compares three algorithms over the same validation window. Its masks and sample size differ from the forecast model study. Neither study changes your active inputs until you apply a schedule.</p>
    </dialog>
    <dialog ref={drawer} aria-label="Navigation">
      <div className="row spread"><Brand />
        <IconButton label="Close navigation" onClick={() => drawer.current?.close()}><X /></IconButton>
      </div>
      <Navigation close={() => drawer.current?.close()} />
    </dialog>
    <div className="workspace">
      <header>
        <IconButton label="Open navigation" onClick={() => drawer.current?.showModal()}><Menu /></IconButton>
        <div className="heading"><span>{group?.name ?? (current ? 'Development' : 'Workspace')}</span><h1>{title}</h1></div>
        {current?.path === '/' && new URLSearchParams(search).get('mode') === 'replay' ?
          <Link className="mode snapshot" to="/analytics"><History size={17} />Saved metrics</Link> :
          current?.path === '/analytics' ?
          <button className="mode snapshot" aria-label="About this validation snapshot" onClick={() => about.current?.showModal()}>
            <History size={17} /><span>Validation snapshot</span>
          </button> :
          ['/', '/forecasting', '/warnings', '/placement', '/robustness'].includes(pathname) ?
          <Link className="mode snapshot" to="/?mode=replay"><History size={17} />Historical replay</Link> :
          current?.path === '/monitoring' ? <div className="mode"><History size={17} />Recorded video</div> :
          current?.path === '/system' ? <div className="mode">System metadata</div> :
          <div className="mode">Development</div>}
        <SearchField items={routes.map(p => ({ label: p.title, action: () => navigate(p.path) }))} />
      </header>
      <main id="main" tabIndex={-1}><Outlet context={replayPosition} /></main>
    </div>
  </div>
}
