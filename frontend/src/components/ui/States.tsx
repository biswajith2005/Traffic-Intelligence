import { CircleAlert, Inbox } from 'lucide-react'
import { Button } from './Controls'

export function LoadingState({ message = 'Loading…' }) {
  return <p role="status">{message}</p>
}

export function EmptyState({ message, title = 'No data connected' }: { message: string; title?: string }) {
  return <div className="empty"><Inbox aria-hidden /><h2>{title}</h2><p>{message}</p></div>
}

export function ErrorState({ message, retry }: { message: string; retry?: () => void }) {
  return <div role="alert" className="row">
    <CircleAlert aria-hidden />{message}
    {retry && <Button onClick={retry}>Try again</Button>}
  </div>
}