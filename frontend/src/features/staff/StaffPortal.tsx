import { useState, type FormEvent } from 'react'
import { useDispatch, useSelector } from 'react-redux'
import { useNavigate } from 'react-router'
import type { AppDispatch, RootState } from '../../app/store'
import {
  supportApi,
  useAddTicketCommentMutation,
  useGetAssignedTicketsQuery,
  useGetStaffTicketQuery,
  useResolveStaffTicketMutation,
  type SupportTicket,
  type TicketStatus,
} from '../../app/services/supportApi'
import { logout } from '../../api'
import { loggedOut } from '../auth/authSlice'
import './StaffPortal.css'

type WorkFilter = 'active' | 'resolved'

function errorText(error: unknown, fallback: string): string {
  if (error && typeof error === 'object' && 'data' in error) {
    const data = error.data
    if (data && typeof data === 'object' && 'detail' in data) {
      return String(data.detail)
    }
  }
  if (error && typeof error === 'object' && 'message' in error) {
    return String(error.message)
  }
  return fallback
}

function prettyStatus(status: string): string {
  return status.replaceAll('_', ' ')
}

function isResolved(status: TicketStatus): boolean {
  return status === 'resolved' || status === 'closed'
}

function AssignedTicket({
  ticket,
  selected,
  onSelect,
}: {
  ticket: SupportTicket
  selected: boolean
  onSelect: () => void
}) {
  return (
    <button
      aria-current={selected ? 'true' : undefined}
      className={selected ? 'staff-ticket staff-ticket-selected' : 'staff-ticket'}
      onClick={onSelect}
      type="button"
    >
      <div className="staff-ticket-topline">
        <span className="staff-ticket-id">#{ticket.id.slice(0, 8)}</span>
        <span className={`staff-priority priority-${ticket.priority}`}>
          {ticket.priority}
        </span>
      </div>
      <strong>{ticket.subject}</strong>
      <div className="staff-ticket-bottomline">
        <span className={`staff-status status-${ticket.status}`}>
          {prettyStatus(ticket.status)}
        </span>
        <time dateTime={ticket.updated_at}>
          {new Date(ticket.updated_at).toLocaleDateString()}
        </time>
      </div>
    </button>
  )
}

function TicketDetails({
  ticketId,
  onResolved,
}: {
  ticketId: string
  onResolved: () => void
}) {
  const [draft, setDraft] = useState('')
  const [isInternal, setIsInternal] = useState(false)
  const [formError, setFormError] = useState('')
  const [notice, setNotice] = useState('')
  const { data: ticket, isLoading, error } = useGetStaffTicketQuery(ticketId)
  const [addComment, commentState] = useAddTicketCommentMutation()
  const [resolveTicket, resolveState] = useResolveStaffTicketMutation()

  async function submitComment(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!draft.trim()) return

    setFormError('')
    setNotice('')
    try {
      await addComment({
        ticketId,
        body: draft.trim(),
        is_internal: isInternal,
      }).unwrap()
      setDraft('')
      setNotice(isInternal ? 'Internal note added.' : 'Reply added to the ticket.')
    } catch (requestError) {
      setFormError(errorText(requestError, 'Could not add this note.'))
    }
  }

  async function markResolved() {
    setFormError('')
    setNotice('')
    try {
      await resolveTicket(ticketId).unwrap()
      setNotice('Ticket marked as resolved.')
      onResolved()
    } catch (requestError) {
      setFormError(errorText(requestError, 'Could not resolve this ticket.'))
    }
  }

  if (isLoading) {
    return <div className="staff-detail-empty">Loading ticket details…</div>
  }

  if (error || !ticket) {
    return (
      <div className="staff-detail-empty staff-detail-error" role="alert">
        {errorText(error, 'This ticket could not be loaded.')}
      </div>
    )
  }

  const canResolve = ticket.status === 'in_progress' || ticket.status === 'waiting_customer'

  return (
    <div className="staff-detail-scroll">
      <div className="staff-detail-heading">
        <div>
          <p className="staff-eyebrow">Ticket · {ticket.id.slice(0, 8)}</p>
          <h2>{ticket.subject}</h2>
        </div>
        <button
          className="staff-resolve-button"
          disabled={!canResolve || resolveState.isLoading}
          onClick={markResolved}
          type="button"
        >
          {resolveState.isLoading
            ? 'Resolving…'
            : isResolved(ticket.status) ? 'Resolved' : 'Resolve ticket'}
        </button>
      </div>

      <div className="staff-detail-tags">
        <span className={`staff-status status-${ticket.status}`}>
          {prettyStatus(ticket.status)}
        </span>
        <span className={`staff-priority priority-${ticket.priority}`}>
          {ticket.priority} priority
        </span>
        {ticket.escalation_reason && (
          <span className="staff-reason">{prettyStatus(ticket.escalation_reason)}</span>
        )}
      </div>

      <section className="staff-detail-section customer-summary">
        <p className="staff-eyebrow">Customer</p>
        <strong>{ticket.customer_name || 'Customer'}</strong>
        <a href={`mailto:${ticket.customer_email}`}>{ticket.customer_email}</a>
      </section>

      {ticket.ai_summary && (
        <section className="staff-detail-section ai-summary">
          <p className="staff-eyebrow">AI handoff summary</p>
          <p>{ticket.ai_summary}</p>
        </section>
      )}

      <section className="staff-detail-section">
        <p className="staff-eyebrow">Customer request</p>
        <p className="staff-request-copy">{ticket.description}</p>
      </section>

      <section className="staff-detail-section">
        <div className="staff-section-title">
          <div>
            <p className="staff-eyebrow">Conversation</p>
            <h3>Notes and replies</h3>
          </div>
          <span className="staff-comment-count">{ticket.comments.length}</span>
        </div>

        {ticket.comments.length === 0 ? (
          <p className="staff-empty-copy">No notes or replies have been added yet.</p>
        ) : (
          <div className="staff-comments">
            {ticket.comments.map((comment) => (
              <article
                className={comment.is_internal ? 'staff-comment internal-comment' : 'staff-comment'}
                key={comment.id}
              >
                <div className="staff-comment-meta">
                  <strong>
                    {comment.author_id === ticket.customer_id
                      ? ticket.customer_name || 'Customer'
                      : 'Support team'}
                  </strong>
                  <span>{comment.is_internal ? 'Internal note' : 'Public reply'}</span>
                  <time dateTime={comment.created_at}>
                    {new Date(comment.created_at).toLocaleString()}
                  </time>
                </div>
                <p>{comment.body}</p>
              </article>
            ))}
          </div>
        )}

        <form className="staff-note-form" onSubmit={submitComment}>
          <label htmlFor="staff-note">Add a note or reply</label>
          <textarea
            id="staff-note"
            maxLength={10000}
            onChange={(event) => setDraft(event.target.value)}
            placeholder="Write an update for this ticket…"
            required
            rows={4}
            value={draft}
          />
          <div className="staff-note-actions">
            <div className="staff-note-visibility-choice">
              <label className="internal-toggle">
                <input
                  checked={isInternal}
                  onChange={(event) => setIsInternal(event.target.checked)}
                  type="checkbox"
                />
                Internal note (staff only)
              </label>
              <p>
                {isInternal
                  ? 'Only staff can see this note.'
                  : 'The customer will see this reply.'}
              </p>
            </div>
            <button
              className="staff-resolve-button staff-note-submit"
              disabled={commentState.isLoading || !draft.trim()}
              type="submit"
            >
              {commentState.isLoading ? 'Adding…' : isInternal ? 'Add note' : 'Send reply'}
            </button>
          </div>
        </form>
      </section>

      {formError && <p className="staff-error" role="alert">{formError}</p>}
      {notice && <p className="staff-notice" role="status">{notice}</p>}
    </div>
  )
}

export default function StaffPortal() {
  const dispatch = useDispatch<AppDispatch>()
  const navigate = useNavigate()
  const user = useSelector((state: RootState) => state.auth.user)
  const [filter, setFilter] = useState<WorkFilter>('active')
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null)
  const { data: tickets = [], isLoading, error, refetch } = useGetAssignedTicketsQuery()

  const activeTickets = tickets.filter((ticket) => !isResolved(ticket.status))
  const resolvedTickets = tickets.filter((ticket) => isResolved(ticket.status))
  const visibleTickets = filter === 'active' ? activeTickets : resolvedTickets
  const selectedId = visibleTickets.some((ticket) => ticket.id === selectedTicketId)
    ? selectedTicketId
    : visibleTickets[0]?.id ?? null

  async function logOut() {
    const revoked = await logout()
    if (!revoked) {
      console.warn('Server did not confirm that the session was revoked.')
    }
    dispatch(loggedOut())
    dispatch(supportApi.util.resetApiState())
    navigate('/login')
  }

  return (
    <div className="staff-layout">
      <aside className="staff-sidebar">
        <div className="staff-brand">
          <span className="staff-brand-mark">S</span>
          <span>Support<span>AI</span></span>
        </div>
        <p className="staff-sidebar-label">SUPPORT DESK</p>
        <div className="staff-nav-item staff-nav-active">
          <span aria-hidden="true">▤</span>
          <span>My assigned tickets</span>
          <strong>{activeTickets.length}</strong>
        </div>
        <div className="staff-sidebar-bottom">
          <div className="staff-account">
            <span className="staff-avatar">
              {(user?.full_name || user?.email || 'S').slice(0, 1).toUpperCase()}
            </span>
            <span>
              <strong>{user?.full_name || 'Support staff'}</strong>
              <small>{user?.email}</small>
            </span>
          </div>
          <button className="staff-signout" onClick={logOut} type="button">
            <span aria-hidden="true">↪</span> Sign out
          </button>
        </div>
      </aside>

      <main className="staff-main">
        <header className="staff-header">
          <div>
            <p className="staff-eyebrow">SUPPORT WORKSPACE</p>
            <h1>My assigned tickets</h1>
            <p>Review customer requests and keep each conversation moving.</p>
          </div>
          <button className="staff-refresh" onClick={() => void refetch()} type="button">
            <span aria-hidden="true">↻</span> Refresh queue
          </button>
        </header>

        <div className="staff-workspace">
          <section className="staff-queue-panel">
            <div className="staff-queue-heading">
              <div>
                <h2>Assigned to me</h2>
                <p>{tickets.length} {tickets.length === 1 ? 'ticket' : 'tickets'}</p>
              </div>
              <div className="staff-filter-tabs" aria-label="Filter tickets">
                <button
                  className={filter === 'active' ? 'filter-tab filter-tab-active' : 'filter-tab'}
                  onClick={() => setFilter('active')}
                  type="button"
                >
                  Active <span>{activeTickets.length}</span>
                </button>
                <button
                  className={filter === 'resolved' ? 'filter-tab filter-tab-active' : 'filter-tab'}
                  onClick={() => setFilter('resolved')}
                  type="button"
                >
                  Resolved <span>{resolvedTickets.length}</span>
                </button>
              </div>
            </div>

            {isLoading ? (
              <div className="staff-queue-empty">Loading your assigned tickets…</div>
            ) : error ? (
              <div className="staff-queue-empty staff-error" role="alert">
                {errorText(error, 'The ticket queue could not be loaded.')}
              </div>
            ) : visibleTickets.length === 0 ? (
              <div className="staff-queue-empty">
                <span className="staff-empty-icon" aria-hidden="true">✓</span>
                <strong>{filter === 'active' ? 'You’re all caught up' : 'No resolved tickets yet'}</strong>
                <p>
                  {filter === 'active'
                    ? 'Tickets assigned to you will appear here.'
                    : 'Tickets you resolve will be listed here.'}
                </p>
              </div>
            ) : (
              <div className="staff-ticket-list">
                {visibleTickets.map((ticket) => (
                  <AssignedTicket
                    key={ticket.id}
                    onSelect={() => setSelectedTicketId(ticket.id)}
                    selected={ticket.id === selectedId}
                    ticket={ticket}
                  />
                ))}
              </div>
            )}
          </section>

          <section className="staff-detail-panel" aria-label="Ticket details">
            {selectedId ? (
              <TicketDetails
                key={selectedId}
                onResolved={() => setFilter('resolved')}
                ticketId={selectedId}
              />
            ) : (
              <div className="staff-detail-empty">
                Select an assigned ticket to review its details.
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  )
}
