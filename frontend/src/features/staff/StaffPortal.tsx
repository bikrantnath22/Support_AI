import { useState, type FormEvent } from 'react'
import { useDispatch, useSelector } from 'react-redux'
import { useNavigate } from 'react-router'
import type { AppDispatch, RootState } from '../../app/store'
import {
  supportApi,
  useAddTicketCommentMutation,
  useApprovePendingActionMutation,
  useGetAssignedTicketsQuery,
  useGetStaffPendingActionsQuery,
  useGetStaffTicketQuery,
  useRecommendPendingActionMutation,
  useRejectPendingActionMutation,
  useResolveStaffTicketMutation,
  type PendingAction,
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
  pendingAction,
  onResolved,
}: {
  ticketId: string
  pendingAction?: PendingAction
  onResolved: () => void
}) {
  const [draft, setDraft] = useState('')
  const [isInternal, setIsInternal] = useState(false)
  const [decisionNote, setDecisionNote] = useState('')
  const [actionError, setActionError] = useState('')
  const [actionNotice, setActionNotice] = useState('')
  const [formError, setFormError] = useState('')
  const [notice, setNotice] = useState('')
  const { data: ticket, isLoading, error } = useGetStaffTicketQuery(ticketId)
  const [addComment, commentState] = useAddTicketCommentMutation()
  const [resolveTicket, resolveState] = useResolveStaffTicketMutation()
  const [approveAction, approveState] = useApprovePendingActionMutation()
  const [recommendAction, recommendState] = useRecommendPendingActionMutation()
  const [rejectAction, rejectState] = useRejectPendingActionMutation()

  async function handleRecommendAction() {
    if (!pendingAction) return
    setActionError('')
    setActionNotice('')
    try {
      const updated = await recommendAction({
        actionId: pendingAction.id,
        decision_note: decisionNote.trim() || undefined,
      }).unwrap()
      setDecisionNote('')
      setActionNotice(
        `Pre-approved ${updated.action_type} on ${updated.order_number} and forwarded for Admin final approval.`,
      )
    } catch (requestError) {
      setActionError(errorText(requestError, 'Could not pre-approve this action.'))
    }
  }

  async function handleApproveAction() {
    if (!pendingAction) return
    setActionError('')
    setActionNotice('')
    try {
      const updated = await approveAction({
        actionId: pendingAction.id,
        decision_note: decisionNote.trim() || undefined,
      }).unwrap()
      setDecisionNote('')
      setActionNotice(
        `Action ${updated.action_type} on ${updated.order_number} executed (${updated.status}).`,
      )
    } catch (requestError) {
      setActionError(errorText(requestError, 'Could not approve this action.'))
    }
  }

  async function handleRejectAction() {
    if (!pendingAction) return
    const trimmed = decisionNote.trim()
    if (!trimmed) {
      setActionError('A decision note is required when rejecting an action.')
      return
    }
    setActionError('')
    setActionNotice('')
    try {
      const updated = await rejectAction({
        actionId: pendingAction.id,
        decision_note: trimmed,
      }).unwrap()
      setDecisionNote('')
      setActionNotice(
        `Action ${updated.action_type} on ${updated.order_number} was rejected.`,
      )
    } catch (requestError) {
      setActionError(errorText(requestError, 'Could not reject this action.'))
    }
  }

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

  const canResolve =
    (ticket.status === 'in_progress' || ticket.status === 'waiting_customer') &&
    pendingAction?.status !== 'pending'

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

      {pendingAction && (
        <section className="staff-detail-section staff-action-box" aria-label="Order action approval">
          <div className="staff-action-header">
            <div>
              <p className="staff-eyebrow">
                Order action · {pendingAction.action_type.toUpperCase()}
              </p>
              <h3>
                {pendingAction.order_number} · {pendingAction.order_currency}{' '}
                {pendingAction.amount ?? '—'}
              </h3>
            </div>
            <span className={`staff-action-pill action-${pendingAction.status}`}>
              {pendingAction.status}
            </span>
          </div>

          <div className="staff-action-meta">
            <p><strong>Items:</strong> {pendingAction.order_items_summary}</p>
            <p><strong>Current order status:</strong> {pendingAction.order_status}</p>
            <p>
              <strong>Eligibility check:</strong>{' '}
              {pendingAction.eligibility_eligible ? 'Eligible' : 'Ineligible'} (
              {pendingAction.eligibility_reason_code}) —{' '}
              {pendingAction.eligibility_reason_message}
            </p>
            <p>
              <strong>Required approval level:</strong>{' '}
              {pendingAction.requires_approval_level}
            </p>
          </div>

          {pendingAction.status === 'pending' ? (
            <div className="staff-action-controls">
              <label htmlFor="staff-action-note">
                Decision note (required to reject)
              </label>
              <textarea
                id="staff-action-note"
                maxLength={2000}
                onChange={(event) => setDecisionNote(event.target.value)}
                placeholder="Reason for approval or rejection…"
                rows={2}
                value={decisionNote}
              />
              {pendingAction.requires_approval_level === 'admin' && (
                <p
                  className={
                    pendingAction.staff_recommended
                      ? 'staff-action-forwarded-notice'
                      : 'staff-action-admin-warning'
                  }
                  role="status"
                >
                  {pendingAction.staff_recommended
                    ? `✓ Pre-approved by ${pendingAction.staff_recommended_by || 'Staff'} — waiting for Admin final execution.${
                        pendingAction.staff_recommendation_note
                          ? ` Note: "${pendingAction.staff_recommendation_note}"`
                          : ''
                      }`
                    : 'Over INR 5,000 limit: click "Approve & Forward to Admin" to record your staff sign-off before Admin executes final payout.'}
                </p>
              )}
              <div className="staff-action-buttons">
                {pendingAction.requires_approval_level === 'admin' ? (
                  <button
                    className="staff-resolve-button"
                    disabled={
                      recommendState.isLoading ||
                      rejectState.isLoading ||
                      Boolean(pendingAction.staff_recommended)
                    }
                    onClick={() => void handleRecommendAction()}
                    type="button"
                  >
                    {recommendState.isLoading
                      ? 'Forwarding…'
                      : pendingAction.staff_recommended
                        ? 'Forwarded to Admin ✓'
                        : 'Approve & Forward to Admin'}
                  </button>
                ) : (
                  <button
                    className="staff-resolve-button"
                    disabled={approveState.isLoading || rejectState.isLoading}
                    onClick={() => void handleApproveAction()}
                    type="button"
                  >
                    {approveState.isLoading ? 'Executing…' : 'Approve & Execute'}
                  </button>
                )}
                <button
                  className="staff-reject-button"
                  disabled={approveState.isLoading || recommendState.isLoading || rejectState.isLoading}
                  onClick={() => void handleRejectAction()}
                  type="button"
                >
                  {rejectState.isLoading ? 'Rejecting…' : 'Reject'}
                </button>
              </div>
            </div>
          ) : (
            pendingAction.decision_note && (
              <p className="staff-action-decision-note">
                Decision note: {pendingAction.decision_note}
              </p>
            )
          )}

          {actionError && <p className="staff-error" role="alert">{actionError}</p>}
          {actionNotice && <p className="staff-notice" role="status">{actionNotice}</p>}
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
  const { data: pendingActions = [] } = useGetStaffPendingActionsQuery()
  const actionsByTicket = new Map<string, PendingAction>(
    pendingActions.map((act) => [act.ticket_id, act]),
  )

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
                pendingAction={actionsByTicket.get(selectedId)}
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
