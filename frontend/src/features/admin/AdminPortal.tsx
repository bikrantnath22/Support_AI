import { useState, type ChangeEvent } from 'react'
import { useDispatch, useSelector } from 'react-redux'
import { useNavigate } from 'react-router'
import type { AppDispatch, RootState } from '../../app/store'
import {
  supportApi,
  useApprovePendingActionMutation,
  useAssignAdminTicketMutation,
  useGetAdminAuditLogsQuery,
  useGetAdminDocumentsQuery,
  useGetAdminGrafanaAlertsQuery,
  useGetAdminModelUsageQuery,
  useGetAdminQueueQuery,
  useGetAdminRefundPoliciesQuery,
  useGetAdminStaffResolutionsQuery,
  useGetAdminTurnUsageQuery,
  useGetAdminUsersQuery,
  useGetStaffPendingActionsQuery,
  useReindexAdminDocumentMutation,
  useRejectPendingActionMutation,
  useUpdateAdminUserMutation,
  useUploadAdminDocumentMutation,
  type AdminQueueItem,
  type AdminUser,
  type AuditLogEntry,
  type GrafanaAlert,
  type KnowledgeDocument,
  type ModelUsageSummary,
  type PendingAction,
  type RefundPolicySummary,
  type StaffResolutionSummary,
  type TurnUsageGroup,
  type TurnUsageReport,
} from '../../app/services/supportApi'
import { logout } from '../../api'
import { loggedOut } from '../auth/authSlice'
import './AdminPortal.css'

type AdminSection = 'overview' | 'escalations' | 'users' | 'knowledge' | 'reports' | 'audit'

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

function formatDate(value: string | null): string {
  if (!value) return '—'
  return new Date(value).toLocaleString()
}

function formatSize(size: number): string {
  if (size < 1024) return `${size} B`
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`
  return `${(size / (1024 * 1024)).toFixed(1)} MB`
}

function alertStateLabel(alert: GrafanaAlert): string {
  const names: Record<GrafanaAlert['state'], string> = {
    normal: 'Normal',
    pending: 'Pending',
    firing: 'Firing',
    recovering: 'Recovering',
    error: 'Error',
    no_data: 'No data',
    unknown: 'Unknown',
  }
  const count = alert.state === 'firing'
    ? alert.firing_count
    : alert.state === 'pending'
      ? alert.pending_count
      : 0
  return count > 0 ? `${names[alert.state]} · ${count}` : names[alert.state]
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat().format(value)
}

function formatLatency(value: number | null): string {
  return value === null ? '—' : `${Math.round(value).toLocaleString()} ms`
}

function formatOptionalNumber(value: number | null): string {
  return value === null ? '—' : formatNumber(value)
}

function formatCost(value: number | null): string {
  if (value === null) return 'Unavailable'

  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 4,
    maximumFractionDigits: 6,
  }).format(value)
}

function localDateBoundary(value: string, isEnd: boolean): string {
  if (!value) return ''
  const time = isEnd ? '23:59:59.999' : '00:00:00.000'
  return new Date(`${value}T${time}`).toISOString()
}

function QueueRow({
  item,
  selected,
  onSelect,
}: {
  item: AdminQueueItem
  selected: boolean
  onSelect: () => void
}) {
  return (
    <button
      aria-current={selected ? 'true' : undefined}
      className={selected ? 'admin-queue-row admin-queue-row-selected' : 'admin-queue-row'}
      onClick={onSelect}
      type="button"
    >
      <div className="admin-queue-row-top">
        <span>#{item.id.slice(0, 8)}</span>
        <span className={`admin-priority priority-${item.priority}`}>{item.priority}</span>
      </div>
      <strong>{item.subject}</strong>
      <span className="admin-queue-customer">
        {item.customer_name || item.customer_email}
      </span>
      <time dateTime={item.escalated_at ?? item.created_at}>
        {formatDate(item.escalated_at ?? item.created_at)}
      </time>
    </button>
  )
}

function EscalationsSection({
  queue,
  users,
  pendingActions,
  selectedId,
  onSelect,
  onAssigned,
}: {
  queue: AdminQueueItem[]
  users: AdminUser[]
  pendingActions: PendingAction[]
  selectedId: string | null
  onSelect: (ticketId: string) => void
  onAssigned: () => void
}) {
  const [assignTicket, assignState] = useAssignAdminTicketMutation()
  const [approveAction, approveState] = useApprovePendingActionMutation()
  const [rejectAction, rejectState] = useRejectPendingActionMutation()
  const [assigneeId, setAssigneeId] = useState('')
  const [adminNote, setAdminNote] = useState('')
  const [actionNotes, setActionNotes] = useState<Record<string, string>>({})
  const [busyActionId, setBusyActionId] = useState<string | null>(null)
  const [feedback, setFeedback] = useState('')
  const [error, setError] = useState('')
  const openPendingActions = pendingActions
    .filter((act) => act.status === 'pending')
    .sort((a, b) => Number(Boolean(b.staff_recommended)) - Number(Boolean(a.staff_recommended)))
  const activeStaff = users.filter(
    (user) => user.role === 'staff' && user.is_active,
  )
  const selected = queue.find((item) => item.id === selectedId) ?? null
  const selectedAction = selected
    ? pendingActions.find((act) => act.ticket_id === selected.id)
    : undefined

  async function assignSelected() {
    if (!selected || !assigneeId) return
    setError('')
    setFeedback('')

    try {
      await assignTicket({ ticketId: selected.id, assigneeId }).unwrap()
      setFeedback(`Ticket #${selected.id.slice(0, 8)} was assigned.`)
      setAssigneeId('')
      onAssigned()
    } catch (requestError) {
      setError(errorText(requestError, 'Could not assign this ticket.'))
    }
  }

  async function adminApproveSelected() {
    if (!selectedAction) return
    setError('')
    setFeedback('')
    try {
      const updated = await approveAction({
        actionId: selectedAction.id,
        decision_note: adminNote.trim() || undefined,
      }).unwrap()
      setAdminNote('')
      setFeedback(`Admin approved ${updated.action_type} on ${updated.order_number}.`)
      onAssigned()
    } catch (requestError) {
      setError(errorText(requestError, 'Could not approve this action.'))
    }
  }

  async function adminRejectSelected() {
    if (!selectedAction) return
    const trimmed = adminNote.trim()
    if (!trimmed) {
      setError('A decision note is required to reject an action.')
      return
    }
    setError('')
    setFeedback('')
    try {
      const updated = await rejectAction({
        actionId: selectedAction.id,
        decision_note: trimmed,
      }).unwrap()
      setAdminNote('')
      setFeedback(`Rejected ${updated.action_type} on ${updated.order_number}.`)
      onAssigned()
    } catch (requestError) {
      setError(errorText(requestError, 'Could not reject this action.'))
    }
  }

  async function decidePendingCard(action: PendingAction, kind: 'approve' | 'reject') {
    const note = (actionNotes[action.id] ?? '').trim()
    if (kind === 'reject' && !note) {
      setError('A decision note is required to reject an action.')
      return
    }
    setError('')
    setFeedback('')
    setBusyActionId(action.id)
    try {
      const updated =
        kind === 'approve'
          ? await approveAction({
              actionId: action.id,
              decision_note: note || undefined,
            }).unwrap()
          : await rejectAction({
              actionId: action.id,
              decision_note: note,
            }).unwrap()
      setActionNotes((prev) => {
        const next = { ...prev }
        delete next[action.id]
        return next
      })
      setFeedback(
        kind === 'approve'
          ? `Admin approved ${updated.action_type} on ${updated.order_number}.`
          : `Rejected ${updated.action_type} on ${updated.order_number}.`,
      )
      onAssigned()
    } catch (requestError) {
      setError(errorText(requestError, `Could not ${kind} this action.`))
    } finally {
      setBusyActionId(null)
    }
  }

  return (
    <section className="admin-workspace-card">
      <div className="admin-section-heading">
        <div>
          <p className="admin-eyebrow">Human support</p>
          <h2>Escalation queue</h2>
          <p>Review requests waiting for a staff member.</p>
        </div>
        <span className="admin-count-pill">{queue.length} waiting</span>
      </div>

      {feedback && <p className="admin-success" role="status">{feedback}</p>}
      {error && <p className="admin-error" role="alert">{error}</p>}

      <div className="admin-queue-layout">
        <div className="admin-queue-list">
          {queue.length === 0 ? (
            <div className="admin-empty-state">
              <span className="admin-empty-icon" aria-hidden="true">✓</span>
              <strong>Queue is clear</strong>
              <p>New requests that need human support will appear here.</p>
            </div>
          ) : (
            queue.map((item) => (
              <QueueRow
                item={item}
                key={item.id}
                onSelect={() => onSelect(item.id)}
                selected={selected?.id === item.id}
              />
            ))
          )}
        </div>

        <div className="admin-queue-detail">
          {selected ? (
            <>
              <div className="admin-queue-detail-heading">
                <p className="admin-eyebrow">Ticket · {selected.id.slice(0, 8)}</p>
                <h3>{selected.subject}</h3>
                <div className="admin-detail-tags">
                  <span className={`admin-priority priority-${selected.priority}`}>
                    {selected.priority} priority
                  </span>
                  {selected.escalation_reason && (
                    <span className="admin-reason">
                      {selected.escalation_reason.replaceAll('_', ' ')}
                    </span>
                  )}
                </div>
              </div>

              <div className="admin-info-block">
                <span>Customer</span>
                <strong>{selected.customer_name || 'Customer'}</strong>
                <a href={`mailto:${selected.customer_email}`}>{selected.customer_email}</a>
              </div>

              <div className="admin-info-block">
                <span>Request</span>
                <p>{selected.description}</p>
              </div>

              {selected.ai_summary && (
                <div className="admin-ai-summary">
                  <span>AI handoff summary</span>
                  <p>{selected.ai_summary}</p>
                </div>
              )}

              {selectedAction && (
                <div className="admin-action-card">
                  <span>
                    Pending write action · {selectedAction.action_type.toUpperCase()} ·{' '}
                    {selectedAction.order_number} ({selectedAction.order_currency}{' '}
                    {selectedAction.amount ?? '—'})
                  </span>
                  <p>
                    {selectedAction.order_items_summary} · Required approval:{' '}
                    <strong>{selectedAction.requires_approval_level}</strong> ·{' '}
                    {selectedAction.eligibility_reason_code}
                  </p>
                  {selectedAction.status === 'pending' && (
                    <div className="admin-direct-approval">
                      <textarea
                        maxLength={2000}
                        onChange={(event) => setAdminNote(event.target.value)}
                        placeholder="Decision note (optional for approve, required for reject)…"
                        rows={2}
                        value={adminNote}
                      />
                      <div className="admin-direct-buttons">
                        <button
                          className="admin-primary-button"
                          disabled={approveState.isLoading || rejectState.isLoading}
                          onClick={() => void adminApproveSelected()}
                          type="button"
                        >
                          {approveState.isLoading ? 'Executing…' : 'Approve directly (Admin)'}
                        </button>
                        <button
                          className="admin-reject-button"
                          disabled={approveState.isLoading || rejectState.isLoading}
                          onClick={() => void adminRejectSelected()}
                          type="button"
                        >
                          {rejectState.isLoading ? 'Rejecting…' : 'Reject'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="admin-assignment">
                <label htmlFor="ticket-assignee">Assign to active staff</label>
                <div className="admin-assignment-controls">
                  <select
                    id="ticket-assignee"
                    onChange={(event) => setAssigneeId(event.target.value)}
                    value={assigneeId}
                  >
                    <option value="">Choose a staff member</option>
                    {activeStaff.map((staff) => (
                      <option key={staff.id} value={staff.id}>
                        {staff.full_name || staff.email}
                      </option>
                    ))}
                  </select>
                  <button
                    className="admin-primary-button"
                    disabled={!assigneeId || assignState.isLoading}
                    onClick={() => void assignSelected()}
                    type="button"
                  >
                    {assignState.isLoading ? 'Assigning…' : 'Assign ticket'}
                  </button>
                </div>
                {activeStaff.length === 0 && (
                  <small>No active staff accounts are available. Activate or add one in Users.</small>
                )}
                {selectedAction?.requires_approval_level === 'admin' && (
                  <small>
                    This action exceeds the staff approval limit. Even if assigned to staff, you can approve it below under Pending order actions.
                  </small>
                )}
              </div>
            </>
          ) : (
            <div className="admin-detail-placeholder">
              <span aria-hidden="true">↖</span>
              <strong>Select an escalation</strong>
              <p>Review the customer request and choose an active staff member.</p>
            </div>
          )}
        </div>
      </div>

      <section className="admin-pending-actions-section" aria-label="Pending order actions">
        <div className="admin-pending-actions-heading">
          <div>
            <p className="admin-eyebrow">Write-action queue</p>
            <h3>Pending order actions ({openPendingActions.length})</h3>
            <p>Includes high-value actions requiring Admin approval even when the ticket is already assigned to staff.</p>
          </div>
        </div>

        {openPendingActions.length === 0 ? (
          <div className="admin-empty-state">
            <strong>No pending order actions</strong>
            <p>Customer refund and cancellation requests awaiting approval will appear here.</p>
          </div>
        ) : (
          <div className="admin-pending-actions-grid">
            {openPendingActions.map((act) => {
              const isBusy = busyActionId === act.id
              return (
                <article className="admin-action-card" key={act.id}>
                  <div className="admin-pending-action-top">
                    <span>
                      {act.action_type.toUpperCase()} · {act.order_number} ({act.order_currency}{' '}
                      {act.amount ?? '—'})
                    </span>
                    <div className="admin-pending-badges">
                      {act.staff_recommended && (
                        <span className="admin-approval-badge admin-staff-vetted">
                          Staff approved
                        </span>
                      )}
                      <span
                        className={
                          act.requires_approval_level === 'admin'
                            ? 'admin-approval-badge admin-approval-required'
                            : 'admin-approval-badge'
                        }
                      >
                        {act.requires_approval_level === 'admin'
                          ? 'Admin approval required'
                          : 'Staff or Admin'}
                      </span>
                    </div>
                  </div>
                  <p>
                    <strong>{act.customer_name || act.customer_email}</strong> ({act.customer_email}) ·{' '}
                    {act.order_items_summary}
                  </p>
                  <p>
                    Ticket status: <code>{act.ticket_status}</code> · Eligibility:{' '}
                    <code>{act.eligibility_reason_code}</code>
                  </p>
                  {act.staff_recommended && (
                    <p className="admin-staff-vetted-note">
                      ✓ Pre-approved by <strong>{act.staff_recommended_by || 'Staff'}</strong>
                      {act.staff_recommendation_note ? ` — "${act.staff_recommendation_note}"` : ''}
                    </p>
                  )}
                  <div className="admin-direct-approval">
                    <textarea
                      maxLength={2000}
                      onChange={(event) =>
                        setActionNotes((prev) => ({ ...prev, [act.id]: event.target.value }))
                      }
                      placeholder="Decision note (optional for approve, required for reject)…"
                      rows={2}
                      value={actionNotes[act.id] ?? ''}
                    />
                    <div className="admin-direct-buttons">
                      <button
                        className="admin-primary-button"
                        disabled={isBusy || approveState.isLoading || rejectState.isLoading}
                        onClick={() => void decidePendingCard(act, 'approve')}
                        type="button"
                      >
                        {isBusy && approveState.isLoading ? 'Executing…' : 'Approve & Execute'}
                      </button>
                      <button
                        className="admin-reject-button"
                        disabled={isBusy || approveState.isLoading || rejectState.isLoading}
                        onClick={() => void decidePendingCard(act, 'reject')}
                        type="button"
                      >
                        {isBusy && rejectState.isLoading ? 'Rejecting…' : 'Reject'}
                      </button>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </section>
    </section>
  )
}

function UsersSection({ users, currentUserId }: {
  users: AdminUser[]
  currentUserId: string | undefined
}) {
  const [updateUser] = useUpdateAdminUserMutation()
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const [savingId, setSavingId] = useState<string | null>(null)
  const [filter, setFilter] = useState<'all' | AdminUser['role']>('all')

  const visibleUsers = filter === 'all'
    ? users
    : users.filter((user) => user.role === filter)

  async function changeUser(
    user: AdminUser,
    changes: { role?: AdminUser['role']; is_active?: boolean },
  ) {
    setError('')
    setFeedback('')
    setSavingId(user.id)
    try {
      await updateUser({ userId: user.id, ...changes }).unwrap()
      setFeedback(`Updated ${user.full_name || user.email}.`)
    } catch (requestError) {
      setError(errorText(requestError, 'Could not update this user.'))
    } finally {
      setSavingId(null)
    }
  }

  return (
    <section className="admin-workspace-card">
      <div className="admin-section-heading admin-users-heading">
        <div>
          <p className="admin-eyebrow">Access and roles</p>
          <h2>User management</h2>
          <p>Manage account roles and active access.</p>
        </div>
        <label className="admin-filter-label">
          <span>Role</span>
          <select onChange={(event) => setFilter(event.target.value as typeof filter)} value={filter}>
            <option value="all">All roles</option>
            <option value="customer">Customer</option>
            <option value="staff">Staff</option>
            <option value="admin">Admin</option>
          </select>
        </label>
      </div>

      {error && <p className="admin-error" role="alert">{error}</p>}
      {feedback && <p className="admin-success" role="status">{feedback}</p>}

      <div className="admin-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>User</th>
              <th>Role</th>
              <th>Account status</th>
            </tr>
          </thead>
          <tbody>
            {visibleUsers.map((user) => {
              const isSelf = user.id === currentUserId
              const isSaving = savingId === user.id
              return (
                <tr key={user.id}>
                  <td>
                    <div className="admin-user-cell">
                      <span className="admin-user-avatar">
                        {(user.full_name || user.email).slice(0, 1).toUpperCase()}
                      </span>
                      <span>
                        <strong>{user.full_name || 'Unnamed user'}</strong>
                        <small>{user.email}{isSelf ? ' · You' : ''}</small>
                      </span>
                    </div>
                  </td>
                  <td>
                    <select
                      aria-label={`Role for ${user.email}`}
                      disabled={isSelf || isSaving}
                      onChange={(event) => void changeUser(user, {
                        role: event.target.value as AdminUser['role'],
                      })}
                      value={user.role}
                    >
                      <option value="customer">Customer</option>
                      <option value="staff">Staff</option>
                      <option value="admin">Admin</option>
                    </select>
                  </td>
                  <td>
                    <button
                      aria-label={`${user.is_active ? 'Deactivate' : 'Activate'} ${user.email}`}
                      className={user.is_active ? 'admin-user-status is-active' : 'admin-user-status is-inactive'}
                      disabled={isSelf || isSaving}
                      onClick={() => void changeUser(user, { is_active: !user.is_active })}
                      type="button"
                    >
                      <span /> {isSaving ? 'Saving…' : user.is_active ? 'Active' : 'Inactive'}
                    </button>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {visibleUsers.length === 0 && (
          <div className="admin-empty-state"><strong>No users in this role</strong></div>
        )}
      </div>
      <p className="admin-table-note">
        Your own role and account status are locked to prevent accidental loss of administrator access.
      </p>
    </section>
  )
}

function TurnUsageBreakdownTable({
  title,
  rows,
}: {
  title: string
  rows: TurnUsageGroup[]
}) {
  return (
    <div className="admin-turn-breakdown">
      <h3>{title}</h3>
      <div className="admin-table-wrap">
        <table className="admin-table admin-report-table admin-turn-usage-table">
          <thead>
            <tr>
              <th>Group</th><th>Turns</th><th>Total tokens</th>
              <th>P50 / P95 tokens</th><th>P50 / P95 latency</th><th>Est. cost</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.key}>
                <td><strong>{row.key.replaceAll('_', ' ')}</strong></td>
                <td>{formatNumber(row.turns)}</td>
                <td>{formatNumber(row.total_tokens)}</td>
                <td>
                  {formatOptionalNumber(row.p50_tokens_per_turn)} /{' '}
                  {formatOptionalNumber(row.p95_tokens_per_turn)}
                </td>
                <td>
                  {formatLatency(row.p50_latency_ms)} / {formatLatency(row.p95_latency_ms)}
                </td>
                <td>{formatCost(row.estimated_cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && (
          <div className="admin-empty-state">
            <strong>No turn data for this period</strong>
            <p>New chat turns will appear here after the migration is applied.</p>
          </div>
        )}
      </div>
    </div>
  )
}

function ReportsSection({
  staffRows,
  modelRows,
  turnUsage,
  isLoading,
  error,
  startDate,
  endDate,
  rangeInvalid,
  onDateChange,
  onClearDates,
}: {
  staffRows: StaffResolutionSummary[]
  modelRows: ModelUsageSummary[]
  turnUsage: TurnUsageReport | undefined
  isLoading: boolean
  error: unknown
  startDate: string
  endDate: string
  rangeInvalid: boolean
  onDateChange: (field: 'startDate' | 'endDate', value: string) => void
  onClearDates: () => void
}) {
  const resolvedCount = staffRows.reduce((total, row) => total + row.resolved_tickets, 0)
  const modelCalls = modelRows.reduce((total, row) => total + row.calls, 0)
  const tokenCount = modelRows.reduce((total, row) => total + row.total_tokens, 0)

  return (
    <div className="admin-reports">
      <section className="admin-report-filters" aria-label="Report date range">
        <div>
          <p className="admin-eyebrow">Reporting period</p>
          <span>Leave dates blank to see all recorded activity.</span>
        </div>
        <label>
          <span>From</span>
          <input
            max={endDate || undefined}
            onChange={(event) => onDateChange('startDate', event.target.value)}
            type="date"
            value={startDate}
          />
        </label>
        <label>
          <span>To</span>
          <input
            min={startDate || undefined}
            onChange={(event) => onDateChange('endDate', event.target.value)}
            type="date"
            value={endDate}
          />
        </label>
        {(startDate || endDate) && (
          <button className="admin-inline-link" onClick={onClearDates} type="button">
            Clear dates
          </button>
        )}
      </section>

      {rangeInvalid ? (
        <p className="admin-error" role="alert">Choose a start date on or before the end date.</p>
      ) : (
        <>
          <section className="admin-metric-grid admin-report-metrics" aria-label="Support reports summary">
        <div className="admin-metric-card">
          <span className="admin-metric-icon metric-green" aria-hidden="true">✓</span>
          <span className="admin-metric-label">Tickets resolved</span>
          <strong>{isLoading ? '—' : formatNumber(resolvedCount)}</strong>
          <small>Across the staff accounts shown below</small>
        </div>
        <div className="admin-metric-card">
          <span className="admin-metric-icon metric-blue" aria-hidden="true">↗</span>
          <span className="admin-metric-label">AI model calls</span>
          <strong>{isLoading ? '—' : formatNumber(modelCalls)}</strong>
          <small>Successful and failed provider calls</small>
        </div>
        <div className="admin-metric-card">
          <span className="admin-metric-icon metric-purple" aria-hidden="true">#</span>
          <span className="admin-metric-label">Tokens recorded</span>
          <strong>{isLoading ? '—' : formatNumber(tokenCount)}</strong>
          <small>Input and output tokens combined</small>
        </div>
      </section>

      {error !== undefined && error !== null && (
        <p className="admin-error" role="alert">
          {errorText(error, 'Could not load the admin reports.')}
        </p>
      )}

      {isLoading ? (
        <section className="admin-workspace-card" aria-live="polite">
          <p className="admin-report-loading">Loading support reports…</p>
        </section>
      ) : (
        <>
          <section className="admin-workspace-card">
            <div className="admin-section-heading">
              <div>
                <p className="admin-eyebrow">Team performance</p>
                <h2>Tickets resolved by staff</h2>
                <p>Resolved ticket totals for each staff account.</p>
              </div>
              <span className="admin-count-pill">{staffRows.length} staff</span>
            </div>
            <div className="admin-table-wrap">
              <table className="admin-table admin-report-table">
                <thead>
                  <tr><th>Staff member</th><th>Email</th><th>Resolved tickets</th></tr>
                </thead>
                <tbody>
                  {staffRows.map((row) => (
                    <tr key={row.staff_id}>
                      <td><strong>{row.staff_name || 'Unnamed staff member'}</strong></td>
                      <td>{row.email}</td>
                      <td><span className="admin-report-count">{formatNumber(row.resolved_tickets)}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {staffRows.length === 0 && !error && (
                <div className="admin-empty-state">
                  <strong>No staff resolution data yet</strong>
                  <p>Resolved tickets will appear here when available.</p>
                </div>
              )}
            </div>
          </section>

          <section className="admin-workspace-card">
            <div className="admin-section-heading">
              <div>
                <p className="admin-eyebrow">AI operations</p>
                <h2>Model usage</h2>
                <p>Calls, token counts, failures, average response time, and estimated cost by model and agent.</p>
              </div>
              <span className="admin-count-pill">{modelRows.length} model groups</span>
            </div>
            <div className="admin-table-wrap">
              <table className="admin-table admin-report-table admin-model-usage-table">
                <thead>
                  <tr>
                    <th>Model / provider</th><th>Agent</th><th>Calls</th>
                    <th>Failed</th><th>Input tokens</th><th>Output tokens</th>
                    <th>Total tokens</th><th>Avg. latency</th><th>Est. cost (USD)</th>
                  </tr>
                </thead>
                <tbody>
                  {modelRows.map((row) => (
                    <tr key={`${row.provider}-${row.model_name}-${row.agent_name}`}>
                      <td>
                        <strong>{row.model_name}</strong>
                        <small className="admin-report-subline">{row.provider}</small>
                      </td>
                      <td>{row.agent_name}</td>
                      <td>{formatNumber(row.calls)}</td>
                      <td>{formatNumber(row.failed_calls)}</td>
                      <td>{formatNumber(row.input_tokens)}</td>
                      <td>{formatNumber(row.output_tokens)}</td>
                      <td><span className="admin-report-count">{formatNumber(row.total_tokens)}</span></td>
                      <td>{formatLatency(row.average_latency_ms)}</td>
                      <td>{formatCost(row.estimated_cost_usd)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {modelRows.length === 0 && !error && (
                <div className="admin-empty-state">
                  <strong>No model usage recorded yet</strong>
                  <p>Usage will appear after the system records AI provider calls.</p>
                </div>
              )}
            </div>
            {modelRows.some((row) => row.calls_without_usage > 0) && (
              <p className="admin-table-note">
                Some calls did not return token usage. Token totals include only usage reported by the provider.
              </p>
            )}
            <p className="admin-table-note">
              Cost is estimated using the configured standard token rates. It is unavailable when usage is incomplete or a model rate is not configured; cached-input discounts are not included.
            </p>
          </section>

          <section className="admin-workspace-card">
            <div className="admin-section-heading">
              <div>
                <p className="admin-eyebrow">Turn-level operations</p>
                <h2>Usage by chat turn</h2>
                <p>Token and latency percentiles, estimated cost, route, and handoff outcome.</p>
              </div>
              <span className="admin-count-pill">
                {formatNumber(turnUsage?.overall.turns ?? 0)} turns
              </span>
            </div>
            {turnUsage ? (
              <>
                <div className="admin-metric-grid admin-turn-metrics">
                  <div className="admin-metric-card">
                    <span className="admin-metric-label">Estimated total cost</span>
                    <strong>{formatCost(turnUsage.overall.estimated_cost_usd)}</strong>
                    <small>Across turns in the selected period</small>
                  </div>
                  <div className="admin-metric-card">
                    <span className="admin-metric-label">Tokens per turn · P50 / P95</span>
                    <strong>
                      {formatOptionalNumber(turnUsage.overall.p50_tokens_per_turn)} /{' '}
                      {formatOptionalNumber(turnUsage.overall.p95_tokens_per_turn)}
                    </strong>
                    <small>
                      {formatNumber(turnUsage.overall.turns_with_complete_usage)} turns with complete usage
                    </small>
                  </div>
                  <div className="admin-metric-card">
                    <span className="admin-metric-label">Turn latency · P50 / P95</span>
                    <strong>
                      {formatLatency(turnUsage.overall.p50_latency_ms)} /{' '}
                      {formatLatency(turnUsage.overall.p95_latency_ms)}
                    </strong>
                    <small>End-to-end chat graph latency</small>
                  </div>
                </div>
                <div className="admin-turn-breakdowns">
                  <TurnUsageBreakdownTable title="By route" rows={turnUsage.by_route} />
                  <TurnUsageBreakdownTable title="By outcome" rows={turnUsage.by_outcome} />
                </div>
                <p className="admin-table-note">
                  Route groups use the router’s broad route labels. “No handoff” means the turn did not escalate; it is not a correctness score. Token percentiles use turns with complete provider usage. Cost is unavailable if a turn has missing usage or an unconfigured model rate.
                </p>
              </>
            ) : (
              <div className="admin-empty-state">
                <strong>No turn data for this period</strong>
                <p>New turns will appear after the database migration is applied.</p>
              </div>
            )}
          </section>
        </>
      )}
        </>
      )}
    </div>
  )
}

function DocumentStatus({ status }: { status: KnowledgeDocument['status'] }) {
  return <span className={`admin-document-status document-${status}`}>{status}</span>
}

function DocumentsSection({ documents }: { documents: KnowledgeDocument[] }) {
  const [upload, uploadState] = useUploadAdminDocumentMutation()
  const [reindex, reindexState] = useReindexAdminDocumentMutation()
  const [file, setFile] = useState<File | null>(null)
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const [reindexingId, setReindexingId] = useState<string | null>(null)

  async function chooseFile(event: ChangeEvent<HTMLInputElement>) {
    setFile(event.target.files?.[0] ?? null)
    setError('')
    setFeedback('')
  }

  async function uploadDocument() {
    if (!file) return
    setError('')
    setFeedback('')
    try {
      await upload(file).unwrap()
      setFeedback(`${file.name} uploaded and queued for processing.`)
      setFile(null)
      const picker = document.getElementById('knowledge-upload') as HTMLInputElement | null
      if (picker) picker.value = ''
    } catch (requestError) {
      setError(errorText(requestError, 'Could not upload this document.'))
    }
  }

  async function reindexDocument(item: KnowledgeDocument) {
    setError('')
    setFeedback('')
    setReindexingId(item.id)
    try {
      await reindex(item.id).unwrap()
      setFeedback(`Reindexing queued for ${item.filename}.`)
    } catch (requestError) {
      setError(errorText(requestError, `Could not reindex ${item.filename}.`))
    } finally {
      setReindexingId(null)
    }
  }

  return (
    <section className="admin-workspace-card">
      <div className="admin-section-heading">
        <div>
          <p className="admin-eyebrow">Knowledge base</p>
          <h2>Documents</h2>
          <p>Upload and monitor the files used to answer customer questions.</p>
        </div>
        <span className="admin-count-pill">{documents.length} files</span>
      </div>

      <div className="admin-upload-panel">
        <div className="admin-upload-icon" aria-hidden="true">↑</div>
        <div className="admin-upload-copy">
          <strong>Add a knowledge document</strong>
          <p>Supported formats: PDF, TXT, DOCX, and Markdown.</p>
        </div>
        <label className="admin-file-picker" htmlFor="knowledge-upload">
          Choose file
        </label>
        <input
          accept=".pdf,.txt,.docx,.md"
          className="admin-file-input"
          id="knowledge-upload"
          onChange={(event) => void chooseFile(event)}
          type="file"
        />
      </div>

      {file && (
        <div className="admin-selected-file">
          <span>{file.name} · {formatSize(file.size)}</span>
          <button
            className="admin-primary-button"
            disabled={uploadState.isLoading}
            onClick={() => void uploadDocument()}
            type="button"
          >
            {uploadState.isLoading ? 'Uploading…' : 'Upload and process'}
          </button>
        </div>
      )}
      {error && <p className="admin-error" role="alert">{error}</p>}
      {feedback && <p className="admin-success" role="status">{feedback}</p>}

      <div className="admin-table-wrap admin-documents-table-wrap">
        <table className="admin-table admin-documents-table">
          <thead>
            <tr>
              <th>Document</th>
              <th>Status</th>
              <th>Chunks</th>
              <th>Updated</th>
              <th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {documents.map((item) => (
              <tr key={item.id}>
                <td>
                  <div className="admin-document-cell">
                    <span className="admin-document-icon">{item.file_type.toUpperCase()}</span>
                    <span>
                      <strong>{item.filename}</strong>
                      <small>{formatSize(item.size_bytes)}</small>
                      {item.error_message && <em>{item.error_message}</em>}
                    </span>
                  </div>
                </td>
                <td><DocumentStatus status={item.status} /></td>
                <td>{item.chunk_count}</td>
                <td>{new Date(item.updated_at).toLocaleDateString()}</td>
                <td>
                  <button
                    className="admin-reindex-button"
                    disabled={item.status === 'processing' || reindexState.isLoading}
                    onClick={() => void reindexDocument(item)}
                    type="button"
                  >
                    {reindexingId === item.id ? 'Queueing…' : 'Reindex'}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {documents.length === 0 && (
          <div className="admin-empty-state">
            <strong>No documents yet</strong>
            <p>Upload a policy or support guide to add it to the knowledge base.</p>
          </div>
        )}
      </div>
    </section>
  )
}

function AuditAndPolicySection({
  auditLogs,
  policies,
  isLoading,
  error,
  entityType,
  actorRole,
  actionFilter,
  startDate,
  endDate,
  onFilterChange,
  onClear,
  onRefresh,
}: {
  auditLogs: AuditLogEntry[]
  policies: RefundPolicySummary[]
  isLoading: boolean
  error: unknown
  entityType: string
  actorRole: string
  actionFilter: string
  startDate: string
  endDate: string
  onFilterChange: (
    field: 'entityType' | 'actorRole' | 'actionFilter' | 'startDate' | 'endDate',
    value: string,
  ) => void
  onClear: () => void
  onRefresh: () => void
}) {
  return (
    <div className="admin-reports">
      <section className="admin-workspace-card">
        <div className="admin-section-heading">
          <div>
            <p className="admin-eyebrow">Deterministic policy & limits</p>
            <h2>Active refund & cancellation rules</h2>
            <p>Enforced by backend code on every tool request and execution.</p>
          </div>
          <span className="admin-count-pill">{policies.length} policies</span>
        </div>

        <div className="admin-policy-grid">
          {policies.map((policy) => (
            <article className="admin-policy-card" key={policy.id}>
              <div className="admin-policy-top">
                <strong>{policy.name}</strong>
                <span className={policy.is_active ? 'admin-user-status is-active' : 'admin-user-status is-inactive'}>
                  <span /> {policy.is_active ? 'Active' : 'Inactive'}
                </span>
              </div>
              <p>Refund window: <strong>{policy.refund_window_days} days</strong></p>
              <p>
                Staff approval limit:{' '}
                <strong>{policy.currency} {policy.effective_staff_approval_limit}</strong>
                {' '} (above requires Admin)
              </p>
              <p>Refundable statuses: <code>{policy.allow_refund_statuses.join(', ')}</code></p>
              <p>Cancellable statuses: <code>{policy.allow_cancel_statuses.join(', ')}</code></p>
            </article>
          ))}
        </div>
      </section>

      <section className="admin-workspace-card">
        <div className="admin-section-heading">
          <div>
            <p className="admin-eyebrow">Append-only security trail</p>
            <h2>Audit log</h2>
            <p>Every order access check, eligibility result, approval, rejection, execution, and denial.</p>
          </div>
          <div className="admin-alert-actions">
            <button className="admin-inline-link" onClick={onRefresh} type="button">
              Refresh
            </button>
            {(entityType || actorRole || actionFilter || startDate || endDate) && (
              <button className="admin-inline-link" onClick={onClear} type="button">
                Clear filters
              </button>
            )}
          </div>
        </div>

        <div className="admin-audit-filters">
          <label>
            <span>Entity type</span>
            <select
              onChange={(event) => onFilterChange('entityType', event.target.value)}
              value={entityType}
            >
              <option value="">All entities</option>
              <option value="order">Order</option>
              <option value="pending_action">Pending action</option>
              <option value="customer">Customer</option>
              <option value="tool">Tool</option>
            </select>
          </label>
          <label>
            <span>Actor role</span>
            <select
              onChange={(event) => onFilterChange('actorRole', event.target.value)}
              value={actorRole}
            >
              <option value="">All roles</option>
              <option value="customer">Customer</option>
              <option value="staff">Staff</option>
              <option value="admin">Admin</option>
            </select>
          </label>
          <label>
            <span>Action</span>
            <input
              onChange={(event) => onFilterChange('actionFilter', event.target.value)}
              placeholder="e.g. approval_limit_exceeded"
              type="text"
              value={actionFilter}
            />
          </label>
          <label>
            <span>From</span>
            <input
              max={endDate || undefined}
              onChange={(event) => onFilterChange('startDate', event.target.value)}
              type="date"
              value={startDate}
            />
          </label>
          <label>
            <span>To</span>
            <input
              min={startDate || undefined}
              onChange={(event) => onFilterChange('endDate', event.target.value)}
              type="date"
              value={endDate}
            />
          </label>
        </div>

        {error !== undefined && error !== null && (
          <p className="admin-error" role="alert">
            {errorText(error, 'Could not load audit logs.')}
          </p>
        )}

        <div className="admin-table-wrap">
          <table className="admin-table admin-report-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Actor role</th>
                <th>Action</th>
                <th>Entity</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {auditLogs.map((row) => (
                <tr key={row.id}>
                  <td>{formatDate(row.created_at)}</td>
                  <td><strong>{row.actor_role}</strong></td>
                  <td><code>{row.action}</code></td>
                  <td>{row.entity_type} · <code>{row.entity_id.slice(0, 18)}</code></td>
                  <td className="admin-audit-payload">{JSON.stringify(row.payload)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!isLoading && auditLogs.length === 0 && (
            <div className="admin-empty-state">
              <strong>No matching audit entries</strong>
              <p>Try clearing filters or triggering an order/action workflow.</p>
            </div>
          )}
        </div>
      </section>
    </div>
  )
}

export default function AdminPortal() {
  const dispatch = useDispatch<AppDispatch>()
  const navigate = useNavigate()
  const user = useSelector((state: RootState) => state.auth.user)
  const [section, setSection] = useState<AdminSection>('overview')
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null)
  const [reportStartDate, setReportStartDate] = useState('')
  const [reportEndDate, setReportEndDate] = useState('')
  const [auditEntityType, setAuditEntityType] = useState('')
  const [auditActorRole, setAuditActorRole] = useState('')
  const [auditActionFilter, setAuditActionFilter] = useState('')
  const [auditStartDate, setAuditStartDate] = useState('')
  const [auditEndDate, setAuditEndDate] = useState('')
  const rangeInvalid = Boolean(
    reportStartDate && reportEndDate && reportStartDate > reportEndDate,
  )
  const auditRangeInvalid = Boolean(
    auditStartDate && auditEndDate && auditStartDate > auditEndDate,
  )
  const reportRange = {
    startAt: localDateBoundary(reportStartDate, false),
    endAt: localDateBoundary(reportEndDate, true),
  }
  const queueQuery = useGetAdminQueueQuery()
  const pendingActionsQuery = useGetStaffPendingActionsQuery(undefined, {
    skip: section !== 'escalations' && section !== 'overview',
  })
  const usersQuery = useGetAdminUsersQuery()
  const documentsQuery = useGetAdminDocumentsQuery()
  const auditLogsQuery = useGetAdminAuditLogsQuery(
    {
      entityType: auditEntityType || undefined,
      actorRole: auditActorRole || undefined,
      action: auditActionFilter.trim() || undefined,
      startAt: localDateBoundary(auditStartDate, false) || undefined,
      endAt: localDateBoundary(auditEndDate, true) || undefined,
    },
    { skip: section !== 'audit' || auditRangeInvalid },
  )
  const refundPoliciesQuery = useGetAdminRefundPoliciesQuery(undefined, {
    skip: section !== 'audit',
  })
  const staffResolutionsQuery = useGetAdminStaffResolutionsQuery(reportRange, {
    skip: section !== 'reports' || rangeInvalid,
  })
  const modelUsageQuery = useGetAdminModelUsageQuery(reportRange, {
    skip: section !== 'reports' || rangeInvalid,
  })
  const turnUsageQuery = useGetAdminTurnUsageQuery(reportRange, {
    skip: section !== 'reports' || rangeInvalid,
  })
  const grafanaAlertsQuery = useGetAdminGrafanaAlertsQuery(undefined, {
    skip: section !== 'overview',
    pollingInterval: 60_000,
    refetchOnFocus: true,
  })

  const queue = queueQuery.data ?? []
  const users = usersQuery.data ?? []
  const documents = documentsQuery.data ?? []
  const activeStaffCount = users.filter(
    (item) => item.role === 'staff' && item.is_active,
  ).length
  const readyDocuments = documents.filter((item) => item.status === 'ready').length

  async function logOut() {
    const revoked = await logout()
    if (!revoked) {
      console.warn('Server did not confirm that the session was revoked.')
    }
    dispatch(loggedOut())
    dispatch(supportApi.util.resetApiState())
    navigate('/login')
  }

  function goTo(nextSection: AdminSection) {
    setSection(nextSection)
  }

  const pageTitle: Record<AdminSection, string> = {
    overview: 'Workspace overview',
    escalations: 'Escalation queue',
    users: 'User management',
    knowledge: 'Knowledge documents',
    reports: 'Support reports',
    audit: 'Audit log & policies',
  }

  return (
    <div className="admin-layout">
      <aside className="admin-sidebar">
        <div className="admin-brand">
          <span className="admin-brand-mark">S</span>
          <span>Support<span>AI</span></span>
        </div>
        <p className="admin-sidebar-label">ADMINISTRATION</p>
        <nav aria-label="Admin navigation" className="admin-nav">
          <button
            className={section === 'overview' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('overview')}
            type="button"
          ><span aria-hidden="true">⌂</span> Overview</button>
          <button
            className={section === 'escalations' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('escalations')}
            type="button"
          ><span aria-hidden="true">▤</span> Escalations
            {queue.length > 0 && <b>{queue.length}</b>}
          </button>
          <button
            className={section === 'users' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('users')}
            type="button"
          ><span aria-hidden="true">♙</span> Users</button>
          <button
            className={section === 'knowledge' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('knowledge')}
            type="button"
          ><span aria-hidden="true">▧</span> Knowledge base</button>
          <button
            className={section === 'reports' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('reports')}
            type="button"
          ><span aria-hidden="true">▥</span> Reports</button>
          <button
            className={section === 'audit' ? 'admin-nav-item admin-nav-active' : 'admin-nav-item'}
            onClick={() => goTo('audit')}
            type="button"
          ><span aria-hidden="true">⛨</span> Audit & Policy</button>
        </nav>

        <div className="admin-sidebar-bottom">
          <div className="admin-account">
            <span className="admin-account-avatar">
              {(user?.full_name || user?.email || 'A').slice(0, 1).toUpperCase()}
            </span>
            <span>
              <strong>{user?.full_name || 'Administrator'}</strong>
              <small>{user?.email}</small>
            </span>
          </div>
          <button className="admin-signout" onClick={logOut} type="button">
            <span aria-hidden="true">↪</span> Sign out
          </button>
        </div>
      </aside>

      <main className="admin-main">
        <header className="admin-header">
          <div>
            <p className="admin-eyebrow">SUPPORTAI · ADMIN</p>
            <h1>{pageTitle[section]}</h1>
          </div>
          <span className="admin-secure-label"><i /> Admin access</span>
        </header>

        <div className="admin-content">
          {section === 'overview' && (
            <>
              <section className="admin-welcome-banner">
                <div>
                  <p>OPERATIONS</p>
                  <h2>Keep support running smoothly.</h2>
                  <span>Review escalations, manage access, and keep your knowledge current.</span>
                </div>
                <span className="admin-banner-mark" aria-hidden="true">✦</span>
              </section>

              <section className="admin-metric-grid" aria-label="Workspace summary">
                <button className="admin-metric-card" onClick={() => goTo('escalations')}>
                  <span className="admin-metric-icon metric-blue">▤</span>
                  <span className="admin-metric-label">Waiting for assignment</span>
                  <strong>{queueQuery.isLoading ? '—' : queue.length}</strong>
                  <small>Escalated requests in the queue</small>
                </button>
                <button className="admin-metric-card" onClick={() => goTo('users')}>
                  <span className="admin-metric-icon metric-green">♙</span>
                  <span className="admin-metric-label">Active staff</span>
                  <strong>{usersQuery.isLoading ? '—' : activeStaffCount}</strong>
                  <small>Available support team accounts</small>
                </button>
                <button className="admin-metric-card" onClick={() => goTo('knowledge')}>
                  <span className="admin-metric-icon metric-purple">▧</span>
                  <span className="admin-metric-label">Ready documents</span>
                  <strong>{documentsQuery.isLoading ? '—' : readyDocuments}</strong>
                  <small>Documents ready for retrieval</small>
                </button>
              </section>

              <section className="admin-overview-lower">
                <div className="admin-overview-card">
                  <div className="admin-overview-card-heading">
                    <div>
                      <p className="admin-eyebrow">Needs attention</p>
                      <h3>Escalations</h3>
                    </div>
                    <button className="admin-inline-link" onClick={() => goTo('escalations')}>
                      Open queue →
                    </button>
                  </div>
                  {queue.slice(0, 3).map((item) => (
                    <button
                      className="admin-mini-row"
                      key={item.id}
                      onClick={() => {
                        setSelectedTicketId(item.id)
                        goTo('escalations')
                      }}
                    >
                      <span className="admin-mini-dot" />
                      <span><strong>{item.subject}</strong><small>{item.customer_email}</small></span>
                      <span className={`admin-priority priority-${item.priority}`}>{item.priority}</span>
                    </button>
                  ))}
                  {!queueQuery.isLoading && queue.length === 0 && (
                    <p className="admin-overview-empty">There are no tickets waiting for assignment.</p>
                  )}
                </div>

                <div className="admin-overview-card admin-quick-links">
                  <p className="admin-eyebrow">Quick actions</p>
                  <h3>Manage your workspace</h3>
                  <button onClick={() => goTo('knowledge')}><span>＋</span> Upload a support document <b>→</b></button>
                  <button onClick={() => goTo('users')}><span>♙</span> Review user access <b>→</b></button>
                  <button onClick={() => goTo('escalations')}><span>▤</span> Assign an escalated ticket <b>→</b></button>
                </div>
              </section>

              <section className="admin-overview-card admin-alerts-card" aria-labelledby="admin-alerts-title">
                <div className="admin-overview-card-heading">
                  <div>
                    <p className="admin-eyebrow">System health</p>
                    <h3 id="admin-alerts-title">Grafana alerts</h3>
                  </div>
                  <div className="admin-alert-actions">
                    <button
                      className="admin-inline-link"
                      onClick={() => grafanaAlertsQuery.refetch()}
                      type="button"
                    >
                      Refresh
                    </button>
                    {grafanaAlertsQuery.data?.grafana_url && (
                      <a
                        className="admin-inline-link"
                        href={`${grafanaAlertsQuery.data.grafana_url}/alerting/list`}
                        rel="noreferrer"
                        target="_blank"
                      >
                        Open Grafana ↗
                      </a>
                    )}
                  </div>
                </div>

                {grafanaAlertsQuery.isLoading && (
                  <p className="admin-overview-empty">Checking current alert status…</p>
                )}
                {grafanaAlertsQuery.isError && (
                  <p className="admin-alert-message admin-alert-message-error" role="alert">
                    Grafana alert status is unavailable. Check that Grafana is running and the backend token is valid.
                  </p>
                )}
                {grafanaAlertsQuery.data && !grafanaAlertsQuery.data.configured && (
                  <p className="admin-alert-message">
                    Add a read-only <code>GRAFANA_API_TOKEN</code> to the backend environment to show alert status here.
                  </p>
                )}
                {grafanaAlertsQuery.data?.configured && grafanaAlertsQuery.data.available && (
                  <>
                    <p className="admin-alert-last-checked">
                      Last checked {formatDate(grafanaAlertsQuery.data.checked_at)}
                    </p>
                    {grafanaAlertsQuery.data.alerts.length === 0 ? (
                      <p className="admin-overview-empty">Grafana has no alert rules yet.</p>
                    ) : (
                      <div className="admin-alert-list">
                        {grafanaAlertsQuery.data.alerts.map((alert) => (
                          <div className="admin-alert-row" key={alert.uid || alert.title}>
                            <div className="admin-alert-copy">
                              <strong>{alert.title}</strong>
                              <small>
                                {alert.health ? `Health: ${alert.health}` : 'Health not reported'}
                                {alert.last_evaluation_time
                                  ? ` · Evaluated ${formatDate(alert.last_evaluation_time)}`
                                  : ''}
                              </small>
                              {alert.last_error && (
                                <small className="admin-alert-error-detail">{alert.last_error}</small>
                              )}
                            </div>
                            <span className={`admin-alert-state alert-state-${alert.state}`}>
                              {alertStateLabel(alert)}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </section>
            </>
          )}

          {section === 'escalations' && (
            <EscalationsSection
              key="escalations"
              onAssigned={() => setSelectedTicketId(null)}
              onSelect={setSelectedTicketId}
              pendingActions={pendingActionsQuery.data ?? []}
              queue={queue}
              selectedId={queue.some((item) => item.id === selectedTicketId)
                ? selectedTicketId
                : queue[0]?.id ?? null}
              users={users}
            />
          )}

          {section === 'users' && (
            <UsersSection currentUserId={user?.id} users={users} />
          )}

          {section === 'knowledge' && <DocumentsSection documents={documents} />}

          {section === 'reports' && (
            <ReportsSection
              error={staffResolutionsQuery.error || modelUsageQuery.error || turnUsageQuery.error}
              endDate={reportEndDate}
              isLoading={
                staffResolutionsQuery.isFetching ||
                modelUsageQuery.isFetching ||
                turnUsageQuery.isFetching
              }
              modelRows={modelUsageQuery.currentData ?? []}
              turnUsage={turnUsageQuery.currentData}
              onClearDates={() => {
                setReportStartDate('')
                setReportEndDate('')
              }}
              onDateChange={(field, value) => {
                if (field === 'startDate') setReportStartDate(value)
                else setReportEndDate(value)
              }}
              rangeInvalid={rangeInvalid}
              startDate={reportStartDate}
              staffRows={staffResolutionsQuery.currentData ?? []}
            />
          )}

          {section === 'audit' && (
            <AuditAndPolicySection
              actionFilter={auditActionFilter}
              actorRole={auditActorRole}
              auditLogs={auditLogsQuery.currentData ?? []}
              endDate={auditEndDate}
              entityType={auditEntityType}
              error={auditLogsQuery.error || refundPoliciesQuery.error}
              isLoading={auditLogsQuery.isFetching || refundPoliciesQuery.isFetching}
              onClear={() => {
                setAuditEntityType('')
                setAuditActorRole('')
                setAuditActionFilter('')
                setAuditStartDate('')
                setAuditEndDate('')
              }}
              onFilterChange={(field, value) => {
                if (field === 'entityType') setAuditEntityType(value)
                else if (field === 'actorRole') setAuditActorRole(value)
                else if (field === 'actionFilter') setAuditActionFilter(value)
                else if (field === 'startDate') setAuditStartDate(value)
                else setAuditEndDate(value)
              }}
              onRefresh={() => {
                void auditLogsQuery.refetch()
                void refundPoliciesQuery.refetch()
              }}
              policies={refundPoliciesQuery.currentData ?? []}
              startDate={auditStartDate}
            />
          )}

          {(queueQuery.error || usersQuery.error || documentsQuery.error) && (
            <p className="admin-error" role="alert">
              {errorText(
                queueQuery.error || usersQuery.error || documentsQuery.error,
                'Some workspace information could not be loaded.',
              )}
            </p>
          )}
        </div>
      </main>
    </div>
  )
}
