import { useState, type FormEvent } from 'react'
import { useDispatch, useSelector } from 'react-redux'
import { useNavigate } from 'react-router'
import type { AppDispatch, RootState } from '../../app/store'
import {
  supportApi,
  useCreateChatSessionMutation,
  useAddCustomerTicketCommentMutation,
  useCreateTicketMutation,
  useGetChatMessagesQuery,
  useGetMyOrdersQuery,
  useGetMyPendingActionsQuery,
  useGetTicketCommentsQuery,
  useGetTicketsQuery,
  useSendChatMessageMutation,
  type ChatMessage,
  type CustomerOrder,
  type PendingAction,
  type SupportTicket,
} from '../../app/services/supportApi'
import { logout } from '../../api'
import { loggedOut } from '../auth/authSlice'
import './CustomerPortal.css'

type PortalSection = 'overview' | 'chat' | 'orders' | 'tickets'

function getErrorMessage(error: unknown, fallback: string): string {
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

function TicketList({
  tickets,
  actionsByTicket,
  onOpenTicket,
}: {
  tickets: SupportTicket[]
  actionsByTicket?: Map<string, PendingAction>
  onOpenTicket?: (ticketId: string) => void
}) {
  if (tickets.length === 0) {
    return (
      <div className="empty-state">
        <span className="empty-state-icon" aria-hidden="true">◎</span>
        <h3>No tickets yet</h3>
        <p>If you need help from the support team, create a ticket here.</p>
      </div>
    )
  }

  return (
    <div className="ticket-list">
      {tickets.map((ticket) => {
        const linkedAction = actionsByTicket?.get(ticket.id)
        return (
          <article className="ticket-row" key={ticket.id}>
            <div className="ticket-main">
              <span className="ticket-number">
                Ticket {ticket.id.slice(0, 8)}
                {ticket.ticket_type === 'action_request' ? ' · Action request' : ''}
              </span>
              <h3>{ticket.subject}</h3>
              <p>{new Date(ticket.created_at).toLocaleDateString()}</p>
            </div>
            <div className="ticket-meta">
              {linkedAction && (
                <span className={`action-pill action-${linkedAction.status}`}>
                  {linkedAction.action_type}: {linkedAction.status}
                </span>
              )}
              <span className={`status-pill status-${ticket.status}`}>
                {ticket.status.replaceAll('_', ' ')}
              </span>
              <span className={`priority-label priority-${ticket.priority}`}>
                {ticket.priority} priority
              </span>
              {onOpenTicket && (
                <button
                  className="ticket-open-button"
                  onClick={() => onOpenTicket(ticket.id)}
                  type="button"
                >
                  View conversation →
                </button>
              )}
            </div>
          </article>
        )
      })}
    </div>
  )
}

function TicketsSection({
  tickets,
  actionsByTicket,
  initialTicketId,
  onBackToList,
}: {
  tickets: SupportTicket[]
  actionsByTicket: Map<string, PendingAction>
  initialTicketId: string | null
  onBackToList: () => void
}) {
  const user = useSelector((state: RootState) => state.auth.user)
  const [createTicket, createState] = useCreateTicketMutation()
  const [addComment, commentState] = useAddCustomerTicketCommentMutation()
  const [subject, setSubject] = useState('')
  const [description, setDescription] = useState('')
  const [formOpen, setFormOpen] = useState(false)
  const [success, setSuccess] = useState('')
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(initialTicketId)
  const [replyDraft, setReplyDraft] = useState('')
  const [replyError, setReplyError] = useState('')
  const selectedTicket = tickets.find((ticket) => ticket.id === selectedTicketId)
  const selectedAction = selectedTicket ? actionsByTicket.get(selectedTicket.id) : undefined
  const {
    data: comments = [],
    isLoading: commentsLoading,
    isFetching: commentsFetching,
    error: commentsError,
    refetch: refetchComments,
  } = useGetTicketCommentsQuery(selectedTicketId ?? '', {
    skip: !selectedTicketId,
    refetchOnMountOrArgChange: true,
  })

  async function submitTicket(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSuccess('')

    try {
      await createTicket({ subject, description }).unwrap()
      setSubject('')
      setDescription('')
      setFormOpen(false)
      setSuccess('Your ticket was created.')
    } catch {
      // Show the API error below the form.
    }
  }

  async function submitReply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedTicketId || !replyDraft.trim()) return

    setReplyError('')
    try {
      await addComment({
        ticketId: selectedTicketId,
        body: replyDraft.trim(),
      }).unwrap()
      setReplyDraft('')
    } catch (requestError) {
      setReplyError(getErrorMessage(requestError, 'Could not send your reply.'))
    }
  }

  return (
    <section className="content-card">
      {selectedTicket ? (
        <>
          <div className="section-heading ticket-detail-heading">
            <div>
              <button
                className="ticket-back-link"
                onClick={() => {
                  setSelectedTicketId(null)
                  onBackToList()
                }}
                type="button"
              >
                ← Back to tickets
              </button>
              <p className="eyebrow">Ticket · {selectedTicket.id.slice(0, 8)}</p>
              <h2>{selectedTicket.subject}</h2>
            </div>
            <span className={`status-pill status-${selectedTicket.status}`}>
              {selectedTicket.status.replaceAll('_', ' ')}
            </span>
          </div>

          <div className="ticket-description-card">
            <p className="eyebrow">Your request</p>
            <p>{selectedTicket.description}</p>
          </div>

          {selectedAction && (
            <div className="ticket-action-card" aria-label="Requested action status">
              <div>
                <p className="eyebrow">Order action · {selectedAction.order_number}</p>
                <strong>
                  {selectedAction.action_type.toUpperCase()} · {selectedAction.order_currency}{' '}
                  {selectedAction.amount ?? '—'}
                </strong>
                {selectedAction.decision_note && (
                  <small>Decision note: {selectedAction.decision_note}</small>
                )}
              </div>
              <span className={`action-pill action-${selectedAction.status}`}>
                {selectedAction.status}
              </span>
            </div>
          )}

          <section className="customer-conversation">
            <div className="conversation-heading">
              <div>
                <p className="eyebrow">Ticket updates</p>
                <h3>Conversation</h3>
              </div>
              <div className="conversation-tools">
                <span>{comments.length} {comments.length === 1 ? 'message' : 'messages'}</span>
                <button
                  className="conversation-refresh"
                  disabled={commentsFetching}
                  onClick={() => void refetchComments()}
                  type="button"
                >
                  {commentsFetching ? 'Refreshing…' : 'Refresh'}
                </button>
              </div>
            </div>

            {commentsLoading ? (
              <p className="loading-message">Loading ticket conversation…</p>
            ) : commentsError ? (
              <p className="form-error" role="alert">
                {getErrorMessage(commentsError, 'Could not load the conversation.')}
              </p>
            ) : comments.length === 0 ? (
              <div className="conversation-empty">
                <p>No messages from the support team yet.</p>
                <span>When a staff member replies, it will appear here.</span>
              </div>
            ) : (
              <div className="ticket-comments">
                {comments.map((comment) => {
                  const isCustomer = comment.author_id === user?.id
                  return (
                    <article
                      className={isCustomer ? 'ticket-comment ticket-comment-customer' : 'ticket-comment'}
                      key={comment.id}
                    >
                      <div className="ticket-comment-meta">
                        <strong>{isCustomer ? 'You' : 'Support team'}</strong>
                        <time dateTime={comment.created_at}>
                          {new Date(comment.created_at).toLocaleString()}
                        </time>
                      </div>
                      <p>{comment.body}</p>
                    </article>
                  )
                })}
              </div>
            )}
          </section>

          {selectedTicket.status !== 'closed' && selectedTicket.status !== 'resolved' ? (
            <form className="customer-reply-form" onSubmit={submitReply}>
              <label htmlFor="customer-ticket-reply">Reply to support</label>
              <textarea
                id="customer-ticket-reply"
                maxLength={10000}
                onChange={(event) => setReplyDraft(event.target.value)}
                placeholder="Add a message to this ticket…"
                required
                rows={3}
                value={replyDraft}
              />
              {replyError && <p className="form-error" role="alert">{replyError}</p>}
              <button
                className="button button-primary"
                disabled={commentState.isLoading || !replyDraft.trim()}
                type="submit"
              >
                {commentState.isLoading ? 'Sending…' : 'Send reply'}
              </button>
            </form>
          ) : (
            <p className="conversation-closed-note">
              This ticket is {selectedTicket.status}. It can no longer receive replies.
            </p>
          )}
        </>
      ) : (
        <>
          <div className="section-heading">
            <div>
              <p className="eyebrow">Support requests</p>
              <h2>Your tickets</h2>
            </div>
            <button
              className="button button-primary"
              onClick={() => setFormOpen((open) => !open)}
              type="button"
            >
              {formOpen ? 'Close form' : 'Create a ticket'}
            </button>
          </div>

      {formOpen && (
        <form className="ticket-form" onSubmit={submitTicket}>
          <label>
            Subject
            <input
              maxLength={200}
              minLength={3}
              onChange={(event) => setSubject(event.target.value)}
              placeholder="Briefly describe what you need help with"
              required
              value={subject}
            />
          </label>
          <label>
            Details
            <textarea
              maxLength={10000}
              minLength={3}
              onChange={(event) => setDescription(event.target.value)}
              placeholder="Add any details that will help our team"
              required
              rows={5}
              value={description}
            />
          </label>
          {createState.error && (
            <p className="form-error" role="alert">
              {getErrorMessage(createState.error, 'Could not create the ticket.')}
            </p>
          )}
          <button className="button button-primary" disabled={createState.isLoading}>
            {createState.isLoading ? 'Creating…' : 'Send to support'}
          </button>
        </form>
      )}

      {success && <p className="success-message" role="status">{success}</p>}
      <TicketList
        tickets={tickets}
        actionsByTicket={actionsByTicket}
        onOpenTicket={setSelectedTicketId}
      />
      </>
      )}
    </section>
  )
}

function ChatSection({ pendingActions }: { pendingActions: PendingAction[] }) {
  const dispatch = useDispatch<AppDispatch>()
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [createSession, sessionState] = useCreateChatSessionMutation()
  const [sendMessage, sendState] = useSendChatMessageMutation()
  const {
    data: messages = [],
    isLoading: messagesLoading,
    refetch,
  } = useGetChatMessagesQuery(sessionId ?? '', { skip: !sessionId })

  async function startChat() {
    setError('')
    try {
      const session = await createSession().unwrap()
      setSessionId(session.id)
    } catch (requestError) {
      setError(getErrorMessage(requestError, 'Could not start a chat.'))
    }
  }

  async function submitMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!sessionId || !draft.trim()) return

    const content = draft.trim()
    setDraft('')
    setError('')

    try {
      const turn = await sendMessage({ sessionId, content }).unwrap()
      dispatch(
        supportApi.util.updateQueryData('getChatMessages', sessionId, (items) => {
          items.push(turn.user_message, turn.assistant_message)
        }),
      )
    } catch (requestError) {
      setDraft(content)
      setError(getErrorMessage(requestError, 'Your message could not be sent.'))
      void refetch()
    }
  }

  return (
    <section className="content-card chat-card">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Support assistant</p>
          <h2>Ask a question</h2>
          <p className="section-description">
            Ask about support policies or request help from the team.
          </p>
        </div>
        {sessionId && (
          <button className="button button-secondary" onClick={startChat} type="button">
            New conversation
          </button>
        )}
      </div>

      {!sessionId ? (
        <div className="chat-welcome">
          <div className="chat-welcome-icon" aria-hidden="true">✦</div>
          <h3>How can we help?</h3>
          <p>Start a conversation and ask a question about the support documents.</p>
          <button
            className="button button-primary"
            disabled={sessionState.isLoading}
            onClick={startChat}
            type="button"
          >
            {sessionState.isLoading ? 'Starting…' : 'Start a conversation'}
          </button>
        </div>
      ) : (
        <>
          <div aria-live="polite" className="chat-messages">
            {messagesLoading ? (
              <p className="loading-message">Loading conversation…</p>
            ) : messages.length === 0 ? (
              <p className="loading-message">Ask your first question to get started.</p>
            ) : (
              messages.map((message) => (
                <ChatBubble key={message.id} message={message} />
              ))
            )}
            {sendState.isLoading && (
              <p className="loading-message assistant-thinking">
                SupportAI is preparing a reply…
              </p>
            )}
          </div>
          <form className="chat-composer" onSubmit={submitMessage}>
            <textarea
              aria-label="Your message"
              maxLength={8000}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="Write your question…"
              required
              rows={2}
              value={draft}
            />
            <button
              className="button button-primary"
              disabled={sendState.isLoading || !draft.trim()}
            >
              {sendState.isLoading ? 'Sending…' : 'Send'}
            </button>
          </form>
        </>
      )}

      {error && <p className="form-error" role="alert">{error}</p>}

      {pendingActions.length > 0 && (
        <div className="chat-action-strip" aria-label="Order action updates">
          <p className="eyebrow">Order action status</p>
          <div className="chat-action-pills">
            {pendingActions.slice(0, 4).map((act) => (
              <div className="chat-action-item" key={act.id}>
                <span>
                  <strong>{act.order_number}</strong> · {act.action_type}
                </span>
                <span className={`action-pill action-${act.status}`}>
                  {act.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

function ChatBubble({ message }: { message: ChatMessage }) {
  return (
    <article className={`chat-message chat-message-${message.role}`}>
      <p className="chat-author">{message.role === 'user' ? 'You' : 'SupportAI'}</p>
      <p className="chat-message-content">{message.content}</p>
      {message.citations?.length ? (
        <div className="citation-list" aria-label="Sources">
          {message.citations.map((citation, index) => (
            <span className="citation-chip" key={`${citation.reference ?? 'source'}-${index}`}>
              {citation.reference ?? citation.source ?? 'Source'}
              {citation.page ? ` · page ${citation.page}` : ''}
            </span>
          ))}
        </div>
      ) : null}
    </article>
  )
}

function formatMoney(currency: string, amount: string): string {
  const numeric = Number(amount)
  if (!Number.isFinite(numeric)) return `${currency} ${amount}`
  try {
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency,
      maximumFractionDigits: 2,
    }).format(numeric)
  } catch {
    return `${currency} ${numeric.toFixed(2)}`
  }
}

function OrdersSection({
  orders,
  isLoading,
  error,
}: {
  orders: CustomerOrder[]
  isLoading: boolean
  error: unknown
}) {
  return (
    <section className="content-card">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Order history</p>
          <h2>My orders</h2>
          <p className="section-description">
            Check delivery status, tracking numbers, and refund or cancellation state.
          </p>
        </div>
        <span className="nav-count">{orders.length}</span>
      </div>

      {error ? (
        <p className="form-error" role="alert">
          {getErrorMessage(error, 'Could not load your orders.')}
        </p>
      ) : isLoading ? (
        <p className="loading-message">Loading your orders…</p>
      ) : orders.length === 0 ? (
        <div className="empty-state">
          <span className="empty-state-icon" aria-hidden="true">◎</span>
          <h3>No orders yet</h3>
          <p>Orders associated with your customer profile will appear here.</p>
        </div>
      ) : (
        <div className="ticket-list">
          {orders.map((order) => (
            <article className="ticket-row order-row" key={order.id}>
              <div className="ticket-main">
                <span className="ticket-number">{order.order_number}</span>
                <h3>
                  {order.items.length > 0
                    ? order.items.map((item) => `${item.product_name} × ${item.quantity}`).join(', ')
                    : 'Order items'}
                </h3>
                <p className="order-subline">
                  Placed {new Date(order.placed_at).toLocaleDateString()}
                  {order.delivered_at
                    ? ` · Delivered ${new Date(order.delivered_at).toLocaleDateString()}`
                    : ''}
                  {order.shipment?.tracking_number
                    ? ` · ${order.shipment.carrier} (${order.shipment.tracking_number})`
                    : ''}
                </p>
              </div>
              <div className="ticket-meta">
                <strong className="order-total">
                  {formatMoney(order.currency, order.total_amount)}
                </strong>
                <span className={`status-pill status-${order.status}`}>
                  {order.status.replaceAll('_', ' ')}
                </span>
                {order.pending_action_status && order.pending_action_type && (
                  <span className="order-action-note">
                    {order.pending_action_type}: {order.pending_action_status}
                  </span>
                )}
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  )
}

export default function CustomerPortal() {
  const dispatch = useDispatch<AppDispatch>()
  const navigate = useNavigate()
  const user = useSelector((state: RootState) => state.auth.user)
  const [section, setSection] = useState<PortalSection>('overview')
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null)
  const { data: tickets = [], isLoading, error } = useGetTicketsQuery()
  const {
    data: orders = [],
    isLoading: ordersLoading,
    error: ordersError,
  } = useGetMyOrdersQuery()
  const { data: myActions = [] } = useGetMyPendingActionsQuery()
  const actionsByTicket = new Map<string, PendingAction>(
    myActions.map((act) => [act.ticket_id, act]),
  )
  const activeCount = tickets.filter(
    (ticket) => ticket.status !== 'resolved' && ticket.status !== 'closed',
  ).length

  async function logOut() {
    const revoked = await logout()
    if (!revoked) {
      console.warn('Server did not confirm that the session was revoked.')
    }
    dispatch(loggedOut())
    dispatch(supportApi.util.resetApiState())
    navigate('/login')
  }

  const greeting = user?.full_name?.split(' ')[0] || 'there'

  return (
    <div className="customer-layout">
      <aside className="customer-sidebar">
        <button className="brand" onClick={() => setSection('overview')}>
          <span className="brand-mark">S</span>
          <span>Support<span className="brand-light">AI</span></span>
        </button>

        <p className="sidebar-label">WORKSPACE</p>
        <nav aria-label="Customer navigation" className="customer-nav">
          <button
            className={section === 'overview' ? 'nav-item nav-item-active' : 'nav-item'}
            onClick={() => setSection('overview')}
          >
            <span aria-hidden="true">⌂</span> Overview
          </button>
          <button
            className={section === 'chat' ? 'nav-item nav-item-active' : 'nav-item'}
            onClick={() => setSection('chat')}
          >
            <span aria-hidden="true">◌</span> Ask support
          </button>
          <button
            className={section === 'orders' ? 'nav-item nav-item-active' : 'nav-item'}
            onClick={() => setSection('orders')}
          >
            <span aria-hidden="true">◫</span> My orders
            {orders.length > 0 && <span className="nav-count">{orders.length}</span>}
          </button>
          <button
            className={section === 'tickets' ? 'nav-item nav-item-active' : 'nav-item'}
            onClick={() => setSection('tickets')}
          >
            <span aria-hidden="true">▤</span> My tickets
            {activeCount > 0 && <span className="nav-count">{activeCount}</span>}
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="account-card">
            <span className="account-avatar">
              {(user?.full_name || user?.email || 'C').slice(0, 1).toUpperCase()}
            </span>
            <span className="account-copy">
              <strong>{user?.full_name || 'Customer'}</strong>
              <small>{user?.email}</small>
            </span>
          </div>
          <button className="nav-item logout-button" onClick={logOut}>
            <span aria-hidden="true">↪</span> Sign out
          </button>
        </div>
      </aside>

      <main className="customer-main">
        <header className="customer-header">
          <div>
            <p className="eyebrow">Customer workspace</p>
            <h1>
              {section === 'overview'
                ? `Welcome back, ${greeting}`
                : section === 'chat'
                  ? 'Ask support'
                  : section === 'orders'
                    ? 'My orders'
                    : 'My tickets'}
            </h1>
          </div>
          <span className="secure-label"><span aria-hidden="true">●</span> Secure support</span>
        </header>

        <div className="customer-content">
          {error && (
            <p className="form-error" role="alert">
              {getErrorMessage(error, 'Could not load your tickets.')}
            </p>
          )}

          {section === 'overview' && (
            <>
              <section className="welcome-panel">
                <div>
                  <p className="eyebrow">Here to help</p>
                  <h2>What can we help you with today?</h2>
                  <p>Find a quick answer or send a request to the support team.</p>
                  <div className="welcome-actions">
                    <button className="button button-light" onClick={() => setSection('chat')}>
                      Ask a question <span aria-hidden="true">→</span>
                    </button>
                    <button className="button button-outline-light" onClick={() => setSection('tickets')}>
                      View your tickets
                    </button>
                  </div>
                </div>
                <div aria-hidden="true" className="welcome-decoration">✦</div>
              </section>

              <section className="summary-grid" aria-label="Ticket summary">
                <article className="summary-card">
                  <span className="summary-icon summary-icon-blue">▤</span>
                  <span className="summary-label">All tickets</span>
                  <strong>{isLoading ? '—' : tickets.length}</strong>
                  <small>Requests you have submitted</small>
                </article>
                <article className="summary-card">
                  <span className="summary-icon summary-icon-green">◷</span>
                  <span className="summary-label">In progress</span>
                  <strong>{isLoading ? '—' : activeCount}</strong>
                  <small>Waiting for a support update</small>
                </article>
                <article className="summary-card summary-card-action">
                  <span className="summary-icon summary-icon-purple">✦</span>
                  <span className="summary-label">Need an answer?</span>
                  <strong className="summary-action-title">Ask SupportAI</strong>
                  <button className="text-link" onClick={() => setSection('chat')}>
                    Start a conversation <span aria-hidden="true">→</span>
                  </button>
                </article>
              </section>

              <section className="content-card overview-tickets">
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">Recent activity</p>
                    <h2>Recent tickets</h2>
                  </div>
                  <button className="text-link" onClick={() => setSection('tickets')}>
                    View all <span aria-hidden="true">→</span>
                  </button>
                </div>
                {isLoading ? (
                  <p className="loading-message">Loading your tickets…</p>
                ) : (
                    <TicketList
                      actionsByTicket={actionsByTicket}
                      onOpenTicket={(ticketId) => {
                        setSelectedTicketId(ticketId)
                        setSection('tickets')
                      }}
                      tickets={tickets.slice(0, 3)}
                    />
                )}
              </section>
            </>
          )}

          {section === 'chat' && <ChatSection pendingActions={myActions} />}
          {section === 'orders' && (
            <OrdersSection
              orders={orders}
              isLoading={ordersLoading}
              error={ordersError}
            />
          )}
          {section === 'tickets' && (
            <TicketsSection
              key={selectedTicketId ?? 'ticket-list'}
              actionsByTicket={actionsByTicket}
              initialTicketId={selectedTicketId}
              onBackToList={() => setSelectedTicketId(null)}
              tickets={tickets}
            />
          )}
        </div>
      </main>
    </div>
  )
}
