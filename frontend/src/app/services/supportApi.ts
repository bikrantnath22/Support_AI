import { createApi, fetchBaseQuery } from '@reduxjs/toolkit/query/react'

export type OrderStatus = 'placed' | 'shipped' | 'delivered' | 'cancelled' | 'refunded'

export type CustomerOrderItem = {
  id: string
  sku: string
  product_name: string
  quantity: number
  unit_price: string
}

export type CustomerOrderShipment = {
  carrier: string
  tracking_number: string
  status: string
  shipped_at: string | null
  delivered_at: string | null
}

export type CustomerOrder = {
  id: string
  order_number: string
  status: OrderStatus
  currency: string
  total_amount: string
  placed_at: string
  delivered_at: string | null
  items: CustomerOrderItem[]
  shipment: CustomerOrderShipment | null
  pending_action_status: string | null
  pending_action_type: string | null
}

export type TicketStatus =
  | 'open'
  | 'pending_assignment'
  | 'in_progress'
  | 'waiting_customer'
  | 'resolved'
  | 'closed'

export type TicketPriority = 'low' | 'medium' | 'high' | 'urgent'

export type TicketType = 'general' | 'action_request'

export type SupportTicket = {
  id: string
  customer_id?: string
  assignee_id?: string | null
  subject: string
  description: string
  ticket_type?: TicketType
  status: TicketStatus
  priority: TicketPriority
  created_at: string
  updated_at: string
}

export type PendingActionStatus =
  | 'pending'
  | 'approved'
  | 'rejected'
  | 'executed'
  | 'failed'
  | 'expired'

export type PendingAction = {
  id: string
  ticket_id: string
  customer_id: string
  order_id: string
  action_type: 'refund' | 'cancel'
  amount: string | null
  status: PendingActionStatus
  idempotency_key: string
  requested_by: string
  decided_by: string | null
  decided_at: string | null
  decision_note: string | null
  result: Record<string, unknown> | null
  created_at: string
  order_number: string
  order_status: string
  order_currency: string
  order_items_summary: string
  customer_email: string
  customer_name: string | null
  ticket_subject: string
  ticket_status: string
  assignee_id: string | null
  eligibility_eligible: boolean
  eligibility_reason_code: string
  eligibility_reason_message: string
  requires_approval_level: string
  staff_recommended?: boolean
  staff_recommended_by?: string | null
  staff_recommended_at?: string | null
  staff_recommendation_note?: string | null
}

export type AuditLogEntry = {
  id: string
  actor_user_id: string | null
  actor_role: string
  action: string
  entity_type: string
  entity_id: string
  payload: Record<string, unknown>
  created_at: string
}

export type RefundPolicySummary = {
  id: string
  name: string
  refund_window_days: number
  staff_approval_limit: string
  allow_refund_statuses: string[]
  allow_cancel_statuses: string[]
  is_active: boolean
  effective_staff_approval_limit: string
  currency: string
}

export type ChatSession = {
  id: string
  ticket_id: string | null
  status: string
  created_at: string
}

export type ChatMessage = {
  id: string
  session_id: string
  role: 'user' | 'assistant'
  content: string
  citations: Array<{
    reference?: string
    source?: string
    page?: number | null
  }> | null
  created_at: string
}

export type ChatTurn = {
  user_message: ChatMessage
  assistant_message: ChatMessage
}

export type SupportComment = {
  id: string
  ticket_id: string
  author_id: string
  body: string
  is_internal: boolean
  created_at: string
}

export type TicketEvent = {
  id: string
  event_type: string
  actor_type: string
  actor_id: string | null
  from_value: string | null
  to_value: string | null
  note: string | null
  created_at: string
}

export type StaffTicketDetail = {
  id: string
  subject: string
  description: string
  ticket_type?: TicketType
  status: TicketStatus
  priority: TicketPriority
  customer_id: string
  customer_email: string
  customer_name: string | null
  assignee_id: string | null
  escalation_reason: string | null
  ai_summary: string | null
  escalated_at: string | null
  created_at: string
  updated_at: string
  comments: SupportComment[]
  events: TicketEvent[]
}

export type AdminQueueItem = {
  id: string
  subject: string
  description: string
  ticket_type?: TicketType
  priority: TicketPriority
  customer_id: string
  customer_email: string
  customer_name: string | null
  escalation_reason: string | null
  ai_summary: string | null
  escalated_at: string | null
  created_at: string
}

export type AdminUser = {
  id: string
  email: string
  full_name: string | null
  role: 'customer' | 'staff' | 'admin'
  is_active: boolean
}

export type KnowledgeDocument = {
  id: string
  filename: string
  file_type: string
  size_bytes: number
  status: 'uploaded' | 'processing' | 'ready' | 'failed'
  error_message: string | null
  chunk_count: number
  uploaded_by: string
  created_at: string
  updated_at: string
}

export type StaffResolutionSummary = {
  staff_id: string
  staff_name: string | null
  email: string
  resolved_tickets: number
}

export type ModelUsageSummary = {
  provider: string
  model_name: string
  agent_name: string
  calls: number
  successful_calls: number
  failed_calls: number
  calls_with_usage: number
  calls_without_usage: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  average_latency_ms: number | null
  estimated_cost_usd: number | null
}

export type TurnUsageGroup = {
  key: string
  turns: number
  turns_with_complete_usage: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
  p50_tokens_per_turn: number | null
  p95_tokens_per_turn: number | null
  p50_latency_ms: number | null
  p95_latency_ms: number | null
  estimated_cost_usd: number | null
}

export type TurnUsageReport = {
  overall: TurnUsageGroup
  by_route: TurnUsageGroup[]
  by_outcome: TurnUsageGroup[]
}

export type GrafanaAlert = {
  uid: string
  title: string
  state: 'normal' | 'pending' | 'firing' | 'recovering' | 'error' | 'no_data' | 'unknown'
  health: string | null
  last_evaluation_time: string | null
  last_error: string | null
  firing_count: number
  pending_count: number
}

export type GrafanaAlertReport = {
  configured: boolean
  available: boolean
  checked_at: string
  grafana_url: string | null
  alerts: GrafanaAlert[]
}

type AdminAnalyticsRange = {
  startAt: string
  endAt: string
}

function analyticsUrl(path: string, range: AdminAnalyticsRange): string {
  const params = new URLSearchParams()
  if (range.startAt) params.set('start_at', range.startAt)
  if (range.endAt) params.set('end_at', range.endAt)
  const query = params.toString()
  return query ? `${path}?${query}` : path
}

export const supportApi = createApi({
  reducerPath: 'supportApi',
  baseQuery: fetchBaseQuery({
    baseUrl: '/api',
    prepareHeaders: (headers, { getState }) => {
      const state = getState() as { auth: { accessToken: string | null } }
      if (state.auth.accessToken) {
        headers.set('Authorization', `Bearer ${state.auth.accessToken}`)
      }
      return headers
    },
  }),
  tagTypes: [
    'Ticket',
    'Order',
    'PendingAction',
    'AuditLog',
    'StaffTicket',
    'TicketComments',
    'AdminQueue',
    'AdminUser',
    'Document',
  ],
  endpoints: (builder) => ({
    getMyOrders: builder.query<CustomerOrder[], void>({
      query: () => '/orders?limit=50',
      providesTags: (orders) =>
        orders
          ? [
              ...orders.map(({ id }) => ({ type: 'Order' as const, id })),
              { type: 'Order', id: 'LIST' },
            ]
          : [{ type: 'Order', id: 'LIST' }],
    }),
    getTickets: builder.query<SupportTicket[], void>({
      query: () => '/tickets?limit=100',
      providesTags: (tickets) =>
        tickets
          ? [
              ...tickets.map(({ id }) => ({ type: 'Ticket' as const, id })),
              { type: 'Ticket', id: 'LIST' },
            ]
          : [{ type: 'Ticket', id: 'LIST' }],
    }),
    getAssignedTickets: builder.query<SupportTicket[], void>({
      query: () => '/tickets?assignee=me&limit=100',
      providesTags: (tickets) =>
        tickets
          ? [
              ...tickets.map(({ id }) => ({ type: 'Ticket' as const, id })),
              { type: 'Ticket', id: 'ASSIGNED' },
            ]
          : [{ type: 'Ticket', id: 'ASSIGNED' }],
    }),
    createTicket: builder.mutation<
      SupportTicket,
      { subject: string; description: string }
    >({
      query: (body) => ({ url: '/tickets', method: 'POST', body }),
      invalidatesTags: [{ type: 'Ticket', id: 'LIST' }],
    }),
    createChatSession: builder.mutation<ChatSession, void>({
      query: () => ({ url: '/chat/sessions', method: 'POST', body: {} }),
    }),
    getChatMessages: builder.query<ChatMessage[], string>({
      query: (sessionId) => `/chat/sessions/${sessionId}/messages`,
    }),
    sendChatMessage: builder.mutation<
      ChatTurn,
      { sessionId: string; content: string }
    >({
      query: ({ sessionId, content }) => ({
        url: `/chat/sessions/${sessionId}/messages`,
        method: 'POST',
        body: { content },
      }),
      invalidatesTags: [
        { type: 'Ticket', id: 'LIST' },
        { type: 'Order', id: 'LIST' },
        { type: 'PendingAction', id: 'MY' },
      ],
    }),
    getMyPendingActions: builder.query<PendingAction[], void>({
      query: () => '/pending-actions/my',
      providesTags: (actions) =>
        actions
          ? [
              ...actions.map(({ id }) => ({ type: 'PendingAction' as const, id })),
              { type: 'PendingAction', id: 'MY' },
            ]
          : [{ type: 'PendingAction', id: 'MY' }],
    }),
    getStaffPendingActions: builder.query<PendingAction[], void>({
      query: () => '/staff/pending-actions?limit=100',
      providesTags: (actions) =>
        actions
          ? [
              ...actions.map(({ id }) => ({ type: 'PendingAction' as const, id })),
              { type: 'PendingAction', id: 'STAFF' },
            ]
          : [{ type: 'PendingAction', id: 'STAFF' }],
    }),
    approvePendingAction: builder.mutation<
      PendingAction,
      { actionId: string; decision_note?: string }
    >({
      query: ({ actionId, decision_note }) => ({
        url: `/pending-actions/${actionId}/approve`,
        method: 'POST',
        body: { decision_note: decision_note ?? null },
      }),
      invalidatesTags: (_result, _error, { actionId }) => [
        { type: 'PendingAction', id: actionId },
        { type: 'PendingAction', id: 'STAFF' },
        { type: 'PendingAction', id: 'MY' },
        { type: 'Ticket', id: 'LIST' },
        { type: 'Ticket', id: 'ASSIGNED' },
        { type: 'StaffTicket' },
        { type: 'AdminQueue', id: 'LIST' },
        { type: 'Order', id: 'LIST' },
        { type: 'AuditLog', id: 'LIST' },
      ],
      async onQueryStarted(_arg, { dispatch, queryFulfilled }) {
        try {
          await queryFulfilled
        } catch {
          dispatch(
            supportApi.util.invalidateTags([
              { type: 'PendingAction', id: 'STAFF' },
              { type: 'StaffTicket' },
              { type: 'Ticket', id: 'ASSIGNED' },
            ]),
          )
        }
      },
    }),
    recommendPendingAction: builder.mutation<
      PendingAction,
      { actionId: string; decision_note?: string }
    >({
      query: ({ actionId, decision_note }) => ({
        url: `/pending-actions/${actionId}/recommend`,
        method: 'POST',
        body: { decision_note: decision_note ?? null },
      }),
      invalidatesTags: (_result, _error, { actionId }) => [
        { type: 'PendingAction', id: actionId },
        { type: 'PendingAction', id: 'STAFF' },
        { type: 'StaffTicket' },
        { type: 'AdminQueue', id: 'LIST' },
        { type: 'AuditLog', id: 'LIST' },
      ],
    }),
    rejectPendingAction: builder.mutation<
      PendingAction,
      { actionId: string; decision_note: string }
    >({
      query: ({ actionId, decision_note }) => ({
        url: `/pending-actions/${actionId}/reject`,
        method: 'POST',
        body: { decision_note },
      }),
      invalidatesTags: (_result, _error, { actionId }) => [
        { type: 'PendingAction', id: actionId },
        { type: 'PendingAction', id: 'STAFF' },
        { type: 'PendingAction', id: 'MY' },
        { type: 'Ticket', id: 'LIST' },
        { type: 'Ticket', id: 'ASSIGNED' },
        { type: 'StaffTicket' },
        { type: 'AdminQueue', id: 'LIST' },
        { type: 'Order', id: 'LIST' },
        { type: 'AuditLog', id: 'LIST' },
      ],
    }),
    getAdminAuditLogs: builder.query<
      AuditLogEntry[],
      { entityType?: string; actorRole?: string; action?: string; startAt?: string; endAt?: string }
    >({
      query: (filters) => {
        const params = new URLSearchParams()
        if (filters.entityType) params.set('entity_type', filters.entityType)
        if (filters.actorRole) params.set('actor_role', filters.actorRole)
        if (filters.action) params.set('action', filters.action)
        if (filters.startAt) params.set('start_at', filters.startAt)
        if (filters.endAt) params.set('end_at', filters.endAt)
        const qs = params.toString()
        return qs ? `/admin/audit-logs?${qs}` : '/admin/audit-logs'
      },
      providesTags: [{ type: 'AuditLog', id: 'LIST' }],
    }),
    getAdminRefundPolicies: builder.query<RefundPolicySummary[], void>({
      query: () => '/admin/refund-policies',
    }),
    getStaffTicket: builder.query<StaffTicketDetail, string>({
      query: (ticketId) => `/staff/tickets/${ticketId}`,
      providesTags: (_result, _error, ticketId) => [
        { type: 'StaffTicket', id: ticketId },
      ],
    }),
    addTicketComment: builder.mutation<
      SupportComment,
      { ticketId: string; body: string; is_internal: boolean }
    >({
      query: ({ ticketId, ...body }) => ({
        url: `/tickets/${ticketId}/comments`,
        method: 'POST',
        body,
      }),
      invalidatesTags: (_result, _error, { ticketId }) => [
        { type: 'StaffTicket', id: ticketId },
        { type: 'TicketComments', id: ticketId },
      ],
    }),
    getTicketComments: builder.query<SupportComment[], string>({
      query: (ticketId) => `/tickets/${ticketId}/comments`,
      providesTags: (_result, _error, ticketId) => [
        { type: 'TicketComments', id: ticketId },
      ],
    }),
    addCustomerTicketComment: builder.mutation<
      SupportComment,
      { ticketId: string; body: string }
    >({
      query: ({ ticketId, body }) => ({
        url: `/tickets/${ticketId}/comments`,
        method: 'POST',
        body: { body, is_internal: false },
      }),
      invalidatesTags: (_result, _error, { ticketId }) => [
        { type: 'TicketComments', id: ticketId },
        { type: 'StaffTicket', id: ticketId },
      ],
    }),
    resolveStaffTicket: builder.mutation<SupportTicket, string>({
      query: (ticketId) => ({
        url: `/staff/tickets/${ticketId}/resolve`,
        method: 'POST',
      }),
      invalidatesTags: (_result, _error, ticketId) => [
        { type: 'Ticket', id: ticketId },
        { type: 'Ticket', id: 'ASSIGNED' },
        { type: 'StaffTicket', id: ticketId },
      ],
    }),
    getAdminQueue: builder.query<AdminQueueItem[], void>({
      query: () => '/admin/queue?limit=100',
      providesTags: (items) =>
        items
          ? [
              ...items.map(({ id }) => ({ type: 'AdminQueue' as const, id })),
              { type: 'AdminQueue', id: 'LIST' },
            ]
          : [{ type: 'AdminQueue', id: 'LIST' }],
    }),
    getAdminUsers: builder.query<AdminUser[], void>({
      query: () => '/admin/users?limit=200',
      providesTags: (users) =>
        users
          ? [
              ...users.map(({ id }) => ({ type: 'AdminUser' as const, id })),
              { type: 'AdminUser', id: 'LIST' },
            ]
          : [{ type: 'AdminUser', id: 'LIST' }],
    }),
    updateAdminUser: builder.mutation<
      AdminUser,
      { userId: string; role?: AdminUser['role']; is_active?: boolean }
    >({
      query: ({ userId, ...body }) => ({
        url: `/admin/users/${userId}`,
        method: 'PATCH',
        body,
      }),
      invalidatesTags: (_result, _error, { userId }) => [
        { type: 'AdminUser', id: userId },
        { type: 'AdminUser', id: 'LIST' },
      ],
    }),
    assignAdminTicket: builder.mutation<
      SupportTicket,
      { ticketId: string; assigneeId: string }
    >({
      query: ({ ticketId, assigneeId }) => ({
        url: `/admin/tickets/${ticketId}/assign`,
        method: 'POST',
        body: { assignee_id: assigneeId },
      }),
      invalidatesTags: (_result, _error, { ticketId }) => [
        { type: 'AdminQueue', id: ticketId },
        { type: 'AdminQueue', id: 'LIST' },
        { type: 'PendingAction', id: 'STAFF' },
        { type: 'Ticket', id: 'ASSIGNED' },
        { type: 'StaffTicket', id: ticketId },
      ],
    }),
    getAdminDocuments: builder.query<KnowledgeDocument[], void>({
      query: () => '/admin/documents?limit=100',
      providesTags: (documents) =>
        documents
          ? [
              ...documents.map(({ id }) => ({ type: 'Document' as const, id })),
              { type: 'Document', id: 'LIST' },
            ]
          : [{ type: 'Document', id: 'LIST' }],
    }),
    getAdminStaffResolutions: builder.query<StaffResolutionSummary[], AdminAnalyticsRange>({
      query: (range) => analyticsUrl('/admin/analytics/staff-resolutions', range),
    }),
    getAdminModelUsage: builder.query<ModelUsageSummary[], AdminAnalyticsRange>({
      query: (range) => analyticsUrl('/admin/analytics/model-usage', range),
    }),
    getAdminTurnUsage: builder.query<TurnUsageReport, AdminAnalyticsRange>({
      query: (range) => analyticsUrl('/admin/analytics/turn-usage', range),
    }),
    getAdminGrafanaAlerts: builder.query<GrafanaAlertReport, void>({
      query: () => '/admin/analytics/grafana-alerts',
    }),
    uploadAdminDocument: builder.mutation<KnowledgeDocument, File>({
      query: (file) => {
        const body = new FormData()
        body.append('file', file)
        return {
          url: '/admin/documents',
          method: 'POST',
          body,
        }
      },
      invalidatesTags: [{ type: 'Document', id: 'LIST' }],
    }),
    reindexAdminDocument: builder.mutation<KnowledgeDocument, string>({
      query: (documentId) => ({
        url: `/admin/documents/${documentId}/reindex`,
        method: 'POST',
      }),
      invalidatesTags: (_result, _error, documentId) => [
        { type: 'Document', id: documentId },
        { type: 'Document', id: 'LIST' },
      ],
    }),
  }),
})

export const {
  useGetMyOrdersQuery,
  useGetMyPendingActionsQuery,
  useGetStaffPendingActionsQuery,
  useApprovePendingActionMutation,
  useRecommendPendingActionMutation,
  useRejectPendingActionMutation,
  useGetAdminAuditLogsQuery,
  useGetAdminRefundPoliciesQuery,
  useGetTicketsQuery,
  useGetAssignedTicketsQuery,
  useCreateTicketMutation,
  useCreateChatSessionMutation,
  useGetChatMessagesQuery,
  useSendChatMessageMutation,
  useGetStaffTicketQuery,
  useAddTicketCommentMutation,
  useGetTicketCommentsQuery,
  useAddCustomerTicketCommentMutation,
  useResolveStaffTicketMutation,
  useGetAdminQueueQuery,
  useGetAdminUsersQuery,
  useUpdateAdminUserMutation,
  useAssignAdminTicketMutation,
  useGetAdminDocumentsQuery,
  useGetAdminStaffResolutionsQuery,
  useGetAdminModelUsageQuery,
  useGetAdminTurnUsageQuery,
  useGetAdminGrafanaAlertsQuery,
  useUploadAdminDocumentMutation,
  useReindexAdminDocumentMutation,
} = supportApi
