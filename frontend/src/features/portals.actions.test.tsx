import { configureStore } from '@reduxjs/toolkit'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Provider } from 'react-redux'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { CurrentUser } from '../api'
import { supportApi } from '../app/services/supportApi'
import AdminPortal from '../features/admin/AdminPortal'
import authReducer, { credentialsReceived } from '../features/auth/authSlice'
import CustomerPortal from '../features/customer/CustomerPortal'
import StaffPortal from '../features/staff/StaffPortal'

function buildTestStore(user: CurrentUser) {
  const store = configureStore({
    reducer: {
      auth: authReducer,
      [supportApi.reducerPath]: supportApi.reducer,
    },
    middleware: (getDefault) => getDefault().concat(supportApi.middleware),
  })
  store.dispatch(credentialsReceived({ accessToken: 'test-jwt', user }))
  return store
}

function jsonResponse(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function getRequestUrl(input: RequestInfo | URL): string {
  if (typeof input === 'string') return input
  if (input instanceof URL) return input.toString()
  return input.url
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Order write-action UI workflows across portals', () => {
  it('renders customer orders and pending action status pills', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = getRequestUrl(input)
      if (url.includes('/orders')) {
        return jsonResponse([
          {
            id: 'ord-1',
            order_number: 'ORD-1042',
            status: 'delivered',
            currency: 'INR',
            total_amount: '2499.00',
            notes: null,
            placed_at: '2026-12-01T10:00:00Z',
            delivered_at: '2026-12-03T10:00:00Z',
            items: [
              {
                id: 'item-1',
                sku: 'SKU-HD-100',
                product_name: 'Studio Headphones Pro',
                quantity: 1,
                unit_price: '2499.00',
              },
            ],
            shipment: {
              carrier: 'BlueDart',
              tracking_number: 'TRK-1042',
              status: 'delivered',
              shipped_at: null,
              delivered_at: null,
            },
            pending_action_status: 'pending',
            pending_action_type: 'refund',
          },
        ])
      }
      if (url.includes('/pending-actions/my')) {
        return jsonResponse([
          {
            id: 'pa-1',
            ticket_id: 't-1',
            customer_id: 'cust-1',
            order_id: 'ord-1',
            action_type: 'refund',
            amount: '2499.00',
            status: 'pending',
            idempotency_key: 'idem-1',
            requested_by: 'u-1',
            decided_by: null,
            decided_at: null,
            decision_note: null,
            result: null,
            created_at: '2026-12-05T10:00:00Z',
            order_number: 'ORD-1042',
            order_status: 'delivered',
            order_currency: 'INR',
            order_items_summary: 'Studio Headphones Pro × 1',
            customer_email: 'customer1@demo.supportai.com',
            customer_name: 'Aarav Sharma',
            ticket_subject: 'Refund request for ORD-1042',
            ticket_status: 'pending_assignment',
            assignee_id: null,
            eligibility_eligible: true,
            eligibility_reason_code: 'eligible',
            eligibility_reason_message: 'Eligible',
            requires_approval_level: 'staff',
          },
        ])
      }
      if (url.includes('/tickets')) {
        return jsonResponse([
          {
            id: 't-1',
            customer_id: 'u-1',
            assignee_id: null,
            ticket_type: 'action_request',
            subject: 'Refund request for ORD-1042',
            description: 'Defective',
            status: 'pending_assignment',
            priority: 'medium',
            escalation_reason: null,
            ai_summary: null,
            created_at: '2026-12-05T10:00:00Z',
            updated_at: '2026-12-05T10:00:00Z',
          },
        ])
      }
      return jsonResponse({})
    })
    vi.stubGlobal('fetch', fetchMock)

    const user: CurrentUser = {
      id: 'u-1',
      email: 'customer1@demo.supportai.com',
      full_name: 'Aarav Sharma',
      role: 'customer',
      is_active: true,
    }
    const store = buildTestStore(user)

    render(
      <Provider store={store}>
        <MemoryRouter>
          <CustomerPortal />
        </MemoryRouter>
      </Provider>,
    )

    const userActor = userEvent.setup()
    await userActor.click(screen.getByRole('button', { name: /my orders/i }))

    expect(await screen.findByText('ORD-1042')).toBeInTheDocument()
    expect(screen.getByText(/Studio Headphones Pro/)).toBeInTheDocument()
    expect(screen.getByText(/refund: pending/i)).toBeInTheDocument()
  })

  it('handles staff note requirement on reject and forwards over-limit actions to admin', async () => {
    const postCalls: Array<{ url: string; body: unknown }> = []
    const baseTicket = {
      id: 't-high',
      customer_id: 'u-1',
      assignee_id: 'staff-1',
      ticket_type: 'action_request',
      subject: 'Refund request for ORD-1003',
      description: 'Dead pixel on 4K monitor',
      status: 'assigned',
      priority: 'high',
      escalation_reason: null,
      ai_summary: null,
      created_at: '2026-12-05T10:00:00Z',
      updated_at: '2026-12-05T10:00:00Z',
    }
    const baseAction = {
      id: 'pa-high',
      ticket_id: 't-high',
      customer_id: 'cust-1',
      order_id: 'ord-3',
      action_type: 'refund',
      amount: '18500.00',
      status: 'pending',
      idempotency_key: 'idem-high',
      requested_by: 'u-1',
      decided_by: null,
      decided_at: null,
      decision_note: null,
      result: null,
      created_at: '2026-12-05T10:00:00Z',
      order_number: 'ORD-1003',
      order_status: 'delivered',
      order_currency: 'INR',
      order_items_summary: '27-inch 4K Monitor × 1',
      customer_email: 'customer1@demo.supportai.com',
      customer_name: 'Aarav Sharma',
      ticket_subject: 'Refund request for ORD-1003',
      ticket_status: 'assigned',
      assignee_id: 'staff-1',
      eligibility_eligible: true,
      eligibility_reason_code: 'eligible',
      eligibility_reason_message: 'Delivered within 30 days',
      requires_approval_level: 'admin',
      staff_recommended: false,
      staff_recommended_by: null,
      staff_recommended_at: null,
      staff_recommendation_note: null,
    }

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = getRequestUrl(input)
      if (url.includes('/staff/pending-actions')) {
        return jsonResponse([baseAction])
      }
      if (url.includes('/staff/tickets/t-high')) {
        return jsonResponse({
          ...baseTicket,
          customer_name: 'Aarav Sharma',
          customer_email: 'customer1@demo.supportai.com',
          comments: [],
          events: [],
        })
      }
      if (url.includes('/tickets?assignee=me')) {
        return jsonResponse([baseTicket])
      }
      if (url.includes('/pending-actions/pa-high/recommend')) {
        const body =
          input instanceof Request
            ? await input.clone().json()
            : init?.body
              ? JSON.parse(String(init.body))
              : null
        postCalls.push({ url, body })
        return jsonResponse({
          ...baseAction,
          staff_recommended: true,
          staff_recommended_by: 'Staff One',
          staff_recommendation_note: body?.decision_note ?? null,
        })
      }
      return jsonResponse({})
    })
    vi.stubGlobal('fetch', fetchMock)

    const staffUser: CurrentUser = {
      id: 'staff-1',
      email: 'staff1@demo.supportai.com',
      full_name: 'Staff One',
      role: 'staff',
      is_active: true,
    }
    const store = buildTestStore(staffUser)

    render(
      <Provider store={store}>
        <MemoryRouter>
          <StaffPortal />
        </MemoryRouter>
      </Provider>,
    )

    const userActor = userEvent.setup()
    await userActor.click(await screen.findByText('Refund request for ORD-1003'))

    expect(
      await screen.findByRole('button', { name: /approve & forward to admin/i }),
    ).toBeInTheDocument()

    // Reject without note triggers inline validation error
    await userActor.click(screen.getByRole('button', { name: /^reject$/i }))
    expect(
      await screen.findByText(/decision note is required when rejecting/i),
    ).toBeInTheDocument()

    await userActor.type(
      screen.getByPlaceholderText(/reason for approval or rejection/i),
      'Verified unboxing photos',
    )
    await userActor.click(screen.getByRole('button', { name: /approve & forward to admin/i }))

    await waitFor(() => {
      expect(postCalls).toHaveLength(1)
    })
    expect(postCalls[0].url).toContain('/pending-actions/pa-high/recommend')
    expect(postCalls[0].body).toEqual({ decision_note: 'Verified unboxing photos' })
  })

  it('shows staff-approved pending actions in admin escalations and filters audit logs', async () => {
    const requestedAuditUrls: string[] = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = getRequestUrl(input)
      if (url.includes('/admin/audit-logs')) {
        requestedAuditUrls.push(url)
        return jsonResponse([
          {
            id: 'log-1',
            actor_user_id: 'admin-1',
            actor_role: 'admin',
            action: 'pending_action_executed',
            entity_type: 'pending_action',
            entity_id: 'pa-high',
            payload: { order_number: 'ORD-1003' },
            created_at: '2026-12-06T12:00:00Z',
          },
        ])
      }
      if (url.includes('/admin/refund-policies')) {
        return jsonResponse([
          {
            id: 'pol-1',
            name: 'standard_return_policy',
            refund_window_days: 30,
            staff_approval_limit: '5000.00',
            allow_refund_statuses: ['delivered'],
            allow_cancel_statuses: ['placed'],
            is_active: true,
            effective_staff_approval_limit: '5000.00',
            currency: 'INR',
          },
        ])
      }
      if (url.includes('/staff/pending-actions')) {
        return jsonResponse([
          {
            id: 'pa-high',
            ticket_id: 't-high',
            customer_id: 'cust-1',
            order_id: 'ord-3',
            action_type: 'refund',
            amount: '18500.00',
            status: 'pending',
            idempotency_key: 'idem-high',
            requested_by: 'u-1',
            decided_by: null,
            decided_at: null,
            decision_note: null,
            result: null,
            created_at: '2026-12-05T10:00:00Z',
            order_number: 'ORD-1003',
            order_status: 'delivered',
            order_currency: 'INR',
            order_items_summary: '27-inch 4K Monitor × 1',
            customer_email: 'customer1@demo.supportai.com',
            customer_name: 'Aarav Sharma',
            ticket_subject: 'Refund request for ORD-1003',
            ticket_status: 'assigned',
            assignee_id: 'staff-1',
            eligibility_eligible: true,
            eligibility_reason_code: 'eligible',
            eligibility_reason_message: 'Eligible',
            requires_approval_level: 'admin',
            staff_recommended: true,
            staff_recommended_by: 'Staff One',
            staff_recommended_at: '2026-12-05T11:00:00Z',
            staff_recommendation_note: 'Checked serial number',
          },
        ])
      }
      if (url.includes('/admin/analytics/turn-usage')) {
        return jsonResponse({
          overall: {
            key: 'all',
            turns: 0,
            turns_with_complete_usage: 0,
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            p50_tokens_per_turn: null,
            p95_tokens_per_turn: null,
            p50_latency_ms: null,
            p95_latency_ms: null,
            estimated_cost_usd: null,
          },
          by_route: [],
          by_outcome: [],
        })
      }
      return jsonResponse([])
    })
    vi.stubGlobal('fetch', fetchMock)

    const adminUser: CurrentUser = {
      id: 'admin-1',
      email: 'admin1@demo.supportai.com',
      full_name: 'Admin One',
      role: 'admin',
      is_active: true,
    }
    const store = buildTestStore(adminUser)

    render(
      <Provider store={store}>
        <MemoryRouter>
          <AdminPortal />
        </MemoryRouter>
      </Provider>,
    )

    const userActor = userEvent.setup()
    await userActor.click(screen.getByRole('button', { name: /escalations/i }))

    expect(await screen.findByText(/Pending order actions \(1\)/i)).toBeInTheDocument()
    expect(screen.getByText('Staff approved')).toBeInTheDocument()
    expect(screen.getByText(/Checked serial number/)).toBeInTheDocument()

    await userActor.click(screen.getByRole('button', { name: /audit & policy/i }))

    expect(await screen.findByText('standard_return_policy')).toBeInTheDocument()
    expect(await screen.findByText('pending_action_executed')).toBeInTheDocument()

    const actorSelect = screen.getByLabelText(/actor role/i)
    await userActor.selectOptions(actorSelect, 'staff')
    await waitFor(() => {
      expect(requestedAuditUrls.some((u) => u.includes('actor_role=staff'))).toBe(true)
    })
  })
})
