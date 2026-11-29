export type UserRole = 'customer' | 'staff' | 'admin'

export type CurrentUser = {
  id: string
  email: string
  full_name: string | null
  role: UserRole
  is_active: boolean
}

type TokenResponse = {
  access_token: string
  token_type: string
}

const TOKEN_KEY = 'supportai_access_token'

export function getAccessToken(): string | null {
  return sessionStorage.getItem(TOKEN_KEY)
}

export function setAccessToken(token: string) {
  sessionStorage.setItem(TOKEN_KEY, token)
}

export function clearAccessToken(): void {
  sessionStorage.removeItem(TOKEN_KEY)
}

export async function logout(): Promise<boolean> {
  const token = getAccessToken()

  try {
    if (!token) return true

    const response = await fetch('/api/auth/logout', {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}` },
    })

    return response.ok || response.status === 401
  } catch {
    return false
  } finally {
    clearAccessToken()
  }
}

async function errorMessage(response: Response): Promise<string> {
  const body = await response.json().catch(() => null) as
    | { detail?: string }
    | null

  return body?.detail ?? `Request failed (${response.status})`
}

export async function login(
  email: string,
  password: string,
): Promise<CurrentUser> {
  const form = new URLSearchParams({ username: email, password })

  const response = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: form,
  })

  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }

  const token = await response.json() as TokenResponse
  setAccessToken(token.access_token)

  const user = await getCurrentUser()
  if (!user) {
    clearAccessToken()
    throw new Error('Could not load the signed-in user.')
  }

  return user
}

export async function getCurrentUser(): Promise<CurrentUser | null> {
  const token = getAccessToken()
  if (!token) return null

  const response = await fetch('/api/auth/me', {
    headers: { Authorization: `Bearer ${token}` },
  })

  if (response.status === 401 || response.status === 403) {
    clearAccessToken()
    return null
  }

  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }

  return await response.json() as CurrentUser
}
