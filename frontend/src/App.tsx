import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { useDispatch, useSelector } from 'react-redux'
import {
  Navigate,
  Route,
  Routes,
  useNavigate,
} from 'react-router'
import type { AppDispatch, RootState } from './app/store'
import {
  credentialsReceived,
  loggedOut,
  sessionRestoreFailed,
  userLoaded,
} from './features/auth/authSlice'
import CustomerPortal from './features/customer/CustomerPortal'
import StaffPortal from './features/staff/StaffPortal'
import AdminPortal from './features/admin/AdminPortal'
import './App.css'
import {
  getAccessToken,
  getCurrentUser,
  login,
  type UserRole,
} from './api'

function homeForRole(role: UserRole): string {
  if (role === 'admin') return '/admin'
  if (role === 'staff') return '/staff'
  return '/customer'
}

function LoginPage() {
  const dispatch = useDispatch<AppDispatch>()
  const navigate = useNavigate()
  const { user, isRestoringSession } = useSelector(
    (state: RootState) => state.auth,
  )
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showPassword, setShowPassword] = useState(false)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setLoading(true)

    try {
      const user = await login(email, password)
      const accessToken = getAccessToken()

      if (!accessToken) {
        throw new Error('Login completed, but the access token was not saved.')
      }

      dispatch(credentialsReceived({ accessToken, user }))

      navigate(homeForRole(user.role))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong.')
    } finally {
      setLoading(false)
    }
  }

  if (isRestoringSession) {
    return <main className="session-message">Restoring your session…</main>
  }

  if (user) return <Navigate to={homeForRole(user.role)} replace />

  return (
    <main className="login-page">
      <section className="login-story" aria-label="About SupportAI">
        <div className="story-glow" aria-hidden="true" />
        <a className="login-brand" href="/login" aria-label="SupportAI home">
          <span className="login-brand-mark">S</span>
          <span>Support<span className="login-brand-accent">AI</span></span>
        </a>

        <div className="story-copy">
          <span className="story-kicker">SUPPORT, MADE SIMPLER</span>
          <h1>Good support starts with <span>being heard.</span></h1>
          <p>
            Find trusted answers, follow your requests, and connect with the
            people who can help.
          </p>
        </div>

        <div className="story-footer">
          <span className="story-status-dot" />
          <span>A secure workspace for customers and support teams</span>
        </div>
      </section>

      <section className="login-panel">
        <div className="login-card">
          <div className="login-audience">
            <span>CUSTOMER</span>
            <i />
            <span>STAFF</span>
            <i />
            <span>ADMIN</span>
          </div>

          <div className="login-heading">
            <p className="login-eyebrow">WELCOME BACK</p>
            <h2>Sign in to your account</h2>
            <p>Enter your work email and password to continue.</p>
          </div>

          <form className="login-form" onSubmit={handleSubmit}>
            <label className="login-field">
              <span>Email address</span>
              <input
                autoComplete="username"
                autoFocus
                name="email"
                onChange={(event) => setEmail(event.target.value)}
                placeholder="you@company.com"
                required
                type="email"
                value={email}
              />
            </label>

            <label className="login-field">
              <span>Password</span>
              <span className="password-input-wrap">
                <input
                  autoComplete="current-password"
                  name="password"
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder="Enter your password"
                  required
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                />
                <button
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="password-toggle"
                  onClick={() => setShowPassword((visible) => !visible)}
                  type="button"
                >
                  {showPassword ? 'Hide' : 'Show'}
                </button>
              </span>
            </label>

            {error && <p className="login-error" role="alert">{error}</p>}

            <button className="login-submit" disabled={loading} type="submit">
              <span>{loading ? 'Signing you in…' : 'Sign in'}</span>
              {!loading && <span aria-hidden="true">→</span>}
            </button>
          </form>

          <p className="login-access-note">
            Need an account? Contact your support administrator.
          </p>
        </div>

        <footer className="login-legal">
          <span>© 2026 SupportAI</span>
          <span><span className="legal-lock" aria-hidden="true">▣</span> Your workspace is protected</span>
        </footer>
      </section>
    </main>
  )
}

function RoleRoute({
  allowedRoles,
  children,
}: {
  allowedRoles: UserRole[];
  children: ReactNode;
}) {
  const { accessToken, user, isRestoringSession } = useSelector(
    (state: RootState) => state.auth,
  )

  if (isRestoringSession) {
    return <main className="session-message">Restoring your session…</main>
  }
  if (!accessToken || !user) return <Navigate to="/login" replace />
  if (!allowedRoles.includes(user.role)) {
    return <Navigate to="/unauthorized" replace />
  }

  return children
}

export default function App() {
  const dispatch = useDispatch<AppDispatch>()
  const { accessToken, user } = useSelector((state: RootState) => state.auth)

  useEffect(() => {
    if (!accessToken || user) return

    let isCurrent = true

    getCurrentUser()
      .then((currentUser) => {
        if (!isCurrent) return
        if (currentUser) dispatch(userLoaded(currentUser))
        else dispatch(loggedOut())
      })
      .catch(() => {
        if (isCurrent) dispatch(sessionRestoreFailed())
      })

    return () => {
      isCurrent = false
    }
  }, [accessToken, dispatch, user])

  return (
    <Routes>
      <Route path="/" element={<Navigate to="/login" replace />} />
      <Route path="/login" element={<LoginPage />} />
      <Route
        path="/customer"
        element={
          <RoleRoute allowedRoles={['customer']}>
            <CustomerPortal />
          </RoleRoute>
        }
      />
      <Route
        path="/staff"
        element={
          <RoleRoute allowedRoles={['staff']}>
            <StaffPortal />
          </RoleRoute>
        }
      />
      <Route
        path="/admin"
        element={
          <RoleRoute allowedRoles={['admin']}>
            <AdminPortal />
          </RoleRoute>
        }
      />
      <Route
        path="/unauthorized"
        element={<main><h1>Access denied</h1></main>}
      />
      <Route path="*" element={<main><h1>Page not found</h1></main>} />
    </Routes>
  )
}
