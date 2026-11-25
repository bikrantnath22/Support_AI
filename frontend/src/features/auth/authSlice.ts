import { createSlice, type PayloadAction } from '@reduxjs/toolkit'
import { getAccessToken, type CurrentUser } from '../../api'

type AuthState = {
  accessToken: string | null
  user: CurrentUser | null
  isRestoringSession: boolean
}

const savedAccessToken = getAccessToken()

const initialState: AuthState = {
  accessToken: savedAccessToken,
  user: null,
  isRestoringSession: Boolean(savedAccessToken),
}

const authSlice = createSlice({
  name: 'auth',
  initialState,
  reducers: {
    credentialsReceived(
      state,
      action: PayloadAction<{ accessToken: string; user: CurrentUser }>,
    ) {
      state.accessToken = action.payload.accessToken
      state.user = action.payload.user
      state.isRestoringSession = false
    },
    userLoaded(state, action: PayloadAction<CurrentUser>) {
      state.user = action.payload
      state.isRestoringSession = false
    },
    sessionRestoreFailed(state) {
      state.isRestoringSession = false
    },
    loggedOut(state) {
      state.accessToken = null
      state.user = null
      state.isRestoringSession = false
    },
  },
})

export const {
  credentialsReceived,
  userLoaded,
  sessionRestoreFailed,
  loggedOut,
} = authSlice.actions
export default authSlice.reducer
